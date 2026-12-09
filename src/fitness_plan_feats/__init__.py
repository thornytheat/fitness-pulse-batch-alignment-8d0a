from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

from fitness_plan_feats.cardio_zscore_norm import CardioZscoreNormService
from fitness_plan_feats.core import read_policy_settings
from fitness_plan_feats.plan_vector_compiler import PlanVectorCompilerService
from fitness_plan_feats.pulse_feat_audit import PulseFeatAuditService
from fitness_plan_feats.pulse_schema_vault import PulseSchemaVaultService
from fitness_plan_feats.rookie_tier_fallback import RookieTierFallbackService
from fitness_plan_feats.sensor_null_imputer import SensorNullImputerService
from fitness_plan_feats.workout_oof_guard import WorkoutOofGuardService


class FitnessFeatureOrchestrator:
    """End-to-end wearable heart-rate feature migration and course packet compiler."""

    def __init__(self, vault_db: str | Path, policy_file: str | Path | None = None) -> None:
        self.vault_db = Path(vault_db)
        self.policy = read_policy_settings(policy_file)
        self.vault_svc = PulseSchemaVaultService(self.vault_db)
        self.oof_guard = WorkoutOofGuardService(anchor_lag_sec=0)
        self.imputer = SensorNullImputerService(
            age_resting_priors=self.policy.get("age_bracket_resting_hr"),
        )
        self.scaler = CardioZscoreNormService(
            variance_floor=float(self.policy.get("chan_variance_floor", 1e-8)),
        )
        self.rookie_router = RookieTierFallbackService(
            rookie_min_sessions=int(self.policy.get("rookie_min_sessions", 3)),
            rookie_tenure_days=int(self.policy.get("rookie_tenure_days", 14)),
            ood_js_threshold=float(self.policy.get("ood_js_threshold", 0.22)),
            ood_z_radius=float(self.policy.get("ood_z_radius", 3.2)),
        )
        self.compiler = PlanVectorCompilerService(
            max_steps=int(self.policy.get("max_packet_steps", 8)),
        )
        self.audits = PulseFeatAuditService(self.vault_db)
        self.vault_svc.bootstrap_defaults()

    def broadcast_view_hash(self, view_config_hash: str) -> dict[str, bool]:
        """Invalidate downstream caches across 3 modules on view_config_hash change."""
        return {
            "cardio_zscore_norm": self.scaler.sync_view_hash(view_config_hash),
            "rookie_tier_fallback": self.rookie_router.sync_view_hash(view_config_hash),
            "plan_vector_compiler": self.compiler.sync_view_hash(view_config_hash),
        }

    def activate_profile_view(
        self,
        view_spec: dict[str, Any],
        expected_cas_token: int | None,
        activate: bool = True,
    ) -> dict[str, Any]:
        outcome = self.vault_svc.register_or_upgrade(
            view_spec=view_spec,
            expected_cas_token=expected_cas_token,
            activate=activate,
        )
        invalidated = self.broadcast_view_hash(outcome.profile.view_config_hash)
        res = outcome.serialize()
        res["cache_invalidations"] = invalidated
        return res

    def compile_member_features(
        self,
        member_payload: dict[str, Any],
        batch_width: int = 1,
    ) -> dict[str, Any]:
        member_id = str(member_payload.get("member_id") or "mem_anon")
        age_bracket = str(member_payload.get("age_bracket") or "30-44")
        tenure_days = int(member_payload.get("tenure_days") or 0)
        anchor_ts = int(member_payload.get("session_anchor_ts") or 1733371200)
        target_fold = member_payload.get("target_fold")
        raw_workouts = list(member_payload.get("workouts") or [])
        requested_view = member_payload.get("view_name")

        profile = self.vault_svc.lookup_view(str(requested_view)) if requested_view else self.vault_svc.active_profile()
        migrated_rows, remap_hits = self.vault_svc.migrate_workouts(raw_workouts, profile=profile)
        oof_report = self.oof_guard.filter_member_workouts(
            member_id=member_id,
            workouts=migrated_rows,
            session_anchor_ts=anchor_ts,
            target_fold=int(target_fold) if target_fold is not None else None,
        )
        imputation = self.imputer.repair_member_stream(
            member_id=member_id,
            age_bracket=age_bracket,
            samples=oof_report.surviving_workouts,
            profile=profile,
        )
        norm_bundle = self.scaler.normalize(imputation=imputation, profile=profile)
        fallback = self.rookie_router.evaluate_member(
            member_id=member_id,
            age_bracket=age_bracket,
            tenure_days=tenure_days,
            norm_bundle=norm_bundle,
            zone_distribution=imputation.zone_distribution,
            all_missing_guarded=imputation.all_missing_guarded,
            profile=profile,
        )
        packet = self.compiler.compile_packet(
            packet_id=f"pkt_{member_id}_{profile.cas_token}",
            profile=profile,
            bundles=[norm_bundle],
            decisions=[fallback],
            target_batch_width=batch_width,
        )
        audit_entry = self.audits.append_audit(
            profile=profile,
            packet=packet,
            decision=fallback,
            leakage_blocked=oof_report.total_blocked,
            imputed_count=imputation.imputed_field_count,
            cache_generation=self.compiler.cache_generation,
        )
        return {
            "member_id": member_id,
            "view_name": profile.view_name,
            "view_config_hash": profile.view_config_hash,
            "remapped_fields": remap_hits,
            "oof_guard": oof_report.as_dict(),
            "imputation": imputation.as_dict(),
            "cardio_norm": norm_bundle.as_dict(),
            "rookie_fallback": fallback.as_dict(),
            "compiled_packet": packet.as_dict(),
            "audit_entry": audit_entry.as_dict(),
        }

    def check_batch_parity(self, member_payload: dict[str, Any]) -> dict[str, Any]:
        member_id = str(member_payload.get("member_id") or "mem_parity")
        age_bracket = str(member_payload.get("age_bracket") or "30-44")
        tenure_days = int(member_payload.get("tenure_days") or 30)
        anchor_ts = int(member_payload.get("session_anchor_ts") or 1733371200)
        target_fold = member_payload.get("target_fold")
        raw_workouts = list(member_payload.get("workouts") or [])
        profile = self.vault_svc.active_profile()
        migrated, _ = self.vault_svc.migrate_workouts(raw_workouts, profile=profile)
        oof = self.oof_guard.filter_member_workouts(member_id, migrated, anchor_ts, target_fold)
        imp = self.imputer.repair_member_stream(member_id, age_bracket, oof.surviving_workouts, profile)
        norm = self.scaler.normalize(imp, profile)
        fb = self.rookie_router.evaluate_member(
            member_id, age_bracket, tenure_days, norm, imp.zone_distribution, imp.all_missing_guarded, profile
        )
        return self.compiler.verify_parity(profile, norm, fb).as_dict()


def read_sample_fixture(name: str) -> Any:
    base = Path(__file__).resolve().parents[2]
    return json.loads((base / "sample_data" / name).read_text(encoding="utf-8"))


def open_orchestrator(vault_db: str | Path | None = None) -> FitnessFeatureOrchestrator:
    resolved = Path(vault_db or os.environ.get("FITNESS_VAULT_DB") or "./pulse_vault.db")
    return FitnessFeatureOrchestrator(resolved)


__all__ = [
    "FitnessFeatureOrchestrator",
    "open_orchestrator",
    "read_sample_fixture",
]

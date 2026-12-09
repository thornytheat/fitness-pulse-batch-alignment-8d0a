from __future__ import annotations

import json
import os
import threading
from dataclasses import replace as replace_dataclass
from pathlib import Path
from typing import Any

from fitness_plan_feats.cardio_zscore_norm import CardioZscoreNormService
from fitness_plan_feats.core import read_policy_settings
from fitness_plan_feats.pending_packet_gateway import (
    STATUS_QUEUED,
    BatchDispatchReport,
    BatchMemberResult,
    PendingPacketGatewayService,
    normalize_batch_slots,
)
from fitness_plan_feats.plan_vector_compiler import PlanVectorCompilerService
from fitness_plan_feats.pulse_feat_audit import PulseFeatAuditService
from fitness_plan_feats.pulse_feat_audit.audit_sink import (
    _decode_audit_row,
    write_member_audit_on_connection,
)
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
        self.gateway = PendingPacketGatewayService(self.vault_db)
        # Serializes in-process read-gate-then-write sequences; SQLite WAL + unique
        # idempotency index still guarantee correctness across processes/threads.
        self._dispatch_lock = threading.RLock()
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
        with self._dispatch_lock:
            outcome = self.vault_svc.register_or_upgrade(
                view_spec=view_spec,
                expected_cas_token=expected_cas_token,
                activate=activate,
            )
            invalidated = self.broadcast_view_hash(outcome.profile.view_config_hash)
            res = outcome.serialize()
            res["cache_invalidations"] = invalidated
            return res

    def _run_member_pipeline(
        self,
        member_payload: dict[str, Any],
        profile,
    ) -> dict[str, Any]:
        """Execute the shared OOF -> impute -> normalize -> fallback pipeline for one member."""
        member_id = str(member_payload.get("member_id") or "mem_anon")
        age_bracket = str(member_payload.get("age_bracket") or "30-44")
        tenure_days = int(member_payload.get("tenure_days") or 0)
        anchor_ts = int(member_payload.get("session_anchor_ts") or 1733371200)
        target_fold = member_payload.get("target_fold")
        raw_workouts = list(member_payload.get("workouts") or [])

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
        return {
            "member_id": member_id,
            "remapped_fields": remap_hits,
            "oof_report": oof_report,
            "imputation": imputation,
            "norm_bundle": norm_bundle,
            "fallback": fallback,
            "leakage_blocked": oof_report.total_blocked,
            "imputed_count": imputation.imputed_field_count,
        }

    def compile_member_features(
        self,
        member_payload: dict[str, Any],
        batch_width: int = 1,
        idempotency_key: str | None = None,
    ) -> dict[str, Any]:
        with self._dispatch_lock:
            requested_view = member_payload.get("view_name")
            requested_hash = member_payload.get("view_config_hash")
            profile, _ = self.gateway.resolve_view(requested_view, requested_hash)

            pipeline = self._run_member_pipeline(member_payload, profile)
            packet = self.compiler.compile_packet(
                packet_id=f"pkt_{pipeline['member_id']}_{profile.cas_token}",
                profile=profile,
                bundles=[pipeline["norm_bundle"]],
                decisions=[pipeline["fallback"]],
                target_batch_width=batch_width,
            )
            audit_entry = self.audits.append_audit(
                profile=profile,
                packet=packet,
                decision=pipeline["fallback"],
                leakage_blocked=pipeline["leakage_blocked"],
                imputed_count=pipeline["imputed_count"],
                cache_generation=self.compiler.cache_generation,
                idempotency_key=idempotency_key,
            )
            return {
                "member_id": pipeline["member_id"],
                "view_name": profile.view_name,
                "view_config_hash": profile.view_config_hash,
                "remapped_fields": pipeline["remapped_fields"],
                "oof_guard": pipeline["oof_report"].as_dict(),
                "imputation": pipeline["imputation"].as_dict(),
                "cardio_norm": pipeline["norm_bundle"].as_dict(),
                "rookie_fallback": pipeline["fallback"].as_dict(),
                "compiled_packet": packet.as_dict(),
                "audit_entry": audit_entry.as_dict(),
            }

    def compile_member_batch(
        self,
        members: list[Any],
        *,
        request_id: str | None = None,
        batch_width: int | None = None,
        view_name: str | None = None,
        view_config_hash: str | None = None,
    ) -> BatchDispatchReport:
        """Compile an out-of-order, possibly sparse multi-member batch in one pinned version.

        Every member is computed through the identical single-member pipeline, so rookie
        fallback and vectors match batch=1 exactly. Empty slots become masked padding and
        never consume a profile. Retries carrying the same ``request_id`` replay committed
        audits instead of duplicating them.
        """
        with self._dispatch_lock:
            req_id = request_id or self.gateway.new_request_id()
            slots, width = normalize_batch_slots(members, batch_width=batch_width)
            profile, rollover = self.gateway.resolve_view(view_name, view_config_hash)

            prior_packets = {p.member_id: p for p in self.gateway.get_request_packets(req_id)}
            results: list[BatchMemberResult] = []
            replayed = 0
            active = 0

            # One open WAL transaction spans the batch; each member's heavy pipeline
            # objects are released before the next member is computed, so peak memory
            # stays bounded even for large busy-hour batches.
            with self.audits.open_transaction() as conn:
                for slot in slots:
                    if slot.is_empty:
                        results.append(
                            BatchMemberResult(
                                member_id=slot.member_id,
                                slot_index=slot.slot_index,
                                is_empty=True,
                                status="PADDING_MASKED",
                                view_name=profile.view_name,
                                view_config_hash=profile.view_config_hash,
                                packet_id=None,
                                packet=None,
                                audit_id=None,
                                replayed=False,
                            )
                        )
                        continue

                    active += 1
                    idem_key = f"{req_id}:{slot.member_id}"
                    prior = prior_packets.get(slot.member_id)

                    # Retry path: the same request+member already produced a committed audit.
                    if prior is not None and prior.audit_id is not None:
                        existing = conn.execute(
                            "SELECT * FROM pulse_audit_trail WHERE idempotency_key = ? LIMIT 1",
                            (idem_key,),
                        ).fetchone()
                        if existing is not None:
                            cached_audit = replace_dataclass(
                                _decode_audit_row(existing), replayed=True
                            )
                            replayed += 1
                            results.append(
                                BatchMemberResult(
                                    member_id=slot.member_id,
                                    slot_index=slot.slot_index,
                                    is_empty=False,
                                    status=prior.status,
                                    view_name=prior.view_name,
                                    view_config_hash=prior.view_config_hash,
                                    packet_id=prior.packet_id,
                                    packet=prior.packet_json,
                                    audit_id=cached_audit.audit_id,
                                    replayed=True,
                                    audit_entry=cached_audit.as_dict(),
                                )
                            )
                            continue

                    # Fresh member: the identical single-member pipeline, then an
                    # immediate streamed write so intermediate objects can be freed.
                    pipeline = self._run_member_pipeline(slot.member_payload, profile)
                    packet = self.compiler.compile_single_member_packet(
                        packet_id=f"pkt_{req_id}_{slot.member_id}_{profile.cas_token}",
                        profile=profile,
                        bundle=pipeline["norm_bundle"],
                        decision=pipeline["fallback"],
                    )
                    audit_entry = write_member_audit_on_connection(
                        conn,
                        request_id=req_id,
                        slot_index=slot.slot_index,
                        profile=profile,
                        packet=packet,
                        decision=pipeline["fallback"],
                        leakage_blocked=pipeline["leakage_blocked"],
                        imputed_count=pipeline["imputed_count"],
                        cache_generation=self.compiler.cache_generation,
                        idempotency_key=idem_key,
                        status=STATUS_QUEUED,
                    )
                    packet_dict = packet.as_dict()
                    results.append(
                        BatchMemberResult(
                            member_id=slot.member_id,
                            slot_index=slot.slot_index,
                            is_empty=False,
                            status=STATUS_QUEUED,
                            view_name=profile.view_name,
                            view_config_hash=profile.view_config_hash,
                            packet_id=packet.packet_id,
                            packet=packet_dict,
                            audit_id=audit_entry.audit_id,
                            replayed=audit_entry.replayed,
                            audit_entry=audit_entry.as_dict(),
                        )
                    )

            # Materialize padding for declared-but-unfilled positions so sparse,
            # out-of-order batches always carry an explicit masked slot per width.
            occupied = {r.slot_index for r in results}
            for pad_index in range(width):
                if pad_index in occupied:
                    continue
                results.append(
                    BatchMemberResult(
                        member_id=f"__pad_slot_{pad_index}",
                        slot_index=pad_index,
                        is_empty=True,
                        status="PADDING_MASKED",
                        view_name=profile.view_name,
                        view_config_hash=profile.view_config_hash,
                        packet_id=None,
                        packet=None,
                        audit_id=None,
                        replayed=False,
                    )
                )

            results.sort(key=lambda r: r.slot_index)
            empty_slots = sum(1 for r in results if r.is_empty)
            return BatchDispatchReport(
                request_id=req_id,
                view_name=profile.view_name,
                view_config_hash=profile.view_config_hash,
                batch_width=width,
                active_members=active,
                empty_slots=empty_slots,
                replayed_members=replayed,
                rollover_views=rollover,
                rows=results,
            )

    def confirm_batch_delivery(self, request_id: str, member_id: str | None = None) -> dict[str, Any]:
        """Mark still-valid pending packets delivered; withdrawn-version rows are superseded."""
        with self._dispatch_lock:
            records = self.gateway.confirm_delivery(request_id, member_id)
            return {
                "request_id": request_id,
                "packets": [r.as_dict() for r in records],
            }

    def recheck_batch(self, request_id: str) -> dict[str, Any]:
        """Re-evaluate a batch after rollback; stale queued packets become SUPERSEDED."""
        with self._dispatch_lock:
            return self.gateway.recheck_request(request_id)

    def check_batch_parity(self, member_payload: dict[str, Any]) -> dict[str, Any]:
        member_id = str(member_payload.get("member_id") or "mem_parity")
        age_bracket = str(member_payload.get("age_bracket") or "30-44")
        tenure_days = int(member_payload.get("tenure_days") or 30)
        anchor_ts = int(member_payload.get("session_anchor_ts") or 1733371200)
        target_fold = member_payload.get("target_fold")
        raw_workouts = list(member_payload.get("workouts") or [])
        with self._dispatch_lock:
            profile, _ = self.gateway.resolve_view(
                member_payload.get("view_name"),
                member_payload.get("view_config_hash"),
            )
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

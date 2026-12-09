from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from fitness_plan_feats.plan_vector_compiler.contracts import CompiledPlanPacket, CompiledPlanRow
from fitness_plan_feats.pulse_feat_audit import PulseFeatAuditService
from fitness_plan_feats.pulse_schema_vault import PulseSchemaVaultService
from fitness_plan_feats.rookie_tier_fallback.contracts import RookieFallbackDecision


class TestPulseFeatAudit(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.db_path = Path(self._tmp.name) / "audit.db"
        self.vault = PulseSchemaVaultService(self.db_path)
        self.profile = self.vault.bootstrap_defaults()
        self.audits = PulseFeatAuditService(self.db_path)

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def _fixture(self, mem_id: str, tier: str, ood: bool) -> tuple[CompiledPlanPacket, RookieFallbackDecision]:
        pkt = CompiledPlanPacket(
            packet_id=f"pkt_{mem_id}",
            view_name=self.profile.view_name,
            view_config_hash=self.profile.view_config_hash,
            batch_width=1,
            active_members=1,
            cache_generation=1,
            rows=[
                CompiledPlanRow(
                    member_id=mem_id,
                    is_valid=True,
                    fallback_tier=tier,
                    plan_input_vector=[0.2, 0.3, -0.1, 0.0, 0.6],
                    pooled_workout_mean=[0.1, 0.2, 0.0, 0.0, 0.5],
                    workout_mask=[1, 0, 0, 0, 0, 0, 0, 0],
                )
            ],
        )
        dec = RookieFallbackDecision(
            member_id=mem_id,
            view_config_hash=self.profile.view_config_hash,
            fallback_tier=tier,
            is_rookie=(tier != "TIER_0_MATURE_LIVE"),
            ood_flagged=ood,
            js_drift_score=0.3 if ood else 0.02,
            z_radius=3.5 if ood else 0.5,
            degraded_flag=(tier != "TIER_0_MATURE_LIVE"),
            blended_profile_vec=[0.2, 0.3, -0.1, 0.0, 0.6],
            cache_generation=1,
        )
        return pkt, dec

    def test_append_and_fetch_audit_persisted_in_wal(self) -> None:
        pkt, dec = self._fixture("m1", "TIER_0_MATURE_LIVE", False)
        entry = self.audits.append_audit(self.profile, pkt, dec, leakage_blocked=0, imputed_count=0, cache_generation=1)
        self.assertGreater(entry.audit_id, 0)
        rows = self.audits.recent_audits(limit=10)
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0].member_id, "m1")

    def test_stats_aggregate_ood_rookie_and_leakage(self) -> None:
        p1, d1 = self._fixture("m1", "TIER_0_MATURE_LIVE", False)
        p2, d2 = self._fixture("m2", "TIER_3_OOD_SAFE_FALLBACK", True)
        self.audits.append_audit(self.profile, p1, d1, leakage_blocked=1, imputed_count=2, cache_generation=1)
        self.audits.append_audit(self.profile, p2, d2, leakage_blocked=2, imputed_count=3, cache_generation=1)
        stats = self.audits.compute_stats()
        self.assertEqual(stats.total_audits, 2)
        self.assertEqual(stats.ood_count, 1)
        self.assertEqual(stats.rookie_fallback_count, 1)
        self.assertEqual(stats.total_leakage_blocked, 3)
        self.assertEqual(stats.total_imputed_fields, 5)

    def test_export_bundle_atomic_json(self) -> None:
        p1, d1 = self._fixture("m_exp", "TIER_1_ROOKIE_SPARSE_BLEND", False)
        self.audits.append_audit(self.profile, p1, d1, leakage_blocked=0, imputed_count=1, cache_generation=1)
        dest = Path(self._tmp.name) / "out" / "pulse_audit.json"
        bundle = self.audits.export_bundle(dest)
        self.assertTrue(dest.is_file())
        loaded = json.loads(dest.read_text(encoding="utf-8"))
        self.assertEqual(loaded["stats"]["total_audits"], 1)
        self.assertEqual(bundle["audits"][0]["member_id"], "m_exp")

    def test_limit_caps_returned_audit_entries(self) -> None:
        for idx in range(5):
            p, d = self._fixture(f"m_{idx}", "TIER_0_MATURE_LIVE", False)
            self.audits.append_audit(self.profile, p, d, leakage_blocked=0, imputed_count=0, cache_generation=1)
        rows = self.audits.recent_audits(limit=2)
        self.assertEqual(len(rows), 2)
        self.assertEqual(rows[0].member_id, "m_4")

    def test_tracks_multiple_view_hashes_after_migration(self) -> None:
        p1, d1 = self._fixture("m_a", "TIER_0_MATURE_LIVE", False)
        self.audits.append_audit(self.profile, p1, d1, leakage_blocked=0, imputed_count=0, cache_generation=1)
        v3 = self.vault.register_or_upgrade(
            {
                "view_name": "pulse_view_v3",
                "valid_from_ts": 1910000000,
                "valid_to_ts": 2000000000,
                "field_remaps": {},
                "zone_priors": {"z2_endurance": 1.0},
                "cardio_moments": {"resting_hr": {"mu": 65.0, "sigma": 8.0}},
            },
            expected_cas_token=0,
            activate=True,
        ).profile
        p2, d2 = self._fixture("m_b", "TIER_0_MATURE_LIVE", False)
        self.audits.append_audit(v3, p2, d2, leakage_blocked=0, imputed_count=0, cache_generation=2)
        stats = self.audits.compute_stats()
        self.assertEqual(len(stats.view_hashes_seen), 2)

    def test_empty_audit_store_returns_zero_stats(self) -> None:
        stats = self.audits.compute_stats()
        self.assertEqual(stats.total_audits, 0)
        self.assertEqual(stats.view_hashes_seen, [])


if __name__ == "__main__":
    unittest.main()

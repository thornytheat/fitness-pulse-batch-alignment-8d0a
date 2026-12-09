from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from fitness_plan_feats.cardio_zscore_norm.contracts import CardioNormBundle, NormalizedWorkoutStep
from fitness_plan_feats.pulse_schema_vault import PulseSchemaVaultService
from fitness_plan_feats.rookie_tier_fallback import RookieTierFallbackService


class TestRookieTierFallback(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.vault = PulseSchemaVaultService(Path(self._tmp.name) / "rk.db")
        self.profile = self.vault.bootstrap_defaults()
        self.router = RookieTierFallbackService(
            rookie_min_sessions=3,
            rookie_tenure_days=14,
            ood_js_threshold=0.22,
            ood_z_radius=3.2,
        )

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def _bundle(self, member_id: str, n_steps: int, vec: list[float]) -> CardioNormBundle:
        steps = [NormalizedWorkoutStep(f"w{i}", vec[0], vec[1], vec[2], vec[3], vec[4]) for i in range(n_steps)]
        return CardioNormBundle(
            member_id=member_id,
            view_name=self.profile.view_name,
            view_config_hash=self.profile.view_config_hash,
            steps=steps,
            member_profile_vec=vec,
            flatline_channels=[],
            cache_generation=1,
            served_from_cache=False,
        )

    def test_mature_aligned_member_stays_tier_0(self) -> None:
        b = self._bundle("m_mat", 4, [0.1, 0.2, -0.1, 0.0, 0.5])
        dec = self.router.evaluate_member(
            "m_mat", "30-44", 90, b, self.profile.zone_priors, False, self.profile
        )
        self.assertEqual(dec.fallback_tier, "TIER_0_MATURE_LIVE")
        self.assertFalse(dec.degraded_flag)
        self.assertFalse(dec.ood_flagged)

    def test_ood_drift_triggers_safe_fallback_tier_3(self) -> None:
        """extreme cardio z-radius or zone JS drift trips OOD safe fallback with explicit trigger."""
        b = self._bundle("m_ood", 4, [2.9, 2.8, 2.5, 1.0, 0.9])
        dec = self.router.evaluate_member(
            "m_ood", "60+", 60, b, {"z5_peak": 1.0}, False, self.profile
        )
        self.assertTrue(dec.ood_flagged)
        self.assertTrue(dec.degraded_flag)
        self.assertEqual(dec.fallback_tier, "TIER_3_OOD_SAFE_FALLBACK")
        self.assertTrue(any(c.startswith("OOD_DRIFT") for c in dec.trigger_codes))

    def test_rookie_sparse_history_blends_with_age_prior(self) -> None:
        b = self._bundle("m_rk", 1, [0.5, -0.2, 0.1, 0.0, 0.6])
        dec = self.router.evaluate_member(
            "m_rk", "18-29", 5, b, self.profile.zone_priors, False, self.profile
        )
        self.assertTrue(dec.is_rookie)
        self.assertTrue(dec.degraded_flag)
        self.assertEqual(dec.fallback_tier, "TIER_1_ROOKIE_SPARSE_BLEND")

    def test_all_missing_sensor_routes_to_age_bracket_prior(self) -> None:
        b = self._bundle("m_null", 2, [0.0, 0.0, 0.0, 0.0, 0.0])
        dec = self.router.evaluate_member(
            "m_null", "45-59", 30, b, {}, True, self.profile
        )
        self.assertTrue(dec.degraded_flag)
        self.assertEqual(dec.fallback_tier, "TIER_2_AGE_BRACKET_PRIOR")
        self.assertIn("SENSOR_ALL_MISSING_GUARDED", dec.trigger_codes)

    def test_zero_sessions_routes_to_age_bracket_prior(self) -> None:
        b = self._bundle("m_zero", 0, [0.0, 0.0, 0.0, 0.0, 0.0])
        dec = self.router.evaluate_member(
            "m_zero", "18-29", 1, b, {}, False, self.profile
        )
        self.assertEqual(dec.fallback_tier, "TIER_2_AGE_BRACKET_PRIOR")
        self.assertIn("NO_VALID_SESSIONS", dec.trigger_codes)

    def test_hash_change_clears_age_prior_cache(self) -> None:
        b = self._bundle("m_c", 0, [0.0, 0.0, 0.0, 0.0, 0.0])
        self.router.evaluate_member("m_c", "30-44", 1, b, {}, False, self.profile)
        g1 = self.router.cache_generation
        changed = self.router.sync_view_hash("new_hash_999")
        self.assertTrue(changed)
        self.assertGreater(self.router.cache_generation, g1)


if __name__ == "__main__":
    unittest.main()

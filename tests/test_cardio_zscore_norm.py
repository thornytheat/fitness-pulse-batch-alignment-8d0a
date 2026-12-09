from __future__ import annotations

import math
import tempfile
import unittest
from pathlib import Path

from fitness_plan_feats.cardio_zscore_norm import CardioZscoreNormService
from fitness_plan_feats.cardio_zscore_norm.welford_scaler import normalize_signal_series
from fitness_plan_feats.pulse_schema_vault import PulseSchemaVaultService
from fitness_plan_feats.sensor_null_imputer.contracts import ImputationResult, ImputedWorkoutPoint


class TestCardioZscoreNorm(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.vault = PulseSchemaVaultService(Path(self._tmp.name) / "norm.db")
        self.profile = self.vault.bootstrap_defaults()
        self.scaler = CardioZscoreNormService(variance_floor=1e-8)

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def test_shift_invariant_welford_at_1e5_offset_and_constant_hr(self) -> None:
        """1e5 offset heart-rate signals and flatline constants never produce NaN or div-by-zero."""
        vals = [100000.0 + 2.0, 100000.0 + 4.0, 100000.0 + 6.0]
        z_seq, mean, flat = normalize_signal_series(vals, variance_floor=1e-8)
        self.assertFalse(flat)
        self.assertAlmostEqual(mean, 100004.0, places=6)
        self.assertTrue(all(math.isfinite(z) for z in z_seq))
        self.assertAlmostEqual(z_seq[1], 0.0, places=6)

        flat_vals = [100072.0, 100072.0, 100072.0]
        z_flat, f_mean, is_flat = normalize_signal_series(flat_vals, variance_floor=1e-8)
        self.assertTrue(is_flat)
        self.assertAlmostEqual(f_mean, 100072.0, places=6)
        self.assertEqual(z_flat, [0.0, 0.0, 0.0])

    def test_view_config_hash_invalidates_scaler_cache(self) -> None:
        """upgrading view_config_hash flushes cached normalization bundles."""
        imp = ImputationResult(
            member_id="m1",
            age_bracket="30-44",
            points=[
                ImputedWorkoutPoint("w1", 1733100000, 62.0, 50.0, 44.0, 140.0, "z2_endurance"),
                ImputedWorkoutPoint("w2", 1733200000, 66.0, 46.0, 42.0, 150.0, "z3_tempo"),
            ],
            zone_distribution={"z2_endurance": 0.5, "z3_tempo": 0.5},
            zone_bucket_status="OK",
            all_missing_guarded=False,
            imputed_field_count=0,
            valid_zone_count=2,
        )
        b1 = self.scaler.normalize(imp, self.profile)
        b2 = self.scaler.normalize(imp, self.profile)
        self.assertFalse(b1.served_from_cache)
        self.assertTrue(b2.served_from_cache)
        gen0 = self.scaler.cache_generation

        upgraded = self.vault.register_or_upgrade(
            {
                "view_name": "pulse_view_v3",
                "valid_from_ts": 1910000000,
                "valid_to_ts": 2000000000,
                "field_remaps": {},
                "zone_priors": {"z2_endurance": 1.0},
                "cardio_moments": {
                    "resting_hr": {"mu": 72.0, "sigma": 6.0},
                    "rmssd": {"mu": 40.0, "sigma": 10.0},
                    "vo2": {"mu": 39.0, "sigma": 5.0},
                },
            },
            expected_cas_token=0,
            activate=True,
        ).profile
        b3 = self.scaler.normalize(imp, upgraded)
        self.assertFalse(b3.served_from_cache)
        self.assertGreater(self.scaler.cache_generation, gen0)
        self.assertNotEqual(b3.member_profile_vec, b1.member_profile_vec)

    def test_empty_imputation_returns_zero_profile_vec(self) -> None:
        empty_imp = ImputationResult("m_e", "30-44", [], {}, "EMPTY_WORKOUT_BUCKET", True, 0, 0)
        bundle = self.scaler.normalize(empty_imp, self.profile)
        self.assertEqual(bundle.member_profile_vec, [0.0, 0.0, 0.0, 0.0, 0.0])
        self.assertEqual(len(bundle.flatline_channels), 4)

    def test_single_workout_flags_all_channels_flatline_safely(self) -> None:
        imp = ImputationResult(
            member_id="m_single",
            age_bracket="18-29",
            points=[ImputedWorkoutPoint("w1", 1733200000, 64.0, 48.0, 43.0, 138.0, "z2_endurance")],
            zone_distribution={"z2_endurance": 1.0},
            zone_bucket_status="OK",
            all_missing_guarded=False,
            imputed_field_count=0,
            valid_zone_count=1,
        )
        bundle = self.scaler.normalize(imp, self.profile)
        self.assertEqual(len(bundle.steps), 1)
        self.assertTrue(all(math.isfinite(v) for v in bundle.member_profile_vec))

    def test_intensity_index_bounded(self) -> None:
        imp = ImputationResult(
            member_id="m_int",
            age_bracket="30-44",
            points=[ImputedWorkoutPoint("w1", 1733200000, 60.0, 50.0, 45.0, 175.0, "z5_peak")],
            zone_distribution={"z5_peak": 1.0},
            zone_bucket_status="OK",
            all_missing_guarded=False,
            imputed_field_count=0,
            valid_zone_count=1,
        )
        bundle = self.scaler.normalize(imp, self.profile)
        self.assertGreater(bundle.steps[0].intensity_index, 0.5)
        self.assertLessEqual(bundle.steps[0].intensity_index, 1.5)

    def test_flatline_channel_names_recorded_when_constant(self) -> None:
        imp = ImputationResult(
            member_id="m_const",
            age_bracket="60+",
            points=[
                ImputedWorkoutPoint("w1", 1733100000, 72.0, 35.0, 32.0, 140.0, "z3_tempo"),
                ImputedWorkoutPoint("w2", 1733200000, 72.0, 35.0, 32.0, 150.0, "z3_tempo"),
            ],
            zone_distribution={"z3_tempo": 1.0},
            zone_bucket_status="OK",
            all_missing_guarded=False,
            imputed_field_count=0,
            valid_zone_count=2,
        )
        bundle = self.scaler.normalize(imp, self.profile)
        self.assertIn("resting_hr_bpm", bundle.flatline_channels)
        self.assertNotIn("session_hr_bpm", bundle.flatline_channels)


if __name__ == "__main__":
    unittest.main()

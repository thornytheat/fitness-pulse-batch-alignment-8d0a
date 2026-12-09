from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from fitness_plan_feats.pulse_schema_vault import PulseSchemaVaultService
from fitness_plan_feats.sensor_null_imputer import SensorNullImputerService
from fitness_plan_feats.workout_oof_guard.contracts import CleanWorkoutSample


class TestSensorNullImputer(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.vault = PulseSchemaVaultService(Path(self._tmp.name) / "imp.db")
        self.profile = self.vault.bootstrap_defaults()
        self.imputer = SensorNullImputerService()

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def test_empty_and_all_missing_sensor_buckets_guarded(self) -> None:
        """empty workout list and all-null sensor fields never raise ZeroDivisionError."""
        empty_res = self.imputer.repair_member_stream("m_emp", "30-44", [], self.profile)
        self.assertTrue(empty_res.all_missing_guarded)
        self.assertEqual(empty_res.zone_bucket_status, "EMPTY_WORKOUT_BUCKET")

        all_null_samples = [
            CleanWorkoutSample("w1", 1733200000, 0, None, None, None, None, None),
            CleanWorkoutSample("w2", 1733250000, 1, None, None, None, None, None),
        ]
        null_res = self.imputer.repair_member_stream("m_null", "45-59", all_null_samples, self.profile)
        self.assertTrue(null_res.all_missing_guarded)
        self.assertEqual(null_res.zone_bucket_status, "EMPTY_ZONE_BUCKET")
        self.assertEqual(null_res.points[0].resting_hr_bpm, 71.0)
        self.assertEqual(null_res.imputed_field_count, 10)

    def test_partial_dropout_imputed_with_member_mean(self) -> None:
        samples = [
            CleanWorkoutSample("w1", 1733200000, 0, 60.0, 50.0, 44.0, 140.0, "z2_endurance"),
            CleanWorkoutSample("w2", 1733250000, 1, None, 54.0, None, 150.0, "z3_tempo"),
        ]
        res = self.imputer.repair_member_stream("m_part", "30-44", samples, self.profile)
        self.assertFalse(res.all_missing_guarded)
        self.assertEqual(res.points[1].resting_hr_bpm, 60.0)
        self.assertEqual(res.points[1].vo2_max_mlkg, 44.0)
        self.assertEqual(res.imputed_field_count, 2)

    def test_zone_distribution_sums_to_one_when_valid(self) -> None:
        samples = [
            CleanWorkoutSample("w1", 1733200000, 0, 62.0, 48.0, 42.0, 130.0, "z2_endurance"),
            CleanWorkoutSample("w2", 1733250000, 1, 64.0, 46.0, 43.0, 145.0, "z3_tempo"),
        ]
        res = self.imputer.repair_member_stream("m_z", "18-29", samples, self.profile)
        self.assertEqual(res.zone_bucket_status, "OK")
        self.assertAlmostEqual(sum(res.zone_distribution.values()), 1.0, places=5)

    def test_age_bracket_prior_varies_by_bracket(self) -> None:
        s = [CleanWorkoutSample("w1", 1733200000, 0, None, 45.0, 40.0, 130.0, "z2_endurance")]
        r_young = self.imputer.repair_member_stream("m_y", "18-29", s, self.profile)
        r_senior = self.imputer.repair_member_stream("m_s", "60+", s, self.profile)
        self.assertLess(r_young.points[0].resting_hr_bpm, r_senior.points[0].resting_hr_bpm)

    def test_health_summary_tracks_repaired_streams(self) -> None:
        self.imputer.repair_member_stream("m_1", "30-44", [], self.profile)
        summary = self.imputer.dropout_health_summary()
        self.assertEqual(summary["streams_repaired"], 1)
        self.assertEqual(summary["all_missing_guarded_streams"], 1)

    def test_unseen_zone_preserved_in_distribution(self) -> None:
        s = [CleanWorkoutSample("w1", 1733200000, 0, 65.0, 45.0, 42.0, 132.0, "z6_anaerobic")]
        res = self.imputer.repair_member_stream("m_unseen", "30-44", s, self.profile)
        self.assertAlmostEqual(res.zone_distribution["z6_anaerobic"], 1.0, places=6)


if __name__ == "__main__":
    unittest.main()

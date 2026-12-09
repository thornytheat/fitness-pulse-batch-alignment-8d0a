from __future__ import annotations

import unittest

from fitness_plan_feats.workout_oof_guard import WorkoutOofGuardService


class TestWorkoutOofGuard(unittest.TestCase):
    def setUp(self) -> None:
        self.guard = WorkoutOofGuardService(anchor_lag_sec=0)
        self.anchor = 1733371200

    def test_blocks_future_and_same_fold_oof_leakage(self) -> None:
        """rejects workouts after session_anchor_ts and workouts matching target_fold."""
        workouts = [
            {"workout_id": "w_clean", "recorded_ts": self.anchor - 3600, "fold_id": 0, "resting_hr_bpm": 65.0},
            {"workout_id": "w_oof", "recorded_ts": self.anchor - 1800, "fold_id": 2, "resting_hr_bpm": 59.0},
            {"workout_id": "w_future", "recorded_ts": self.anchor + 120, "fold_id": 1, "resting_hr_bpm": 55.0},
        ]
        rep = self.guard.filter_member_workouts("m1", workouts, session_anchor_ts=self.anchor, target_fold=2)
        self.assertEqual([w.workout_id for w in rep.surviving_workouts], ["w_clean"])
        self.assertEqual(rep.oof_blocked_count, 1)
        self.assertEqual(rep.pit_blocked_count, 1)
        self.assertTrue(self.guard.validate_zero_leakage(rep)["passed"])

    def test_exact_anchor_timestamp_allowed_when_lag_zero(self) -> None:
        workouts = [{"workout_id": "w_at", "recorded_ts": self.anchor, "fold_id": 1, "resting_hr_bpm": 66.0}]
        rep = self.guard.filter_member_workouts("m2", workouts, session_anchor_ts=self.anchor, target_fold=0)
        self.assertEqual(len(rep.surviving_workouts), 1)

    def test_anchor_lag_rejects_boundary_events(self) -> None:
        lag_guard = WorkoutOofGuardService(anchor_lag_sec=60)
        workouts = [{"workout_id": "w_near", "recorded_ts": self.anchor - 30, "fold_id": 1}]
        rep = lag_guard.filter_member_workouts("m3", workouts, session_anchor_ts=self.anchor, target_fold=0)
        self.assertEqual(len(rep.surviving_workouts), 0)
        self.assertEqual(rep.pit_blocked_count, 1)

    def test_invalid_timestamps_blocked(self) -> None:
        workouts = [{"workout_id": "w_bad", "recorded_ts": -5, "fold_id": 0}]
        rep = self.guard.filter_member_workouts("m4", workouts, session_anchor_ts=self.anchor, target_fold=1)
        self.assertEqual(rep.pit_blocked_count, 1)
        self.assertEqual(rep.blocked_entries[0].reason, "INVALID_TIMESTAMP")

    def test_deduplicates_duplicate_workout_ids(self) -> None:
        workouts = [
            {"workout_id": "w_dup", "recorded_ts": self.anchor - 500, "fold_id": 0},
            {"workout_id": "w_dup", "recorded_ts": self.anchor - 500, "fold_id": 0},
        ]
        rep = self.guard.filter_member_workouts("m5", workouts, session_anchor_ts=self.anchor, target_fold=1)
        self.assertEqual(len(rep.surviving_workouts), 1)

    def test_chronological_sort_order(self) -> None:
        workouts = [
            {"workout_id": "w2", "recorded_ts": self.anchor - 100, "fold_id": 0},
            {"workout_id": "w1", "recorded_ts": self.anchor - 900, "fold_id": 0},
        ]
        rep = self.guard.filter_member_workouts("m6", workouts, session_anchor_ts=self.anchor, target_fold=1)
        self.assertEqual([w.workout_id for w in rep.surviving_workouts], ["w1", "w2"])


if __name__ == "__main__":
    unittest.main()

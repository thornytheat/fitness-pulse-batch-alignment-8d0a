from __future__ import annotations

from typing import Any

from .contracts import OofPitReport
from .oof_pit_filter import apply_oof_and_pit_shield


class WorkoutOofGuardService:
    """Filters wearable workout logs to preserve OOF and point-in-time causality."""

    def __init__(self, anchor_lag_sec: int = 0) -> None:
        self.anchor_lag_sec = max(0, int(anchor_lag_sec))

    def filter_member_workouts(
        self,
        member_id: str,
        workouts: list[dict[str, Any]],
        session_anchor_ts: int,
        target_fold: int | None = None,
    ) -> OofPitReport:
        return apply_oof_and_pit_shield(
            member_id=member_id,
            workouts=workouts,
            session_anchor_ts=session_anchor_ts,
            target_fold=target_fold,
            anchor_lag_sec=self.anchor_lag_sec,
        )

    def validate_zero_leakage(self, report: OofPitReport) -> dict[str, Any]:
        for sample in report.surviving_workouts:
            if sample.recorded_ts > report.session_anchor_ts - self.anchor_lag_sec:
                return {"passed": False, "violation_workout": sample.workout_id}
            if report.target_fold is not None and sample.fold_id == report.target_fold:
                return {"passed": False, "violation_workout": sample.workout_id}
        return {
            "passed": True,
            "clean_count": len(report.surviving_workouts),
            "blocked_count": report.total_blocked,
        }

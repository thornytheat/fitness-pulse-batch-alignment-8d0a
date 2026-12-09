from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass(slots=True, frozen=True)
class CleanWorkoutSample:
    workout_id: str
    recorded_ts: int
    fold_id: int
    resting_hr_bpm: float | None
    rmssd_ms: float | None
    vo2_max_mlkg: float | None
    session_hr_bpm: float | None
    zone: str | None

    def as_dict(self) -> dict[str, Any]:
        return {
            "workout_id": self.workout_id,
            "recorded_ts": self.recorded_ts,
            "fold_id": self.fold_id,
            "resting_hr_bpm": self.resting_hr_bpm,
            "rmssd_ms": self.rmssd_ms,
            "vo2_max_mlkg": self.vo2_max_mlkg,
            "session_hr_bpm": self.session_hr_bpm,
            "zone": self.zone,
        }


@dataclass(slots=True, frozen=True)
class LeakageBlockEntry:
    workout_id: str
    reason: str
    recorded_ts: int
    fold_id: int

    def as_dict(self) -> dict[str, Any]:
        return {
            "workout_id": self.workout_id,
            "reason": self.reason,
            "recorded_ts": self.recorded_ts,
            "fold_id": self.fold_id,
        }


@dataclass(slots=True, frozen=True)
class OofPitReport:
    member_id: str
    session_anchor_ts: int
    target_fold: int | None
    surviving_workouts: list[CleanWorkoutSample]
    blocked_entries: list[LeakageBlockEntry] = field(default_factory=list)
    pit_blocked_count: int = 0
    oof_blocked_count: int = 0

    @property
    def total_blocked(self) -> int:
        return self.pit_blocked_count + self.oof_blocked_count

    def as_dict(self) -> dict[str, Any]:
        return {
            "member_id": self.member_id,
            "session_anchor_ts": self.session_anchor_ts,
            "target_fold": self.target_fold,
            "surviving_workouts": [w.as_dict() for w in self.surviving_workouts],
            "blocked_entries": [b.as_dict() for b in self.blocked_entries],
            "pit_blocked_count": self.pit_blocked_count,
            "oof_blocked_count": self.oof_blocked_count,
            "total_blocked": self.total_blocked,
        }

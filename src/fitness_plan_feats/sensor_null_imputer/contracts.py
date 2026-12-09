from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass(slots=True, frozen=True)
class ImputedWorkoutPoint:
    workout_id: str
    recorded_ts: int
    resting_hr_bpm: float
    rmssd_ms: float
    vo2_max_mlkg: float
    session_hr_bpm: float
    zone: str
    imputed_fields: list[str] = field(default_factory=list)

    def as_dict(self) -> dict[str, Any]:
        return {
            "workout_id": self.workout_id,
            "recorded_ts": self.recorded_ts,
            "resting_hr_bpm": self.resting_hr_bpm,
            "rmssd_ms": self.rmssd_ms,
            "vo2_max_mlkg": self.vo2_max_mlkg,
            "session_hr_bpm": self.session_hr_bpm,
            "zone": self.zone,
            "imputed_fields": list(self.imputed_fields),
        }


@dataclass(slots=True, frozen=True)
class ImputationResult:
    member_id: str
    age_bracket: str
    points: list[ImputedWorkoutPoint]
    zone_distribution: dict[str, float]
    zone_bucket_status: str
    all_missing_guarded: bool
    imputed_field_count: int
    valid_zone_count: int

    def as_dict(self) -> dict[str, Any]:
        return {
            "member_id": self.member_id,
            "age_bracket": self.age_bracket,
            "points": [p.as_dict() for p in self.points],
            "zone_distribution": dict(self.zone_distribution),
            "zone_bucket_status": self.zone_bucket_status,
            "all_missing_guarded": self.all_missing_guarded,
            "imputed_field_count": self.imputed_field_count,
            "valid_zone_count": self.valid_zone_count,
        }

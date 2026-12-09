from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass(slots=True, frozen=True)
class NormalizedWorkoutStep:
    workout_id: str
    rhr_z: float
    rmssd_z: float
    vo2_z: float
    session_hr_z: float
    intensity_index: float

    def to_row(self) -> list[float]:
        return [self.rhr_z, self.rmssd_z, self.vo2_z, self.session_hr_z, self.intensity_index]

    def as_dict(self) -> dict[str, Any]:
        return {
            "workout_id": self.workout_id,
            "rhr_z": self.rhr_z,
            "rmssd_z": self.rmssd_z,
            "vo2_z": self.vo2_z,
            "session_hr_z": self.session_hr_z,
            "intensity_index": self.intensity_index,
        }


@dataclass(slots=True, frozen=True)
class CardioNormBundle:
    member_id: str
    view_name: str
    view_config_hash: str
    steps: list[NormalizedWorkoutStep]
    member_profile_vec: list[float]
    flatline_channels: list[str]
    cache_generation: int
    served_from_cache: bool
    channel_means: dict[str, float] = field(default_factory=dict)

    def as_dict(self) -> dict[str, Any]:
        return {
            "member_id": self.member_id,
            "view_name": self.view_name,
            "view_config_hash": self.view_config_hash,
            "steps": [s.as_dict() for s in self.steps],
            "member_profile_vec": list(self.member_profile_vec),
            "flatline_channels": list(self.flatline_channels),
            "cache_generation": self.cache_generation,
            "served_from_cache": self.served_from_cache,
            "channel_means": dict(self.channel_means),
        }

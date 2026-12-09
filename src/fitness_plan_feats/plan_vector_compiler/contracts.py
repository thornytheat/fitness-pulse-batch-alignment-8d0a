from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass(slots=True, frozen=True)
class CompiledPlanRow:
    member_id: str
    is_valid: bool
    fallback_tier: str
    plan_input_vector: list[float]
    pooled_workout_mean: list[float]
    workout_mask: list[int]

    def as_dict(self) -> dict[str, Any]:
        return {
            "member_id": self.member_id,
            "is_valid": self.is_valid,
            "fallback_tier": self.fallback_tier,
            "plan_input_vector": list(self.plan_input_vector),
            "pooled_workout_mean": list(self.pooled_workout_mean),
            "workout_mask": list(self.workout_mask),
        }


@dataclass(slots=True, frozen=True)
class CompiledPlanPacket:
    packet_id: str
    view_name: str
    view_config_hash: str
    batch_width: int
    active_members: int
    cache_generation: int
    rows: list[CompiledPlanRow] = field(default_factory=list)

    def as_dict(self) -> dict[str, Any]:
        return {
            "packet_id": self.packet_id,
            "view_name": self.view_name,
            "view_config_hash": self.view_config_hash,
            "batch_width": self.batch_width,
            "active_members": self.active_members,
            "cache_generation": self.cache_generation,
            "rows": [r.as_dict() for r in self.rows],
        }


@dataclass(slots=True, frozen=True)
class PacketParityReport:
    max_delta: float
    passed: bool
    single_vec: list[float]
    padded8_row0_vec: list[float]

    def as_dict(self) -> dict[str, Any]:
        return {
            "max_delta": self.max_delta,
            "passed": self.passed,
            "single_vec": list(self.single_vec),
            "padded8_row0_vec": list(self.padded8_row0_vec),
        }

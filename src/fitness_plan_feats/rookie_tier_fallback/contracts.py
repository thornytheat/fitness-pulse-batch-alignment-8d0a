from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass(slots=True, frozen=True)
class RookieFallbackDecision:
    member_id: str
    view_config_hash: str
    fallback_tier: str
    is_rookie: bool
    ood_flagged: bool
    js_drift_score: float
    z_radius: float
    degraded_flag: bool
    blended_profile_vec: list[float]
    cache_generation: int
    trigger_codes: list[str] = field(default_factory=list)

    def as_dict(self) -> dict[str, Any]:
        return {
            "member_id": self.member_id,
            "view_config_hash": self.view_config_hash,
            "fallback_tier": self.fallback_tier,
            "is_rookie": self.is_rookie,
            "ood_flagged": self.ood_flagged,
            "js_drift_score": self.js_drift_score,
            "z_radius": self.z_radius,
            "degraded_flag": self.degraded_flag,
            "blended_profile_vec": list(self.blended_profile_vec),
            "cache_generation": self.cache_generation,
            "trigger_codes": list(self.trigger_codes),
        }

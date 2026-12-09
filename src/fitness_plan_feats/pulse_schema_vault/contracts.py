from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any


@dataclass(slots=True, frozen=True)
class CardioMomentBand:
    mu: float
    sigma: float

    def serialize(self) -> dict[str, float]:
        return {"mu": float(self.mu), "sigma": float(self.sigma)}

    @classmethod
    def parse(cls, payload: dict[str, Any]) -> "CardioMomentBand":
        return cls(mu=float(payload.get("mu", 0.0)), sigma=max(1e-6, float(payload.get("sigma", 1.0))))


@dataclass(slots=True, frozen=True)
class PulseViewProfile:
    view_name: str
    cas_token: int
    valid_from_ts: int
    valid_to_ts: int
    field_remaps: dict[str, str]
    zone_priors: dict[str, float]
    cardio_moments: dict[str, CardioMomentBand]
    view_config_hash: str
    active_flag: bool = False
    modified_ts: int = 0

    def serialize(self) -> dict[str, Any]:
        return {
            "view_name": self.view_name,
            "cas_token": self.cas_token,
            "valid_from_ts": self.valid_from_ts,
            "valid_to_ts": self.valid_to_ts,
            "field_remaps": dict(self.field_remaps),
            "zone_priors": dict(self.zone_priors),
            "cardio_moments": {k: v.serialize() for k, v in self.cardio_moments.items()},
            "view_config_hash": self.view_config_hash,
            "active_flag": self.active_flag,
            "modified_ts": self.modified_ts,
        }


@dataclass(slots=True, frozen=True)
class ViewActivationOutcome:
    profile: PulseViewProfile
    prior_hash: str | None
    hash_changed: bool
    audit_tags: list[str] = field(default_factory=list)

    def serialize(self) -> dict[str, Any]:
        return {
            "profile": self.profile.serialize(),
            "prior_hash": self.prior_hash,
            "hash_changed": self.hash_changed,
            "audit_tags": list(self.audit_tags),
        }

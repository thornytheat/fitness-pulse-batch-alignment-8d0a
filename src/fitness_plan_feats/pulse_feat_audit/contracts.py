from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass(slots=True, frozen=True)
class PulseAuditEntry:
    audit_id: int
    member_id: str
    view_name: str
    view_config_hash: str
    fallback_tier: str
    ood_flagged: bool
    leakage_blocked: int
    imputed_count: int
    cache_generation: int
    plan_input_vector: list[float]
    created_ts: int
    idempotency_key: str | None = None
    replayed: bool = False

    def as_dict(self) -> dict[str, Any]:
        return {
            "audit_id": self.audit_id,
            "member_id": self.member_id,
            "view_name": self.view_name,
            "view_config_hash": self.view_config_hash,
            "fallback_tier": self.fallback_tier,
            "ood_flagged": self.ood_flagged,
            "leakage_blocked": self.leakage_blocked,
            "imputed_count": self.imputed_count,
            "cache_generation": self.cache_generation,
            "plan_input_vector": list(self.plan_input_vector),
            "created_ts": self.created_ts,
            "idempotency_key": self.idempotency_key,
            "replayed": self.replayed,
        }


@dataclass(slots=True, frozen=True)
class PulseAuditStats:
    total_audits: int
    ood_count: int
    rookie_fallback_count: int
    total_leakage_blocked: int
    total_imputed_fields: int
    view_hashes_seen: list[str] = field(default_factory=list)
    tier_breakdown: dict[str, int] = field(default_factory=dict)

    def as_dict(self) -> dict[str, Any]:
        return {
            "total_audits": self.total_audits,
            "ood_count": self.ood_count,
            "rookie_fallback_count": self.rookie_fallback_count,
            "total_leakage_blocked": self.total_leakage_blocked,
            "total_imputed_fields": self.total_imputed_fields,
            "view_hashes_seen": list(self.view_hashes_seen),
            "tier_breakdown": dict(self.tier_breakdown),
        }

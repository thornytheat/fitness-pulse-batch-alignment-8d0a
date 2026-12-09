from __future__ import annotations

from pathlib import Path
from typing import Any

from fitness_plan_feats.core import PulseSqliteVault
from fitness_plan_feats.plan_vector_compiler.contracts import CompiledPlanPacket
from fitness_plan_feats.pulse_schema_vault.contracts import PulseViewProfile
from fitness_plan_feats.rookie_tier_fallback.contracts import RookieFallbackDecision
from .audit_sink import (
    aggregate_audit_stats,
    dump_audit_bundle,
    fetch_pulse_audits,
    write_audit_batch,
    write_pulse_audit_record,
)
from .contracts import PulseAuditEntry, PulseAuditStats


class PulseFeatAuditService:
    """Persists heart-rate packet audits and summarizes drift/leakage telemetry."""

    def __init__(self, db_path: str | Path) -> None:
        self.vault = PulseSqliteVault(db_path)

    def append_audit(
        self,
        profile: PulseViewProfile,
        packet: CompiledPlanPacket,
        decision: RookieFallbackDecision,
        leakage_blocked: int,
        imputed_count: int,
        cache_generation: int,
        idempotency_key: str | None = None,
    ) -> PulseAuditEntry:
        return write_pulse_audit_record(
            vault=self.vault,
            profile=profile,
            packet=packet,
            decision=decision,
            leakage_blocked=leakage_blocked,
            imputed_count=imputed_count,
            cache_generation=cache_generation,
            idempotency_key=idempotency_key,
        )

    def find_idempotent_audit(self, idempotency_key: str) -> PulseAuditEntry | None:
        """Return the already-committed audit for a retried request, if any."""
        if not idempotency_key:
            return None
        row = self.vault.fetch_one(
            "SELECT * FROM pulse_audit_trail WHERE idempotency_key = ? LIMIT 1",
            (idempotency_key,),
        )
        if row is None:
            return None
        from .audit_sink import _decode_audit_row

        return _decode_audit_row(row)

    def append_audit_batch(self, items: list[dict[str, Any]]) -> list[PulseAuditEntry]:
        """Atomically persist audits and pending packets for a whole multi-member batch."""
        return write_audit_batch(self.vault, items)

    def open_transaction(self):
        """Open one WAL transaction so a batch can stream per-member writes on one connection."""
        return self.vault.transaction()

    def recent_audits(self, limit: int = 50) -> list[PulseAuditEntry]:
        return fetch_pulse_audits(self.vault, limit=limit)

    def compute_stats(self, limit: int = 200) -> PulseAuditStats:
        return aggregate_audit_stats(self.recent_audits(limit=limit))

    def export_bundle(self, output_path: str | Path, limit: int = 100) -> dict[str, Any]:
        return dump_audit_bundle(self.vault, out_path=output_path, limit=limit)

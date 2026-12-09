from __future__ import annotations

import uuid
from pathlib import Path
from typing import Any, Sequence

from fitness_plan_feats.core import PulseSqliteVault
from fitness_plan_feats.pulse_schema_vault.contracts import PulseViewProfile
from .contracts import (
    STATUS_DELIVERED,
    STATUS_QUEUED,
    STATUS_SUPERSEDED,
    BatchMemberSlot,
    PendingPacketRecord,
)
from .gateway_repo import (
    active_view_hash,
    fetch_packet,
    fetch_request_packets,
    mark_delivered,
    resolve_pinned_view,
    supersede_withdrawn,
    upsert_pending_packet,
)

EMPTY_SLOT_TOKENS = frozenset({"", "null", "none", "empty", "pad", "padding", "slot_empty"})


def _is_empty_slot(item: Any) -> bool:
    if item is None:
        return True
    if isinstance(item, str):
        return item.strip().lower() in EMPTY_SLOT_TOKENS
    if isinstance(item, dict):
        if item.get("is_empty") is True or item.get("empty") is True:
            return True
        if "slot_type" in item:
            token = str(item.get("slot_type") or "").strip().lower()
            if token in EMPTY_SLOT_TOKENS:
                return True
        payload = item.get("member")
        if isinstance(payload, dict):
            mid = payload.get("member_id")
            return mid is None or str(mid).strip().lower() in EMPTY_SLOT_TOKENS
        mid = item.get("member_id")
        if mid is None or str(mid).strip().lower() in EMPTY_SLOT_TOKENS:
            return True
    return False


def normalize_batch_slots(
    members: Sequence[Any],
    batch_width: int | None = None,
) -> tuple[list[BatchMemberSlot], int]:
    """Parse out-of-order batch entries into ordered slots, honoring empty padding."""
    slots: list[BatchMemberSlot] = []
    declared_width = int(batch_width) if batch_width else 0
    seen_indices: dict[int, str] = {}
    seen_members: set[str] = set()

    for position, item in enumerate(members):
        if _is_empty_slot(item):
            slots.append(
                BatchMemberSlot(
                    member_id=f"__empty_slot_{position}",
                    slot_index=position,
                    member_payload={},
                    is_empty=True,
                )
            )
            continue

        if isinstance(item, dict) and isinstance(item.get("member"), dict):
            payload = dict(item["member"])
            explicit_index = item.get("slot_index", item.get("index"))
        elif isinstance(item, dict):
            payload = dict(item)
            explicit_index = item.get("slot_index", item.get("index"))
        else:
            payload = {}
            explicit_index = None

        slot_index = int(explicit_index) if explicit_index is not None else position
        if slot_index in seen_indices:
            raise ValueError(
                f"Duplicate batch slot_index {slot_index} "
                f"(members '{seen_indices[slot_index]}' and '{payload.get('member_id')}')"
            )
        seen_indices[slot_index] = str(payload.get("member_id") or f"mem_slot_{slot_index}")
        member_id = str(payload.get("member_id") or f"mem_slot_{slot_index}")
        if member_id in seen_members:
            raise ValueError(f"Duplicate member_id '{member_id}' in batch request")
        seen_members.add(member_id)
        slots.append(
            BatchMemberSlot(
                member_id=member_id,
                slot_index=slot_index,
                member_payload=payload,
                is_empty=False,
            )
        )

    width = max(declared_width, (max((s.slot_index for s in slots), default=-1) + 1), len(slots))
    return slots, max(1, width)


class PendingPacketGatewayService:
    """Persists and gates per-member recommendation packets for multi-member batches."""

    def __init__(self, db_path: str | Path) -> None:
        self.vault = PulseSqliteVault(db_path)

    @staticmethod
    def new_request_id() -> str:
        return f"req_{uuid.uuid4().hex}"

    def resolve_view(
        self,
        requested_view_name: str | None,
        requested_view_hash: str | None,
    ) -> tuple[PulseViewProfile, list[str]]:
        return resolve_pinned_view(self.vault, requested_view_name, requested_view_hash)

    def record_packet(
        self,
        *,
        request_id: str,
        slot: BatchMemberSlot,
        profile: PulseViewProfile,
        packet_json: dict[str, Any],
        packet_id: str,
        audit_id: int | None,
        status: str = STATUS_QUEUED,
    ) -> PendingPacketRecord:
        return upsert_pending_packet(
            self.vault,
            request_id=request_id,
            member_id=slot.member_id,
            packet_id=packet_id,
            slot_index=slot.slot_index,
            profile=profile,
            packet_json=packet_json,
            audit_id=audit_id,
            status=status,
        )

    def get_request_packets(self, request_id: str) -> list[PendingPacketRecord]:
        return fetch_request_packets(self.vault, request_id)

    def get_packet(self, request_id: str, member_id: str) -> PendingPacketRecord | None:
        return fetch_packet(self.vault, request_id, member_id)

    def confirm_delivery(
        self,
        request_id: str,
        member_id: str | None = None,
    ) -> list[PendingPacketRecord]:
        """Deliver only packets whose version hash is still active; supersede the rest."""
        valid = [active_view_hash(self.vault)]
        supersede_withdrawn(self.vault, request_id, valid_hashes=valid)
        return mark_delivered(self.vault, request_id, member_id, valid_hashes=valid)

    def recheck_request(self, request_id: str) -> dict[str, Any]:
        """Re-evaluate a request after rollback: stale QUEUED packets become SUPERSEDED."""
        valid = [active_view_hash(self.vault)]
        records = supersede_withdrawn(self.vault, request_id, valid_hashes=valid)
        counts = {STATUS_QUEUED: 0, STATUS_DELIVERED: 0, STATUS_SUPERSEDED: 0}
        for rec in records:
            counts[rec.status] = counts.get(rec.status, 0) + 1
        return {
            "request_id": request_id,
            "active_view_config_hash": valid[0],
            "status_counts": counts,
            "packets": [r.as_dict() for r in records],
        }

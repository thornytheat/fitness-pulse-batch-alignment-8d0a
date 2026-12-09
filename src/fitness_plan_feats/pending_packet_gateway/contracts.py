from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

# Lifecycle states for a recommendation packet awaiting delivery confirmation.
STATUS_QUEUED = "QUEUED"
STATUS_DELIVERED = "DELIVERED"
STATUS_SUPERSEDED = "SUPERSEDED"
VALID_STATUSES = frozenset({STATUS_QUEUED, STATUS_DELIVERED, STATUS_SUPERSEDED})


@dataclass(slots=True, frozen=True)
class BatchMemberSlot:
    """One member position inside an out-of-order, partially empty batch request."""

    member_id: str
    slot_index: int
    member_payload: dict[str, Any]
    is_empty: bool = False

    def as_dict(self) -> dict[str, Any]:
        return {
            "member_id": self.member_id,
            "slot_index": self.slot_index,
            "is_empty": self.is_empty,
        }


@dataclass(slots=True, frozen=True)
class PendingPacketRecord:
    """Persisted state of a per-member recommendation packet inside a batch request."""

    request_id: str
    member_id: str
    packet_id: str
    slot_index: int
    view_name: str
    view_config_hash: str
    status: str
    packet_json: dict[str, Any]
    audit_id: int | None
    created_ts: int
    updated_ts: int

    def as_dict(self) -> dict[str, Any]:
        return {
            "request_id": self.request_id,
            "member_id": self.member_id,
            "packet_id": self.packet_id,
            "slot_index": self.slot_index,
            "view_name": self.view_name,
            "view_config_hash": self.view_config_hash,
            "status": self.status,
            "packet": dict(self.packet_json),
            "audit_id": self.audit_id,
            "created_ts": self.created_ts,
            "updated_ts": self.updated_ts,
        }


@dataclass(slots=True, frozen=True)
class BatchMemberResult:
    """Outcome for one batch position, including padding slots and retried replays."""

    member_id: str
    slot_index: int
    is_empty: bool
    status: str
    view_name: str
    view_config_hash: str
    packet_id: str | None
    packet: dict[str, Any] | None
    audit_id: int | None
    replayed: bool
    audit_entry: dict[str, Any] | None = field(default=None)

    def as_dict(self) -> dict[str, Any]:
        return {
            "member_id": self.member_id,
            "slot_index": self.slot_index,
            "is_empty": self.is_empty,
            "status": self.status,
            "view_name": self.view_name,
            "view_config_hash": self.view_config_hash,
            "packet_id": self.packet_id,
            "packet": dict(self.packet) if self.packet is not None else None,
            "audit_id": self.audit_id,
            "replayed": self.replayed,
            "audit_entry": dict(self.audit_entry) if self.audit_entry is not None else None,
        }


@dataclass(slots=True, frozen=True)
class BatchDispatchReport:
    """Aggregate result of compiling one multi-member batch request."""

    request_id: str
    view_name: str
    view_config_hash: str
    batch_width: int
    active_members: int
    empty_slots: int
    replayed_members: int
    rollover_views: list[str]
    rows: list[BatchMemberResult] = field(default_factory=list)

    def as_dict(self) -> dict[str, Any]:
        return {
            "request_id": self.request_id,
            "view_name": self.view_name,
            "view_config_hash": self.view_config_hash,
            "batch_width": self.batch_width,
            "active_members": self.active_members,
            "empty_slots": self.empty_slots,
            "replayed_members": self.replayed_members,
            "rollover_views": list(self.rollover_views),
            "rows": [r.as_dict() for r in self.rows],
        }

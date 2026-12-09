from __future__ import annotations

import json
import sqlite3
import time
from typing import Any, Sequence

from fitness_plan_feats.core import (
    PulseSqliteVault,
    StaleViewVersionError,
)
from fitness_plan_feats.pulse_schema_vault.contracts import PulseViewProfile
from .contracts import (
    STATUS_DELIVERED,
    STATUS_QUEUED,
    STATUS_SUPERSEDED,
    VALID_STATUSES,
    PendingPacketRecord,
)


def decode_pending_row(row: sqlite3.Row) -> PendingPacketRecord:
    return PendingPacketRecord(
        request_id=str(row["request_id"]),
        member_id=str(row["member_id"]),
        packet_id=str(row["packet_id"]),
        slot_index=int(row["slot_index"]),
        view_name=str(row["view_name"]),
        view_config_hash=str(row["view_config_hash"]),
        status=str(row["status"]),
        packet_json=json.loads(str(row["packet_json"])),
        audit_id=(int(row["audit_id"]) if row["audit_id"] is not None else None),
        created_ts=int(row["created_ts"]),
        updated_ts=int(row["updated_ts"]),
    )


def resolve_pinned_view(
    vault: PulseSqliteVault,
    requested_view_name: str | None,
    requested_view_hash: str | None,
) -> tuple[PulseViewProfile, list[str]]:
    """Pin the dispatch to one valid view version.

    A request may name a view and/or a config hash. Version safety rules:

    * Pinning by ``view_config_hash`` requires that exact hash to still be the active
      version; a withdrawn hash fails fast with ``StaleViewVersionError`` so no packet
      or audit row is ever stamped with a withdrawn version.
    * Pinning by ``view_name`` resolves the persisted view when it still exists; a
      removed/unknown view name fails fast. Naming the active view is the normal
      rollback-safe path, while an explicit hash always wins when both are supplied.
    * With no pin, the current active profile is used.
    """
    # Local import keeps the storage->schema module dependency one-directional.
    from fitness_plan_feats.pulse_schema_vault.view_registry import decode_view_row

    active_row = vault.fetch_one(
        "SELECT * FROM profile_view_versions WHERE active_flag = 1 LIMIT 1"
    )
    if active_row is None:
        active_row = vault.fetch_one(
            "SELECT * FROM profile_view_versions ORDER BY modified_ts DESC LIMIT 1"
        )
    if active_row is None:
        raise StaleViewVersionError("No wearable profile view present in vault")
    active_profile = decode_view_row(active_row)

    rollover: list[str] = []
    pinned_name = (requested_view_name or "").strip() or None
    pinned_hash = (requested_view_hash or "").strip() or None

    if pinned_name is None and pinned_hash is None:
        return active_profile, rollover

    # An explicit hash is the strict rollback guard: it must match the live version.
    if pinned_hash is not None:
        if pinned_hash == active_profile.view_config_hash:
            return active_profile, rollover
        stale = vault.fetch_one(
            "SELECT view_name FROM profile_view_versions WHERE view_config_hash = ? LIMIT 1",
            (pinned_hash,),
        )
        stale_name = str(stale["view_name"]) if stale is not None else pinned_hash
        raise StaleViewVersionError(
            f"Pinned view_config_hash {pinned_hash[:12]}... ({stale_name}) was withdrawn; "
            f"active version is {active_profile.view_name} ({active_profile.view_config_hash[:12]}...)"
        )

    # Name-only pin: resolve a still-persisted view (active or historical), reject ghosts.
    if pinned_name is not None and pinned_name != active_profile.view_name:
        named = vault.fetch_one(
            "SELECT * FROM profile_view_versions WHERE view_name = ? LIMIT 1",
            (pinned_name,),
        )
        if named is None:
            raise StaleViewVersionError(
                f"Pinned view {pinned_name} no longer exists; active version is {active_profile.view_name}"
            )
        return decode_view_row(named), rollover

    return active_profile, rollover


def upsert_pending_packet(
    vault: PulseSqliteVault,
    *,
    request_id: str,
    member_id: str,
    packet_id: str,
    slot_index: int,
    profile: PulseViewProfile,
    packet_json: dict[str, Any],
    audit_id: int | None,
    status: str = STATUS_QUEUED,
) -> PendingPacketRecord:
    if status not in VALID_STATUSES:
        raise ValueError(f"Unknown pending packet status: {status}")
    now_ts = int(time.time())
    payload = json.dumps(packet_json, ensure_ascii=False, sort_keys=True)

    def _tx(conn: sqlite3.Connection) -> None:
        conn.execute(
            """
            INSERT INTO pending_reco_packets (
                request_id, member_id, packet_id, slot_index, view_name,
                view_config_hash, status, packet_json, audit_id, created_ts, updated_ts
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(request_id, member_id) DO UPDATE SET
                packet_id = excluded.packet_id,
                slot_index = excluded.slot_index,
                view_name = excluded.view_name,
                view_config_hash = excluded.view_config_hash,
                status = excluded.status,
                packet_json = excluded.packet_json,
                audit_id = excluded.audit_id,
                updated_ts = excluded.updated_ts
            """,
            (
                request_id,
                member_id,
                packet_id,
                int(slot_index),
                profile.view_name,
                profile.view_config_hash,
                status,
                payload,
                audit_id,
                now_ts,
                now_ts,
            ),
        )

    vault.execute_immediate(_tx)
    row = vault.fetch_one(
        "SELECT * FROM pending_reco_packets WHERE request_id = ? AND member_id = ?",
        (request_id, member_id),
    )
    if row is None:  # pragma: no cover - defensive, insert is in the same WAL vault
        raise StaleViewVersionError("Pending packet vanished after upsert")
    return decode_pending_row(row)


def fetch_request_packets(
    vault: PulseSqliteVault,
    request_id: str,
) -> list[PendingPacketRecord]:
    rows = vault.fetch_all(
        "SELECT * FROM pending_reco_packets WHERE request_id = ? ORDER BY slot_index ASC",
        (request_id,),
    )
    return [decode_pending_row(r) for r in rows]


def fetch_packet(vault: PulseSqliteVault, request_id: str, member_id: str) -> PendingPacketRecord | None:
    row = vault.fetch_one(
        "SELECT * FROM pending_reco_packets WHERE request_id = ? AND member_id = ?",
        (request_id, member_id),
    )
    return decode_pending_row(row) if row is not None else None


def _transition_status(
    vault: PulseSqliteVault,
    request_id: str,
    member_id: str | None,
    new_status: str,
    valid_hashes: Sequence[str] | None,
) -> list[PendingPacketRecord]:
    if new_status not in VALID_STATUSES:
        raise ValueError(f"Unknown pending packet status: {new_status}")
    now_ts = int(time.time())

    def _tx(conn: sqlite3.Connection) -> list[str]:
        where = "request_id = ?"
        params: list[Any] = [request_id]
        if member_id is not None:
            where += " AND member_id = ?"
            params.append(member_id)
        if valid_hashes is not None:
            placeholders = ",".join("?" for _ in valid_hashes)
            where += f" AND view_config_hash IN ({placeholders})"
            params.extend(list(valid_hashes))
        cur = conn.execute(
            f"UPDATE pending_reco_packets SET status = ?, updated_ts = ? WHERE {where}",
            [new_status, now_ts, *params],
        )
        return [str(request_id)] * int(cur.rowcount or 0)

    vault.execute_immediate(_tx)
    rows = vault.fetch_all(
        "SELECT * FROM pending_reco_packets WHERE request_id = ? ORDER BY slot_index ASC",
        (request_id,),
    )
    return [decode_pending_row(r) for r in rows]


def mark_delivered(
    vault: PulseSqliteVault,
    request_id: str,
    member_id: str | None = None,
    valid_hashes: Sequence[str] | None = None,
) -> list[PendingPacketRecord]:
    """Move still-valid packets to DELIVERED; withdrawn-version rows stay untouched."""
    return _transition_status(vault, request_id, member_id, STATUS_DELIVERED, valid_hashes)


def supersede_withdrawn(
    vault: PulseSqliteVault,
    request_id: str,
    valid_hashes: Sequence[str],
) -> list[PendingPacketRecord]:
    """Mark QUEUED packets stamped with withdrawn versions as SUPERSEDED."""
    now_ts = int(time.time())

    def _tx(conn: sqlite3.Connection) -> None:
        placeholders = ",".join("?" for _ in valid_hashes) if valid_hashes else "''"
        sql = (
            "UPDATE pending_reco_packets SET status = ?, updated_ts = ? "
            "WHERE request_id = ? AND status = ? "
            f"AND view_config_hash NOT IN ({placeholders})"
        )
        params: list[Any] = [STATUS_SUPERSEDED, now_ts, request_id, STATUS_QUEUED, *list(valid_hashes)]
        conn.execute(sql, params)

    vault.execute_immediate(_tx)
    return fetch_request_packets(vault, request_id)


def active_view_hash(vault: PulseSqliteVault) -> str:
    row = vault.fetch_one(
        "SELECT view_config_hash FROM profile_view_versions WHERE active_flag = 1 LIMIT 1"
    )
    if row is None:
        raise StaleViewVersionError("No active wearable profile view present in vault")
    return str(row["view_config_hash"])

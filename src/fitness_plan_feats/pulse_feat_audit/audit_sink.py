from __future__ import annotations

import json
import sqlite3
import time
from dataclasses import replace
from pathlib import Path
from typing import Any

from fitness_plan_feats.core import PulseSqliteVault, write_atomic_snapshot
from fitness_plan_feats.plan_vector_compiler.contracts import CompiledPlanPacket
from fitness_plan_feats.pulse_schema_vault.contracts import PulseViewProfile
from fitness_plan_feats.rookie_tier_fallback.contracts import RookieFallbackDecision
from .contracts import PulseAuditEntry, PulseAuditStats


def _decode_audit_row(row: sqlite3.Row) -> PulseAuditEntry:
    pkt = json.loads(row["packet_json"])
    return PulseAuditEntry(
        audit_id=int(row["audit_id"]),
        member_id=str(row["member_id"]),
        view_name=str(row["view_name"]),
        view_config_hash=str(row["view_config_hash"]),
        fallback_tier=str(row["fallback_tier"]),
        ood_flagged=bool(row["ood_flagged"]),
        leakage_blocked=int(row["leakage_blocked"]),
        imputed_count=int(row["imputed_count"]),
        cache_generation=int(row["cache_generation"]),
        plan_input_vector=[float(x) for x in pkt.get("plan_input_vector", [])],
        created_ts=int(row["created_ts"]),
        idempotency_key=(str(row["idempotency_key"]) if row["idempotency_key"] is not None else None),
    )


def write_pulse_audit_record(
    vault: PulseSqliteVault,
    profile: PulseViewProfile,
    packet: CompiledPlanPacket,
    decision: RookieFallbackDecision,
    leakage_blocked: int,
    imputed_count: int,
    cache_generation: int,
    idempotency_key: str | None = None,
) -> PulseAuditEntry:
    now_ts = int(time.time())
    first_vec = packet.rows[0].plan_input_vector if packet.rows else []
    packet_payload = {
        "packet_id": packet.packet_id,
        "trigger_codes": list(decision.trigger_codes),
        "plan_input_vector": first_vec,
    }
    packet_json = json.dumps(packet_payload, ensure_ascii=False, sort_keys=True)
    bundle_json = json.dumps(packet.as_dict(), ensure_ascii=False, sort_keys=True)

    def _tx(conn: sqlite3.Connection) -> tuple[int, bool]:
        if idempotency_key is not None:
            existing = conn.execute(
                "SELECT audit_id FROM pulse_audit_trail WHERE idempotency_key = ? LIMIT 1",
                (idempotency_key,),
            ).fetchone()
            if existing is not None:
                return int(existing["audit_id"]), True

        conn.execute(
            """
            INSERT OR REPLACE INTO coach_snapshot_index (
                packet_id, view_config_hash, batch_width, bundle_json, written_ts
            ) VALUES (?, ?, ?, ?, ?)
            """,
            (packet.packet_id, profile.view_config_hash, packet.batch_width, bundle_json, now_ts),
        )
        cur = conn.execute(
            """
            INSERT INTO pulse_audit_trail (
                member_id, view_name, view_config_hash, fallback_tier,
                ood_flagged, leakage_blocked, imputed_count, cache_generation,
                packet_json, created_ts, idempotency_key
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                decision.member_id,
                profile.view_name,
                profile.view_config_hash,
                decision.fallback_tier,
                1 if decision.ood_flagged else 0,
                int(leakage_blocked),
                int(imputed_count),
                int(cache_generation),
                packet_json,
                now_ts,
                idempotency_key,
            ),
        )
        return int(cur.lastrowid or 0), False

    audit_id, replayed = vault.execute_immediate(_tx)
    if replayed:
        row = vault.fetch_one(
            "SELECT * FROM pulse_audit_trail WHERE audit_id = ?",
            (audit_id,),
        )
        if row is not None:
            return replace(_decode_audit_row(row), replayed=True)
    return PulseAuditEntry(
        audit_id=audit_id,
        member_id=decision.member_id,
        view_name=profile.view_name,
        view_config_hash=profile.view_config_hash,
        fallback_tier=decision.fallback_tier,
        ood_flagged=decision.ood_flagged,
        leakage_blocked=int(leakage_blocked),
        imputed_count=int(imputed_count),
        cache_generation=int(cache_generation),
        plan_input_vector=list(first_vec),
        created_ts=now_ts,
        idempotency_key=idempotency_key,
        replayed=False,
    )


def write_member_audit_on_connection(
    conn: sqlite3.Connection,
    *,
    request_id: str,
    slot_index: int,
    profile: PulseViewProfile,
    packet: CompiledPlanPacket,
    decision: RookieFallbackDecision,
    leakage_blocked: int,
    imputed_count: int,
    cache_generation: int,
    idempotency_key: str | None,
    status: str,
) -> PulseAuditEntry:
    """Write one member's audit + pending packet row on an already-open transaction.

    Returns a replayed entry (without writing) when the idempotency key already exists.
    Streaming one member at a time keeps peak memory bounded for large busy-hour batches.
    """
    now_ts = int(time.time())
    first_vec = packet.rows[0].plan_input_vector if packet.rows else []

    if idempotency_key is not None:
        existing = conn.execute(
            "SELECT audit_id FROM pulse_audit_trail WHERE idempotency_key = ? LIMIT 1",
            (idempotency_key,),
        ).fetchone()
        if existing is not None:
            row = conn.execute(
                "SELECT * FROM pulse_audit_trail WHERE audit_id = ?",
                (int(existing["audit_id"]),),
            ).fetchone()
            return replace(_decode_audit_row(row), replayed=True)

    packet_payload = {
        "packet_id": packet.packet_id,
        "trigger_codes": list(decision.trigger_codes),
        "plan_input_vector": first_vec,
    }
    packet_json = json.dumps(packet_payload, ensure_ascii=False, sort_keys=True)
    bundle_json = json.dumps(packet.as_dict(), ensure_ascii=False, sort_keys=True)

    conn.execute(
        """
        INSERT OR REPLACE INTO coach_snapshot_index (
            packet_id, view_config_hash, batch_width, bundle_json, written_ts
        ) VALUES (?, ?, ?, ?, ?)
        """,
        (packet.packet_id, profile.view_config_hash, packet.batch_width, bundle_json, now_ts),
    )
    cur = conn.execute(
        """
        INSERT INTO pulse_audit_trail (
            member_id, view_name, view_config_hash, fallback_tier,
            ood_flagged, leakage_blocked, imputed_count, cache_generation,
            packet_json, created_ts, idempotency_key
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        (
            decision.member_id,
            profile.view_name,
            profile.view_config_hash,
            decision.fallback_tier,
            1 if decision.ood_flagged else 0,
            int(leakage_blocked),
            int(imputed_count),
            int(cache_generation),
            packet_json,
            now_ts,
            idempotency_key,
        ),
    )
    audit_id = int(cur.lastrowid or 0)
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
            decision.member_id,
            packet.packet_id,
            int(slot_index),
            profile.view_name,
            profile.view_config_hash,
            status,
            bundle_json,
            audit_id,
            now_ts,
            now_ts,
        ),
    )
    return PulseAuditEntry(
        audit_id=audit_id,
        member_id=decision.member_id,
        view_name=profile.view_name,
        view_config_hash=profile.view_config_hash,
        fallback_tier=decision.fallback_tier,
        ood_flagged=decision.ood_flagged,
        leakage_blocked=int(leakage_blocked),
        imputed_count=int(imputed_count),
        cache_generation=int(cache_generation),
        plan_input_vector=list(first_vec),
        created_ts=now_ts,
        idempotency_key=idempotency_key,
        replayed=False,
    )


def write_audit_batch(
    vault: PulseSqliteVault,
    items: list[dict[str, Any]],
) -> list[PulseAuditEntry]:
    """Persist many member audits + pending packets atomically on one connection."""
    with vault.transaction() as conn:
        return [
            write_member_audit_on_connection(
                conn,
                request_id=item["request_id"],
                slot_index=item["slot"].slot_index,
                profile=item["profile"],
                packet=item["packet"],
                decision=item["decision"],
                leakage_blocked=item["leakage_blocked"],
                imputed_count=item["imputed_count"],
                cache_generation=item["cache_generation"],
                idempotency_key=item["idempotency_key"],
                status=item["status"],
            )
            for item in items
        ]


def fetch_pulse_audits(vault: PulseSqliteVault, limit: int = 50) -> list[PulseAuditEntry]:
    rows = vault.fetch_all(
        "SELECT * FROM pulse_audit_trail ORDER BY audit_id DESC LIMIT ?",
        (max(1, int(limit)),),
    )
    return [_decode_audit_row(r) for r in rows]


def aggregate_audit_stats(entries: list[PulseAuditEntry]) -> PulseAuditStats:
    ood_total = 0
    rookie_total = 0
    leak_sum = 0
    imp_sum = 0
    hashes: list[str] = []
    seen: set[str] = set()
    tiers: dict[str, int] = {}

    for e in entries:
        if e.ood_flagged:
            ood_total += 1
        if e.fallback_tier != "TIER_0_MATURE_LIVE":
            rookie_total += 1
        leak_sum += e.leakage_blocked
        imp_sum += e.imputed_count
        if e.view_config_hash not in seen:
            seen.add(e.view_config_hash)
            hashes.append(e.view_config_hash)
        tiers[e.fallback_tier] = tiers.get(e.fallback_tier, 0) + 1

    return PulseAuditStats(
        total_audits=len(entries),
        ood_count=ood_total,
        rookie_fallback_count=rookie_total,
        total_leakage_blocked=leak_sum,
        total_imputed_fields=imp_sum,
        view_hashes_seen=hashes,
        tier_breakdown=tiers,
    )


def dump_audit_bundle(vault: PulseSqliteVault, out_path: str | Path, limit: int = 100) -> dict[str, Any]:
    rows = fetch_pulse_audits(vault, limit=limit)
    stats = aggregate_audit_stats(rows)
    bundle = {"stats": stats.as_dict(), "audits": [r.as_dict() for r in rows]}
    write_atomic_snapshot(out_path, bundle)
    return bundle

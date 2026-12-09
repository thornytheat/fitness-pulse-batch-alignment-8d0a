from __future__ import annotations

import json
import sqlite3
import time
from pathlib import Path
from typing import Any

from fitness_plan_feats.core import PulseSqliteVault, write_atomic_snapshot
from fitness_plan_feats.plan_vector_compiler.contracts import CompiledPlanPacket
from fitness_plan_feats.pulse_schema_vault.contracts import PulseViewProfile
from fitness_plan_feats.rookie_tier_fallback.contracts import RookieFallbackDecision
from .contracts import PulseAuditEntry, PulseAuditStats


def write_pulse_audit_record(
    vault: PulseSqliteVault,
    profile: PulseViewProfile,
    packet: CompiledPlanPacket,
    decision: RookieFallbackDecision,
    leakage_blocked: int,
    imputed_count: int,
    cache_generation: int,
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

    def _tx(conn: sqlite3.Connection) -> int:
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
                packet_json, created_ts
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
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
            ),
        )
        return int(cur.lastrowid or 0)

    audit_id = vault.execute_immediate(_tx)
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
    )


def fetch_pulse_audits(vault: PulseSqliteVault, limit: int = 50) -> list[PulseAuditEntry]:
    rows = vault.fetch_all(
        "SELECT * FROM pulse_audit_trail ORDER BY audit_id DESC LIMIT ?",
        (max(1, int(limit)),),
    )
    entries: list[PulseAuditEntry] = []
    for r in rows:
        pkt = json.loads(r["packet_json"])
        entries.append(
            PulseAuditEntry(
                audit_id=int(r["audit_id"]),
                member_id=str(r["member_id"]),
                view_name=str(r["view_name"]),
                view_config_hash=str(r["view_config_hash"]),
                fallback_tier=str(r["fallback_tier"]),
                ood_flagged=bool(r["ood_flagged"]),
                leakage_blocked=int(r["leakage_blocked"]),
                imputed_count=int(r["imputed_count"]),
                cache_generation=int(r["cache_generation"]),
                plan_input_vector=[float(x) for x in pkt.get("plan_input_vector", [])],
                created_ts=int(r["created_ts"]),
            )
        )
    return entries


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

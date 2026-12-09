from __future__ import annotations

import hashlib
import json
import sqlite3
import time
from typing import Any

from fitness_plan_feats.core import (
    OptimisticCasError,
    PulseSqliteVault,
    PulseVaultError,
    ViewIntervalOverlapError,
)
from .contracts import CardioMomentBand, PulseViewProfile


def build_view_config_hash(spec: dict[str, Any]) -> str:
    """Compute canonical SHA-256 fingerprint for wearable heart-rate view config."""
    normalized_moments = {}
    for metric, band in sorted((spec.get("cardio_moments") or {}).items()):
        normalized_moments[str(metric)] = {
            "mu": round(float(band.get("mu", 0.0)), 6),
            "sigma": round(float(band.get("sigma", 1.0)), 6),
        }
    canonical_obj = {
        "view_name": str(spec["view_name"]),
        "cas_token": int(spec["cas_token"]),
        "valid_from_ts": int(spec["valid_from_ts"]),
        "valid_to_ts": int(spec["valid_to_ts"]),
        "field_remaps": {str(k): str(v) for k, v in sorted((spec.get("field_remaps") or {}).items())},
        "zone_priors": {str(k): round(float(v), 8) for k, v in sorted((spec.get("zone_priors") or {}).items())},
        "cardio_moments": normalized_moments,
    }
    encoded = json.dumps(canonical_obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return hashlib.sha256(encoded.encode("utf-8")).hexdigest()


def check_half_open_interval_collision(
    candidate_name: str,
    from_ts: int,
    to_ts: int,
    rows: list[sqlite3.Row],
) -> None:
    """Ensure [valid_from_ts, valid_to_ts) does not overlap any sibling view interval."""
    if from_ts >= to_ts:
        raise ViewIntervalOverlapError(
            f"View {candidate_name} requires valid_from_ts < valid_to_ts, got [{from_ts}, {to_ts})"
        )
    for row in rows:
        other = str(row["view_name"])
        if other == candidate_name:
            continue
        other_from = int(row["valid_from_ts"])
        other_to = int(row["valid_to_ts"])
        if from_ts < other_to and other_from < to_ts:
            raise ViewIntervalOverlapError(
                f"View {candidate_name} [{from_ts}, {to_ts}) collides with {other} [{other_from}, {other_to})"
            )


def remap_wearable_record(raw_workout: dict[str, Any], field_remaps: dict[str, str]) -> tuple[dict[str, Any], int]:
    """Migrate legacy wearable metric keys into active view canonical keys."""
    migrated: dict[str, Any] = {}
    remap_hits = 0
    for key, val in raw_workout.items():
        canon = field_remaps.get(key, key)
        if canon != key:
            remap_hits += 1
        if canon not in migrated or canon == key:
            migrated[canon] = val
    return migrated, remap_hits


def decode_view_row(row: sqlite3.Row) -> PulseViewProfile:
    spec = json.loads(row["spec_blob"])
    moments = {
        str(k): CardioMomentBand.parse(v)
        for k, v in (spec.get("cardio_moments") or {}).items()
    }
    return PulseViewProfile(
        view_name=str(row["view_name"]),
        cas_token=int(row["cas_token"]),
        valid_from_ts=int(row["valid_from_ts"]),
        valid_to_ts=int(row["valid_to_ts"]),
        field_remaps={str(k): str(v) for k, v in (spec.get("field_remaps") or {}).items()},
        zone_priors={str(k): float(v) for k, v in (spec.get("zone_priors") or {}).items()},
        cardio_moments=moments,
        view_config_hash=str(row["view_config_hash"]),
        active_flag=bool(row["active_flag"]),
        modified_ts=int(row["modified_ts"]),
    )


def commit_view_cas(
    vault: PulseSqliteVault,
    view_spec: dict[str, Any],
    expected_cas_token: int | None,
    activate: bool = True,
) -> tuple[PulseViewProfile, str | None]:
    """Upsert wearable profile view inside exclusive transaction verifying CAS token."""
    view_name = str(view_spec["view_name"])
    from_ts = int(view_spec["valid_from_ts"])
    to_ts = int(view_spec["valid_to_ts"])
    now_ts = int(time.time())

    def _tx(conn: sqlite3.Connection) -> tuple[PulseViewProfile, str | None]:
        prev_row = conn.execute(
            "SELECT view_config_hash FROM profile_view_versions WHERE active_flag = 1 LIMIT 1"
        ).fetchone()
        prior_hash = str(prev_row["view_config_hash"]) if prev_row else None

        all_rows = conn.execute(
            "SELECT view_name, valid_from_ts, valid_to_ts FROM profile_view_versions"
        ).fetchall()
        check_half_open_interval_collision(view_name, from_ts, to_ts, list(all_rows))

        cur_row = conn.execute(
            "SELECT cas_token FROM profile_view_versions WHERE view_name = ?",
            (view_name,),
        ).fetchone()
        current_cas = int(cur_row["cas_token"]) if cur_row is not None else 0

        if expected_cas_token is not None and current_cas != expected_cas_token:
            raise OptimisticCasError(
                f"CAS mismatch for {view_name}: expected {expected_cas_token}, persisted {current_cas}"
            )

        next_cas = current_cas + 1
        enriched = dict(view_spec)
        enriched["cas_token"] = next_cas
        cfg_hash = build_view_config_hash(enriched)
        blob = json.dumps(enriched, sort_keys=True, ensure_ascii=False)

        if activate:
            conn.execute("UPDATE profile_view_versions SET active_flag = 0 WHERE active_flag = 1")

        if cur_row is None:
            conn.execute(
                """
                INSERT INTO profile_view_versions (
                    view_name, cas_token, valid_from_ts, valid_to_ts,
                    view_config_hash, spec_blob, active_flag, modified_ts
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (view_name, next_cas, from_ts, to_ts, cfg_hash, blob, 1 if activate else 0, now_ts),
            )
        else:
            conn.execute(
                """
                UPDATE profile_view_versions
                SET cas_token = ?, valid_from_ts = ?, valid_to_ts = ?,
                    view_config_hash = ?, spec_blob = ?, active_flag = ?, modified_ts = ?
                WHERE view_name = ?
                """,
                (next_cas, from_ts, to_ts, cfg_hash, blob, 1 if activate else 0, now_ts, view_name),
            )

        saved = conn.execute(
            "SELECT * FROM profile_view_versions WHERE view_name = ?",
            (view_name,),
        ).fetchone()
        if saved is None:
            raise PulseVaultError(f"Missing persisted profile view {view_name}")
        return decode_view_row(saved), prior_hash

    return vault.execute_immediate(_tx)

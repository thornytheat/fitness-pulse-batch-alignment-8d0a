from __future__ import annotations

import json
import os
import sqlite3
import tempfile
from pathlib import Path
from typing import Any


class PulseVaultError(Exception):
    """Domain storage error for fitness wearable profile views and audits."""


class ViewIntervalOverlapError(PulseVaultError):
    """Raised when profile view valid intervals [from, to) collide."""


class OptimisticCasError(PulseVaultError):
    """Raised when CAS token mismatches persisted profile view version."""


class StaleViewVersionError(PulseVaultError):
    """Raised when a pinned view version is no longer active/valid at dispatch time."""


class PulseSqliteVault:
    """SQLite WAL vault wrapper managing schema bootstrap and exclusive transactions."""

    SCHEMA_SQL: tuple[str, ...] = (
        """
        CREATE TABLE IF NOT EXISTS profile_view_versions (
            view_name TEXT PRIMARY KEY,
            cas_token INTEGER NOT NULL,
            valid_from_ts INTEGER NOT NULL,
            valid_to_ts INTEGER NOT NULL,
            view_config_hash TEXT NOT NULL,
            spec_blob TEXT NOT NULL,
            active_flag INTEGER NOT NULL DEFAULT 0,
            modified_ts INTEGER NOT NULL
        )
        """,
        """
        CREATE TABLE IF NOT EXISTS pulse_audit_trail (
            audit_id INTEGER PRIMARY KEY AUTOINCREMENT,
            member_id TEXT NOT NULL,
            view_name TEXT NOT NULL,
            view_config_hash TEXT NOT NULL,
            fallback_tier TEXT NOT NULL,
            ood_flagged INTEGER NOT NULL,
            leakage_blocked INTEGER NOT NULL,
            imputed_count INTEGER NOT NULL,
            cache_generation INTEGER NOT NULL,
            packet_json TEXT NOT NULL,
            created_ts INTEGER NOT NULL,
            idempotency_key TEXT
        )
        """,
        """
        CREATE TABLE IF NOT EXISTS coach_snapshot_index (
            packet_id TEXT PRIMARY KEY,
            view_config_hash TEXT NOT NULL,
            batch_width INTEGER NOT NULL,
            bundle_json TEXT NOT NULL,
            written_ts INTEGER NOT NULL
        )
        """,
        """
        CREATE TABLE IF NOT EXISTS pending_reco_packets (
            request_id TEXT NOT NULL,
            member_id TEXT NOT NULL,
            packet_id TEXT NOT NULL,
            slot_index INTEGER NOT NULL,
            view_name TEXT NOT NULL,
            view_config_hash TEXT NOT NULL,
            status TEXT NOT NULL,
            packet_json TEXT NOT NULL,
            audit_id INTEGER,
            created_ts INTEGER NOT NULL,
            updated_ts INTEGER NOT NULL,
            PRIMARY KEY (request_id, member_id)
        )
        """,
    )

    INDEX_SQL: tuple[str, ...] = (
        """
        CREATE UNIQUE INDEX IF NOT EXISTS idx_pulse_audit_idempotency
            ON pulse_audit_trail(idempotency_key)
            WHERE idempotency_key IS NOT NULL
        """,
        """
        CREATE INDEX IF NOT EXISTS idx_pending_packets_status
            ON pending_reco_packets(status, view_config_hash)
        """,
    )

    def __init__(self, vault_path: str | Path) -> None:
        self.vault_path = Path(vault_path)
        self.vault_path.parent.mkdir(parents=True, exist_ok=True)
        self._bootstrap()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.vault_path), timeout=12.0, isolation_level=None)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL")
        conn.execute("PRAGMA synchronous=NORMAL")
        return conn

    def _bootstrap(self) -> None:
        conn = self._connect()
        try:
            for ddl in self.SCHEMA_SQL:
                conn.execute(ddl)
            # Migrate legacy tables before creating indexes that depend on new columns.
            self._migrate_legacy_schema(conn)
            for ddl in self.INDEX_SQL:
                conn.execute(ddl)
        finally:
            conn.close()

    def _migrate_legacy_schema(self, conn: sqlite3.Connection) -> None:
        """Add columns introduced after the initial snapshot without dropping WAL data."""
        audit_cols = {str(r["name"]) for r in conn.execute("PRAGMA table_info(pulse_audit_trail)").fetchall()}
        if "idempotency_key" not in audit_cols:
            conn.execute("ALTER TABLE pulse_audit_trail ADD COLUMN idempotency_key TEXT")

    def fetch_all(self, query: str, params: tuple[Any, ...] = ()) -> list[sqlite3.Row]:
        conn = self._connect()
        try:
            return list(conn.execute(query, params).fetchall())
        finally:
            conn.close()

    def fetch_one(self, query: str, params: tuple[Any, ...] = ()) -> sqlite3.Row | None:
        conn = self._connect()
        try:
            return conn.execute(query, params).fetchone()
        finally:
            conn.close()

    def execute_immediate(self, fn: Any) -> Any:
        conn = self._connect()
        try:
            conn.execute("BEGIN IMMEDIATE")
            result = fn(conn)
            conn.execute("COMMIT")
            return result
        except Exception:
            conn.execute("ROLLBACK")
            raise
        finally:
            conn.close()

    def transaction(self) -> "ImmediateTransaction":
        """Explicit transaction context for batching multiple writes on one connection."""
        return ImmediateTransaction(self)


class ImmediateTransaction:
    """Context manager holding one WAL connection across several statements."""

    def __init__(self, vault: "PulseSqliteVault") -> None:
        self._vault = vault
        self._conn: sqlite3.Connection | None = None

    def __enter__(self) -> sqlite3.Connection:
        self._conn = self._vault._connect()
        self._conn.execute("BEGIN IMMEDIATE")
        return self._conn

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        assert self._conn is not None
        try:
            if exc_type is None:
                self._conn.execute("COMMIT")
            else:
                self._conn.execute("ROLLBACK")
        finally:
            self._conn.close()
            self._conn = None


def write_atomic_snapshot(target_file: str | Path, data: Any) -> Path:
    dest = Path(target_file)
    dest.parent.mkdir(parents=True, exist_ok=True)
    serialized = json.dumps(data, ensure_ascii=False, indent=2) + "\n"
    fd, temp_name = tempfile.mkstemp(prefix=f"{dest.stem}_", suffix=".json.tmp", dir=str(dest.parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(serialized)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(temp_name, dest)
    except Exception:
        if os.path.exists(temp_name):
            os.remove(temp_name)
        raise
    return dest


def read_policy_settings(policy_file: str | Path | None = None) -> dict[str, Any]:
    paths: list[Path] = []
    if policy_file is not None:
        paths.append(Path(policy_file))
    env_file = os.environ.get("FITNESS_POLICY_FILE")
    if env_file:
        paths.append(Path(env_file))
    paths.append(Path(__file__).resolve().parents[3] / "configs" / "pulse_profile_policy.json")
    for p in paths:
        if p.is_file():
            return json.loads(p.read_text(encoding="utf-8"))
    return {
        "service": "fitness_plan_feats",
        "active_view_name": "pulse_view_v2",
        "chan_variance_floor": 1e-8,
        "ood_js_threshold": 0.22,
        "ood_z_radius": 3.2,
        "rookie_min_sessions": 3,
        "rookie_tenure_days": 14,
        "max_packet_steps": 8,
    }

from __future__ import annotations

import math
from typing import Any

from .contracts import CleanWorkoutSample, LeakageBlockEntry, OofPitReport


def _coerce_optional_metric(val: Any) -> float | None:
    if val is None or isinstance(val, bool):
        return None
    try:
        num = float(val)
        if not math.isfinite(num):
            return None
        return num
    except (TypeError, ValueError):
        return None


def _coerce_zone(raw: Any) -> str | None:
    if raw is None:
        return None
    text = str(raw).strip().lower()
    if not text or text in {"null", "none", "nan"}:
        return None
    return text


def apply_oof_and_pit_shield(
    member_id: str,
    workouts: list[dict[str, Any]],
    session_anchor_ts: int,
    target_fold: int | None = None,
    anchor_lag_sec: int = 0,
) -> OofPitReport:
    """Enforce point-in-time cutoff and Out-Of-Fold isolation on member workouts."""
    cutoff_ts = int(session_anchor_ts) - max(0, int(anchor_lag_sec))
    clean_rows: list[CleanWorkoutSample] = []
    blocked: list[LeakageBlockEntry] = []
    pit_count = 0
    oof_count = 0

    for item in workouts:
        wid = str(item.get("workout_id") or "").strip()
        ts_raw = item.get("recorded_ts")
        fold_raw = item.get("fold_id")
        rec_ts = int(ts_raw) if isinstance(ts_raw, (int, float)) and not isinstance(ts_raw, bool) else -1
        fold_id = int(fold_raw) if isinstance(fold_raw, (int, float)) and not isinstance(fold_raw, bool) else -1

        if not wid or rec_ts <= 0:
            pit_count += 1
            blocked.append(LeakageBlockEntry(wid or "<unknown>", "INVALID_TIMESTAMP", rec_ts, fold_id))
            continue

        if rec_ts > cutoff_ts:
            pit_count += 1
            blocked.append(LeakageBlockEntry(wid, "FUTURE_POST_ANCHOR_WORKOUT", rec_ts, fold_id))
            continue

        if target_fold is not None and fold_id == int(target_fold):
            oof_count += 1
            blocked.append(LeakageBlockEntry(wid, "SAME_FOLD_OOF_LEAKAGE", rec_ts, fold_id))
            continue

        clean_rows.append(
            CleanWorkoutSample(
                workout_id=wid,
                recorded_ts=rec_ts,
                fold_id=fold_id,
                resting_hr_bpm=_coerce_optional_metric(item.get("resting_hr_bpm")),
                rmssd_ms=_coerce_optional_metric(item.get("rmssd_ms")),
                vo2_max_mlkg=_coerce_optional_metric(item.get("vo2_max_mlkg")),
                session_hr_bpm=_coerce_optional_metric(item.get("session_hr_bpm")),
                zone=_coerce_zone(item.get("zone")),
            )
        )

    clean_rows.sort(key=lambda w: (w.recorded_ts, w.workout_id))
    deduped: list[CleanWorkoutSample] = []
    seen_ids: set[str] = set()
    for row in clean_rows:
        if row.workout_id in seen_ids:
            continue
        seen_ids.add(row.workout_id)
        deduped.append(row)

    return OofPitReport(
        member_id=member_id,
        session_anchor_ts=int(session_anchor_ts),
        target_fold=target_fold,
        surviving_workouts=deduped,
        blocked_entries=blocked,
        pit_blocked_count=pit_count,
        oof_blocked_count=oof_count,
    )

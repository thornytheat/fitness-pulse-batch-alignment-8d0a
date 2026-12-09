from __future__ import annotations

import math
from typing import Sequence

from fitness_plan_feats.pulse_schema_vault.contracts import PulseViewProfile
from fitness_plan_feats.workout_oof_guard.contracts import CleanWorkoutSample
from .contracts import ImputationResult, ImputedWorkoutPoint

DEFAULT_AGE_RESTING_HR: dict[str, float] = {
    "18-29": 64.0,
    "30-44": 68.0,
    "45-59": 71.0,
    "60+": 74.0,
}


def safe_channel_mean(values: Sequence[float | None], fallback: float) -> tuple[float, bool]:
    """Compute finite mean of non-null samples; return fallback when all missing."""
    valid = [float(v) for v in values if v is not None and math.isfinite(float(v))]
    if not valid:
        return float(fallback), True
    return math.fsum(valid) / len(valid), False


def compute_zone_distribution_safe(
    samples: Sequence[CleanWorkoutSample],
    zone_keys: Sequence[str],
) -> tuple[dict[str, float], str, int]:
    """Build zone shares safely guarding empty or all-null zone buckets."""
    counts: dict[str, int] = {z: 0 for z in sorted(zone_keys)}
    valid_zones = 0
    for sample in samples:
        if sample.zone is not None and sample.zone.strip():
            zname = sample.zone.strip().lower()
            counts[zname] = counts.get(zname, 0) + 1
            valid_zones += 1
    if valid_zones == 0:
        return {k: 0.0 for k in counts}, "EMPTY_ZONE_BUCKET", 0
    shares = {k: round(cnt / valid_zones, 6) for k, cnt in counts.items()}
    return shares, "OK", valid_zones


def impute_sensor_dropouts(
    member_id: str,
    age_bracket: str,
    samples: Sequence[CleanWorkoutSample],
    profile: PulseViewProfile,
    age_resting_priors: dict[str, float] | None = None,
) -> ImputationResult:
    """Impute missing wearable heart-rate signals using member observed mean then view/age priors."""
    age_map = age_resting_priors or DEFAULT_AGE_RESTING_HR
    age_rhr = float(age_map.get(age_bracket, profile.cardio_moments.get("resting_hr").mu if "resting_hr" in profile.cardio_moments else 68.0))
    view_rmssd = profile.cardio_moments["rmssd"].mu if "rmssd" in profile.cardio_moments else 45.0
    view_vo2 = profile.cardio_moments["vo2"].mu if "vo2" in profile.cardio_moments else 42.0
    default_session_hr = age_rhr * 2.0

    zone_dist, zone_status, valid_zone_count = compute_zone_distribution_safe(
        samples,
        list(profile.zone_priors.keys()),
    )

    if not samples:
        return ImputationResult(
            member_id=member_id,
            age_bracket=age_bracket,
            points=[],
            zone_distribution=zone_dist,
            zone_bucket_status="EMPTY_WORKOUT_BUCKET",
            all_missing_guarded=True,
            imputed_field_count=0,
            valid_zone_count=0,
        )

    rhr_mean, rhr_all_miss = safe_channel_mean([s.resting_hr_bpm for s in samples], age_rhr)
    rmssd_mean, rmssd_all_miss = safe_channel_mean([s.rmssd_ms for s in samples], view_rmssd)
    vo2_mean, vo2_all_miss = safe_channel_mean([s.vo2_max_mlkg for s in samples], view_vo2)
    shr_mean, shr_all_miss = safe_channel_mean([s.session_hr_bpm for s in samples], default_session_hr)

    points: list[ImputedWorkoutPoint] = []
    imputed_total = 0
    for s in samples:
        imputed_fields: list[str] = []
        rhr = s.resting_hr_bpm if s.resting_hr_bpm is not None else rhr_mean
        if s.resting_hr_bpm is None:
            imputed_fields.append("resting_hr_bpm")
        rmssd = s.rmssd_ms if s.rmssd_ms is not None else rmssd_mean
        if s.rmssd_ms is None:
            imputed_fields.append("rmssd_ms")
        vo2 = s.vo2_max_mlkg if s.vo2_max_mlkg is not None else vo2_mean
        if s.vo2_max_mlkg is None:
            imputed_fields.append("vo2_max_mlkg")
        shr = s.session_hr_bpm if s.session_hr_bpm is not None else shr_mean
        if s.session_hr_bpm is None:
            imputed_fields.append("session_hr_bpm")
        z_val = s.zone if s.zone is not None else "z2_endurance"
        if s.zone is None:
            imputed_fields.append("zone")
        imputed_total += len(imputed_fields)
        points.append(
            ImputedWorkoutPoint(
                workout_id=s.workout_id,
                recorded_ts=s.recorded_ts,
                resting_hr_bpm=round(float(rhr), 6),
                rmssd_ms=round(float(rmssd), 6),
                vo2_max_mlkg=round(float(vo2), 6),
                session_hr_bpm=round(float(shr), 6),
                zone=z_val,
                imputed_fields=imputed_fields,
            )
        )

    all_missing_guarded = (rhr_all_miss and rmssd_all_miss and vo2_all_miss and shr_all_miss) or (valid_zone_count == 0)
    return ImputationResult(
        member_id=member_id,
        age_bracket=age_bracket,
        points=points,
        zone_distribution=zone_dist,
        zone_bucket_status=zone_status,
        all_missing_guarded=all_missing_guarded,
        imputed_field_count=imputed_total,
        valid_zone_count=valid_zone_count,
    )

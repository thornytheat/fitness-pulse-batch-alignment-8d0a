from __future__ import annotations

import math
from typing import Sequence

from fitness_plan_feats.cardio_zscore_norm.contracts import CardioNormBundle
from fitness_plan_feats.pulse_schema_vault.contracts import PulseViewProfile
from .contracts import RookieFallbackDecision


def compute_zone_js_divergence(
    observed_dist: dict[str, float],
    prior_dist: dict[str, float],
    eps: float = 1e-6,
) -> float:
    """Compute bounded Jensen-Shannon divergence between member zone dist and view prior."""
    obs_total = math.fsum(max(0.0, float(v)) for v in observed_dist.values())
    prior_total = math.fsum(max(0.0, float(v)) for v in prior_dist.values())
    if obs_total <= 0.0 or prior_total <= 0.0:
        return 0.0

    keys = sorted(set(observed_dist.keys()) | set(prior_dist.keys()))
    p_raw = {k: max(eps, max(0.0, float(prior_dist.get(k, 0.0))) / prior_total) for k in keys}
    q_raw = {k: max(eps, max(0.0, float(observed_dist.get(k, 0.0))) / obs_total) for k in keys}
    p_norm = math.fsum(p_raw.values())
    q_norm = math.fsum(q_raw.values())

    div = 0.0
    for k in keys:
        p = p_raw[k] / p_norm
        q = q_raw[k] / q_norm
        m = 0.5 * (p + q)
        div += 0.5 * (p * math.log(p / m) + q * math.log(q / m))
    return max(0.0, div)


def build_age_prior_vector(age_bracket: str, profile: PulseViewProfile) -> list[float]:
    """Synthesize deterministic age-bracket cardio prior vector anchored to view hash."""
    bracket_offsets = {
        "18-29": (-0.18, 0.22, 0.28, 0.05, 0.58),
        "30-44": (0.02, 0.04, 0.06, 0.0, 0.52),
        "45-59": (0.24, -0.18, -0.22, -0.05, 0.45),
        "60+": (0.42, -0.35, -0.45, -0.10, 0.36),
    }
    base = bracket_offsets.get(age_bracket, (0.0, 0.0, 0.0, 0.0, 0.48))
    endurance_share = float(profile.zone_priors.get("z2_endurance", 0.36))
    return [
        round(base[0], 6),
        round(base[1], 6),
        round(base[2], 6),
        round(base[3], 6),
        round(0.7 * base[4] + 0.3 * endurance_share, 6),
    ]


def decide_rookie_and_ood_fallback(
    member_id: str,
    age_bracket: str,
    tenure_days: int,
    norm_bundle: CardioNormBundle,
    zone_distribution: dict[str, float],
    all_missing_guarded: bool,
    profile: PulseViewProfile,
    age_prior_vec: Sequence[float],
    rookie_min_sessions: int = 3,
    rookie_tenure_days: int = 14,
    ood_js_threshold: float = 0.22,
    ood_z_radius: float = 3.2,
    cache_generation: int = 1,
) -> RookieFallbackDecision:
    """Evaluate OOD drift and rookie tenure to select multi-tier fallback."""
    n_sessions = len(norm_bundle.steps)
    is_rookie = (tenure_days < rookie_tenure_days) or (n_sessions < rookie_min_sessions)

    live_vec = list(norm_bundle.member_profile_vec[:5])
    while len(live_vec) < 5:
        live_vec.append(0.0)

    z_radius = math.sqrt(math.fsum(v * v for v in live_vec[:4]))
    js_score = compute_zone_js_divergence(zone_distribution, profile.zone_priors)
    ood_flagged = (js_score >= ood_js_threshold) or (z_radius >= ood_z_radius)

    codes: list[str] = []
    if n_sessions == 0:
        codes.append("NO_VALID_SESSIONS")
    if all_missing_guarded:
        codes.append("SENSOR_ALL_MISSING_GUARDED")
    if is_rookie:
        codes.append(f"ROOKIE_MEMBER(tenure={tenure_days}d,sessions={n_sessions})")
    if ood_flagged:
        codes.append(f"OOD_DRIFT(js={js_score:.4f},z_rad={z_radius:.4f})")

    prior_list = [float(x) for x in age_prior_vec[:5]]
    if n_sessions == 0 or all_missing_guarded:
        tier = "TIER_2_AGE_BRACKET_PRIOR"
        out_vec = [round(x, 8) for x in prior_list]
        degraded = True
    elif ood_flagged:
        tier = "TIER_3_OOD_SAFE_FALLBACK"
        out_vec = [round(0.20 * lv + 0.80 * pv, 8) for lv, pv in zip(live_vec, prior_list)]
        degraded = True
    elif is_rookie:
        tier = "TIER_1_ROOKIE_SPARSE_BLEND"
        alpha = max(0.25, min(0.75, n_sessions / max(1, rookie_min_sessions)))
        out_vec = [round(alpha * lv + (1.0 - alpha) * pv, 8) for lv, pv in zip(live_vec, prior_list)]
        degraded = True
    else:
        tier = "TIER_0_MATURE_LIVE"
        out_vec = [round(lv, 8) for lv in live_vec]
        degraded = False

    return RookieFallbackDecision(
        member_id=member_id,
        view_config_hash=profile.view_config_hash,
        fallback_tier=tier,
        is_rookie=is_rookie,
        ood_flagged=ood_flagged,
        js_drift_score=round(js_score, 6),
        z_radius=round(z_radius, 6),
        degraded_flag=degraded,
        blended_profile_vec=out_vec,
        cache_generation=cache_generation,
        trigger_codes=codes,
    )

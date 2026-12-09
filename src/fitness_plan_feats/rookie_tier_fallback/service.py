from __future__ import annotations

from fitness_plan_feats.cardio_zscore_norm.contracts import CardioNormBundle
from fitness_plan_feats.pulse_schema_vault.contracts import PulseViewProfile
from .contracts import RookieFallbackDecision
from .tier_fallback import build_age_prior_vector, decide_rookie_and_ood_fallback


class RookieTierFallbackService:
    """Applies OOD drift detection and rookie cold-start tiers with hash-keyed prior cache."""

    def __init__(
        self,
        rookie_min_sessions: int = 3,
        rookie_tenure_days: int = 14,
        ood_js_threshold: float = 0.22,
        ood_z_radius: float = 3.2,
    ) -> None:
        self.rookie_min_sessions = int(rookie_min_sessions)
        self.rookie_tenure_days = int(rookie_tenure_days)
        self.ood_js_threshold = float(ood_js_threshold)
        self.ood_z_radius = float(ood_z_radius)
        self._bound_hash: str | None = None
        self._generation: int = 0
        self._prior_cache: dict[tuple[str, str], list[float]] = {}

    @property
    def cache_generation(self) -> int:
        return self._generation

    def sync_view_hash(self, view_config_hash: str) -> bool:
        if self._bound_hash != view_config_hash:
            self._prior_cache.clear()
            self._bound_hash = view_config_hash
            self._generation += 1
            return True
        return False

    def _get_age_prior(self, age_bracket: str, profile: PulseViewProfile) -> list[float]:
        self.sync_view_hash(profile.view_config_hash)
        key = (profile.view_config_hash, age_bracket)
        cached = self._prior_cache.get(key)
        if cached is not None:
            return cached
        prior = build_age_prior_vector(age_bracket, profile)
        self._prior_cache[key] = prior
        return prior

    def evaluate_member(
        self,
        member_id: str,
        age_bracket: str,
        tenure_days: int,
        norm_bundle: CardioNormBundle,
        zone_distribution: dict[str, float],
        all_missing_guarded: bool,
        profile: PulseViewProfile,
    ) -> RookieFallbackDecision:
        prior = self._get_age_prior(age_bracket, profile)
        return decide_rookie_and_ood_fallback(
            member_id=member_id,
            age_bracket=age_bracket,
            tenure_days=tenure_days,
            norm_bundle=norm_bundle,
            zone_distribution=zone_distribution,
            all_missing_guarded=all_missing_guarded,
            profile=profile,
            age_prior_vec=prior,
            rookie_min_sessions=self.rookie_min_sessions,
            rookie_tenure_days=self.rookie_tenure_days,
            ood_js_threshold=self.ood_js_threshold,
            ood_z_radius=self.ood_z_radius,
            cache_generation=self._generation,
        )

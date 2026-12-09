from __future__ import annotations

from fitness_plan_feats.pulse_schema_vault.contracts import PulseViewProfile
from fitness_plan_feats.sensor_null_imputer.contracts import ImputationResult
from .contracts import CardioNormBundle
from .welford_scaler import normalize_cardio_stream


class CardioZscoreNormService:
    """Normalizes cardio signals and maintains a view_config_hash-bound cache."""

    def __init__(self, variance_floor: float = 1e-8) -> None:
        self.variance_floor = float(variance_floor)
        self._bound_hash: str | None = None
        self._generation: int = 0
        self._norm_cache: dict[tuple[str, str], CardioNormBundle] = {}

    @property
    def cache_generation(self) -> int:
        return self._generation

    def sync_view_hash(self, view_config_hash: str) -> bool:
        """Invalidate normalization cache whenever upstream view_config_hash changes."""
        if self._bound_hash != view_config_hash:
            self._norm_cache.clear()
            self._bound_hash = view_config_hash
            self._generation += 1
            return True
        return False

    def normalize(self, imputation: ImputationResult, profile: PulseViewProfile) -> CardioNormBundle:
        self.sync_view_hash(profile.view_config_hash)
        sig = "|".join(f"{p.workout_id}:{p.resting_hr_bpm}:{p.rmssd_ms}:{p.vo2_max_mlkg}" for p in imputation.points)
        key = (profile.view_config_hash, f"{imputation.member_id}:{sig}")
        hit = self._norm_cache.get(key)
        if hit is not None:
            return CardioNormBundle(
                member_id=hit.member_id,
                view_name=hit.view_name,
                view_config_hash=hit.view_config_hash,
                steps=hit.steps,
                member_profile_vec=hit.member_profile_vec,
                flatline_channels=hit.flatline_channels,
                cache_generation=self._generation,
                served_from_cache=True,
                channel_means=hit.channel_means,
            )

        bundle = normalize_cardio_stream(
            imputation=imputation,
            profile=profile,
            variance_floor=self.variance_floor,
            cache_generation=self._generation,
            served_from_cache=False,
        )
        self._norm_cache[key] = bundle
        return bundle

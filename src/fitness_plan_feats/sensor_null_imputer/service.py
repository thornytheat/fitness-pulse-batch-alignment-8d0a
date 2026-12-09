from __future__ import annotations

from typing import Any, Sequence

from fitness_plan_feats.pulse_schema_vault.contracts import PulseViewProfile
from fitness_plan_feats.workout_oof_guard.contracts import CleanWorkoutSample
from .contracts import ImputationResult
from .dropout_imputer import DEFAULT_AGE_RESTING_HR, impute_sensor_dropouts


class SensorNullImputerService:
    """Repairs wearable heart-rate dropouts and protects empty/all-null buckets."""

    def __init__(self, age_resting_priors: dict[str, float] | None = None) -> None:
        self.age_resting_priors = dict(age_resting_priors or DEFAULT_AGE_RESTING_HR)
        self._recent_repairs: list[ImputationResult] = []

    def repair_member_stream(
        self,
        member_id: str,
        age_bracket: str,
        samples: Sequence[CleanWorkoutSample],
        profile: PulseViewProfile,
    ) -> ImputationResult:
        result = impute_sensor_dropouts(
            member_id=member_id,
            age_bracket=age_bracket,
            samples=samples,
            profile=profile,
            age_resting_priors=self.age_resting_priors,
        )
        self._recent_repairs.append(result)
        if len(self._recent_repairs) > 64:
            self._recent_repairs = self._recent_repairs[-64:]
        return result

    def dropout_health_summary(self) -> dict[str, Any]:
        total_streams = len(self._recent_repairs)
        guarded = sum(1 for r in self._recent_repairs if r.all_missing_guarded)
        imputed_fields = sum(r.imputed_field_count for r in self._recent_repairs)
        return {
            "streams_repaired": total_streams,
            "all_missing_guarded_streams": guarded,
            "total_imputed_fields": imputed_fields,
        }

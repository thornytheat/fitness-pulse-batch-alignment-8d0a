from __future__ import annotations

from pathlib import Path
from typing import Any

from fitness_plan_feats.core import PulseSqliteVault, PulseVaultError
from .contracts import PulseViewProfile, ViewActivationOutcome
from .view_registry import commit_view_cas, decode_view_row, remap_wearable_record


BUILTIN_VIEWS: tuple[dict[str, Any], ...] = (
    {
        "view_name": "pulse_view_v1",
        "valid_from_ts": 1690000000,
        "valid_to_ts": 1725000000,
        "field_remaps": {"bpm_rest": "resting_hr_bpm", "hrv_ms": "rmssd_ms", "vo2": "vo2_max_mlkg"},
        "zone_priors": {"z1_recovery": 0.22, "z2_endurance": 0.36, "z3_tempo": 0.24, "z4_threshold": 0.13, "z5_peak": 0.05},
        "cardio_moments": {
            "resting_hr": {"mu": 67.5, "sigma": 9.2},
            "rmssd": {"mu": 44.0, "sigma": 15.0},
            "vo2": {"mu": 41.0, "sigma": 6.8},
        },
    },
    {
        "view_name": "pulse_view_v2",
        "valid_from_ts": 1725000000,
        "valid_to_ts": 1910000000,
        "field_remaps": {
            "bpm_rest": "resting_hr_bpm",
            "hrv_ms": "rmssd_ms",
            "vo2": "vo2_max_mlkg",
            "hr_avg": "session_hr_bpm",
        },
        "zone_priors": {"z1_recovery": 0.20, "z2_endurance": 0.38, "z3_tempo": 0.25, "z4_threshold": 0.12, "z5_peak": 0.05},
        "cardio_moments": {
            "resting_hr": {"mu": 66.0, "sigma": 8.8},
            "rmssd": {"mu": 46.5, "sigma": 14.2},
            "vo2": {"mu": 42.5, "sigma": 7.1},
        },
    },
)


class PulseSchemaVaultService:
    """Service managing versioned wearable heart-rate views and legacy metric remapping."""

    def __init__(self, db_path: str | Path) -> None:
        self.vault = PulseSqliteVault(db_path)

    def bootstrap_defaults(self, custom_views: list[dict[str, Any]] | None = None) -> PulseViewProfile:
        row = self.vault.fetch_one("SELECT COUNT(*) AS total FROM profile_view_versions")
        total = int(row["total"]) if row else 0
        if total == 0:
            items = custom_views if custom_views is not None else list(BUILTIN_VIEWS)
            for idx, item in enumerate(items):
                commit_view_cas(self.vault, item, expected_cas_token=0, activate=(idx == len(items) - 1))
        return self.active_profile()

    def register_or_upgrade(
        self,
        view_spec: dict[str, Any],
        expected_cas_token: int | None,
        activate: bool = True,
    ) -> ViewActivationOutcome:
        profile, prior_hash = commit_view_cas(
            self.vault,
            view_spec=view_spec,
            expected_cas_token=expected_cas_token,
            activate=activate,
        )
        return ViewActivationOutcome(
            profile=profile,
            prior_hash=prior_hash,
            hash_changed=(prior_hash != profile.view_config_hash),
            audit_tags=[f"view={profile.view_name}", f"cas={profile.cas_token}", f"active={profile.active_flag}"],
        )

    def active_profile(self) -> PulseViewProfile:
        row = self.vault.fetch_one("SELECT * FROM profile_view_versions WHERE active_flag = 1 LIMIT 1")
        if row is None:
            row = self.vault.fetch_one("SELECT * FROM profile_view_versions ORDER BY modified_ts DESC LIMIT 1")
        if row is None:
            raise PulseVaultError("No wearable profile view present in vault")
        return decode_view_row(row)

    def lookup_view(self, view_name: str) -> PulseViewProfile:
        row = self.vault.fetch_one("SELECT * FROM profile_view_versions WHERE view_name = ?", (view_name,))
        if row is None:
            raise PulseVaultError(f"Profile view not found: {view_name}")
        return decode_view_row(row)

    def all_views(self) -> list[PulseViewProfile]:
        rows = self.vault.fetch_all("SELECT * FROM profile_view_versions ORDER BY valid_from_ts ASC")
        return [decode_view_row(r) for r in rows]

    def migrate_workouts(
        self,
        raw_workouts: list[dict[str, Any]],
        profile: PulseViewProfile | None = None,
    ) -> tuple[list[dict[str, Any]], int]:
        active = profile or self.active_profile()
        out: list[dict[str, Any]] = []
        total_remaps = 0
        for row in raw_workouts:
            migrated, hits = remap_wearable_record(row, active.field_remaps)
            out.append(migrated)
            total_remaps += hits
        return out, total_remaps

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from fitness_plan_feats.core import OptimisticCasError, ViewIntervalOverlapError
from fitness_plan_feats.pulse_schema_vault import PulseSchemaVaultService


class TestPulseSchemaVault(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.vault_svc = PulseSchemaVaultService(Path(self._tmp.name) / "vault.db")
        self.vault_svc.bootstrap_defaults()

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def test_bootstrap_creates_v1_and_active_v2(self) -> None:
        views = self.vault_svc.all_views()
        self.assertEqual([v.view_name for v in views], ["pulse_view_v1", "pulse_view_v2"])
        active = self.vault_svc.active_profile()
        self.assertEqual(active.view_name, "pulse_view_v2")
        self.assertEqual(len(active.view_config_hash), 64)

    def test_interval_collision_raises_overlap_error(self) -> None:
        """overlapping [valid_from_ts, valid_to_ts) raises ViewIntervalOverlapError."""
        colliding = {
            "view_name": "pulse_view_bad",
            "valid_from_ts": 1900000000,
            "valid_to_ts": 2000000000,
            "field_remaps": {},
            "zone_priors": {"z2_endurance": 1.0},
            "cardio_moments": {"resting_hr": {"mu": 66.0, "sigma": 8.0}},
        }
        with self.assertRaises(ViewIntervalOverlapError):
            self.vault_svc.register_or_upgrade(colliding, expected_cas_token=0, activate=True)

    def test_adjacent_half_open_window_succeeds(self) -> None:
        """[1910000000, 2000000000) touches v2 valid_to_ts=1910000000 without overlap."""
        nxt = {
            "view_name": "pulse_view_v3",
            "valid_from_ts": 1910000000,
            "valid_to_ts": 2000000000,
            "field_remaps": {"bpm_rest": "resting_hr_bpm"},
            "zone_priors": {"z2_endurance": 0.4, "z3_tempo": 0.6},
            "cardio_moments": {"resting_hr": {"mu": 65.0, "sigma": 8.0}},
        }
        out = self.vault_svc.register_or_upgrade(nxt, expected_cas_token=0, activate=True)
        self.assertEqual(out.profile.view_name, "pulse_view_v3")
        self.assertEqual(out.profile.cas_token, 1)
        self.assertTrue(out.hash_changed)

    def test_stale_cas_token_rejected(self) -> None:
        """CAS mismatch raises OptimisticCasError and leaves stored hash intact."""
        v2 = self.vault_svc.lookup_view("pulse_view_v2")
        patch = {
            "view_name": "pulse_view_v2",
            "valid_from_ts": v2.valid_from_ts,
            "valid_to_ts": v2.valid_to_ts,
            "field_remaps": v2.field_remaps,
            "zone_priors": {"z2_endurance": 1.0},
            "cardio_moments": {"resting_hr": {"mu": 70.0, "sigma": 9.0}},
        }
        with self.assertRaises(OptimisticCasError):
            self.vault_svc.register_or_upgrade(patch, expected_cas_token=999, activate=True)
        after = self.vault_svc.lookup_view("pulse_view_v2")
        self.assertEqual(after.view_config_hash, v2.view_config_hash)

    def test_valid_cas_upgrade_increments_token(self) -> None:
        v2 = self.vault_svc.lookup_view("pulse_view_v2")
        patch = {
            "view_name": "pulse_view_v2",
            "valid_from_ts": v2.valid_from_ts,
            "valid_to_ts": v2.valid_to_ts,
            "field_remaps": v2.field_remaps,
            "zone_priors": {"z2_endurance": 0.5, "z3_tempo": 0.5},
            "cardio_moments": {"resting_hr": {"mu": 64.0, "sigma": 8.0}},
        }
        res = self.vault_svc.register_or_upgrade(patch, expected_cas_token=v2.cas_token, activate=True)
        self.assertEqual(res.profile.cas_token, v2.cas_token + 1)

    def test_migrate_legacy_wearable_fields(self) -> None:
        raw = [{"workout_id": "w1", "bpm_rest": 63.0, "hrv_ms": 50.0, "vo2": 44.0}]
        migrated, hits = self.vault_svc.migrate_workouts(raw)
        self.assertEqual(hits, 3)
        self.assertEqual(migrated[0]["resting_hr_bpm"], 63.0)
        self.assertEqual(migrated[0]["rmssd_ms"], 50.0)
        self.assertEqual(migrated[0]["vo2_max_mlkg"], 44.0)


if __name__ == "__main__":
    unittest.main()

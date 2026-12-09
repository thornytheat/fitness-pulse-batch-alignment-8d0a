from __future__ import annotations

import json
import subprocess
import sys
import tempfile
import threading
import unittest
import urllib.request
from pathlib import Path

from fitness_plan_feats import FitnessFeatureOrchestrator, read_sample_fixture
from fitness_plan_feats.server import start_pulse_server


class TestFitnessEndToEnd(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.db_path = Path(self._tmp.name) / "e2e_pulse.db"
        self.orch = FitnessFeatureOrchestrator(self.db_path)

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def test_full_pipeline_mature_and_legacy_rookie_members(self) -> None:
        members = read_sample_fixture("member_wearable_streams.json")
        res_mature = self.orch.compile_member_features(members[0], batch_width=4)
        res_rookie = self.orch.compile_member_features(members[1], batch_width=2)
        self.assertEqual(res_mature["compiled_packet"]["batch_width"], 4)
        self.assertEqual(res_mature["rookie_fallback"]["fallback_tier"], "TIER_0_MATURE_LIVE")
        self.assertGreater(res_rookie["remapped_fields"], 0)
        self.assertEqual(res_rookie["rookie_fallback"]["fallback_tier"], "TIER_1_ROOKIE_SPARSE_BLEND")

    def test_view_config_hash_propagates_across_three_modules(self) -> None:
        members = read_sample_fixture("member_wearable_streams.json")
        self.orch.compile_member_features(members[0])
        g_norm0 = self.orch.scaler.cache_generation
        g_rook0 = self.orch.rookie_router.cache_generation
        g_comp0 = self.orch.compiler.cache_generation

        act = self.orch.activate_profile_view(
            {
                "view_name": "pulse_view_v3",
                "valid_from_ts": 1910000000,
                "valid_to_ts": 2000000000,
                "field_remaps": {"bpm_rest": "resting_hr_bpm"},
                "zone_priors": {"z1_recovery": 0.2, "z2_endurance": 0.4, "z3_tempo": 0.2, "z4_threshold": 0.15, "z5_peak": 0.05},
                "cardio_moments": {
                    "resting_hr": {"mu": 64.0, "sigma": 8.0},
                    "rmssd": {"mu": 49.0, "sigma": 13.5},
                    "vo2": {"mu": 44.0, "sigma": 6.8},
                },
            },
            expected_cas_token=0,
            activate=True,
        )
        self.assertTrue(all(act["cache_invalidations"].values()))
        self.assertGreater(self.orch.scaler.cache_generation, g_norm0)
        self.assertGreater(self.orch.rookie_router.cache_generation, g_rook0)
        self.assertGreater(self.orch.compiler.cache_generation, g_comp0)

        after_res = self.orch.compile_member_features(members[0])
        self.assertEqual(after_res["view_config_hash"], act["profile"]["view_config_hash"])

    def test_corrupted_sensor_and_leakage_cases(self) -> None:
        corrupted = read_sample_fixture("corrupted_sensor_cases.json")
        oof_res = self.orch.compile_member_features(corrupted["oof_and_future_leakage"])
        self.assertEqual(oof_res["oof_guard"]["total_blocked"], 2)

        drop_res = self.orch.compile_member_features(corrupted["sensor_dropout_all_missing"])
        self.assertTrue(drop_res["imputation"]["all_missing_guarded"])
        self.assertEqual(drop_res["rookie_fallback"]["fallback_tier"], "TIER_2_AGE_BRACKET_PRIOR")

        flat_res = self.orch.compile_member_features(corrupted["offset_flatline_hr_ood"])
        self.assertTrue(flat_res["rookie_fallback"]["ood_flagged"])
        self.assertEqual(flat_res["rookie_fallback"]["fallback_tier"], "TIER_3_OOD_SAFE_FALLBACK")

    def test_cli_demo_and_degraded_run_cleanly(self) -> None:
        proj_root = Path(__file__).resolve().parents[1]
        for subcmd in ("demo", "degraded"):
            proc = subprocess.run(
                [sys.executable, "-m", "fitness_plan_feats.cli", subcmd],
                cwd=str(proj_root),
                env={"PYTHONPATH": str(proj_root / "src"), "PATH": "/usr/bin:/bin:/usr/local/bin"},
                capture_output=True,
                text=True,
                check=True,
            )
            parsed = json.loads(proc.stdout)
            self.assertEqual(parsed["mode"], subcmd)

    def test_http_server_health_routes_and_batch_check(self) -> None:
        httpd, _ = start_pulse_server(host="127.0.0.1", port=0, vault_db=str(self.db_path))
        port = httpd.server_address[1]
        t = threading.Thread(target=httpd.serve_forever, daemon=True)
        t.start()
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/healthz", timeout=3) as resp:
                h = json.loads(resp.read().decode("utf-8"))
                self.assertTrue(h["healthy"])

            with urllib.request.urlopen(f"http://127.0.0.1:{port}/routes", timeout=3) as resp:
                routes = json.loads(resp.read().decode("utf-8"))
                self.assertGreaterEqual(len(routes["routes"]), 8)

            member = read_sample_fixture("member_wearable_streams.json")[0]
            req = urllib.request.Request(
                f"http://127.0.0.1:{port}/api/pulse/features/batch-check",
                data=json.dumps(member).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urllib.request.urlopen(req, timeout=3) as resp:
                parity = json.loads(resp.read().decode("utf-8"))
                self.assertTrue(parity["passed"])
        finally:
            httpd.shutdown()
            httpd.server_close()
            t.join(timeout=2)

    def test_http_server_compile_and_audits(self) -> None:
        httpd, _ = start_pulse_server(host="127.0.0.1", port=0, vault_db=str(self.db_path))
        port = httpd.server_address[1]
        t = threading.Thread(target=httpd.serve_forever, daemon=True)
        t.start()
        try:
            member = read_sample_fixture("member_wearable_streams.json")[0]
            req = urllib.request.Request(
                f"http://127.0.0.1:{port}/api/pulse/features/compile",
                data=json.dumps(member).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urllib.request.urlopen(req, timeout=3) as resp:
                res = json.loads(resp.read().decode("utf-8"))
                self.assertEqual(res["member_id"], "mem_8801")

            with urllib.request.urlopen(f"http://127.0.0.1:{port}/api/pulse/audits", timeout=3) as resp:
                audits = json.loads(resp.read().decode("utf-8"))
                self.assertEqual(audits["stats"]["total_audits"], 1)
        finally:
            httpd.shutdown()
            httpd.server_close()
            t.join(timeout=2)


if __name__ == "__main__":
    unittest.main()

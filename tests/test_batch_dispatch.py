from __future__ import annotations

import json
import tempfile
import threading
import unittest
import urllib.error
import urllib.request
from pathlib import Path

from fitness_plan_feats import FitnessFeatureOrchestrator
from fitness_plan_feats.core import StaleViewVersionError
from fitness_plan_feats.pending_packet_gateway import (
    STATUS_DELIVERED,
    STATUS_QUEUED,
    STATUS_SUPERSEDED,
    normalize_batch_slots,
)
from fitness_plan_feats.server import start_pulse_server


V3_SPEC = {
    "view_name": "pulse_view_v3",
    "valid_from_ts": 1910000000,
    "valid_to_ts": 2000000000,
    "field_remaps": {"bpm_rest": "resting_hr_bpm", "hrv_ms": "rmssd_ms", "vo2": "vo2_max_mlkg"},
    "zone_priors": {"z1_recovery": 0.18, "z2_endurance": 0.40, "z3_tempo": 0.25, "z4_threshold": 0.12, "z5_peak": 0.05},
    "cardio_moments": {
        "resting_hr": {"mu": 65.0, "sigma": 8.5},
        "rmssd": {"mu": 48.0, "sigma": 14.0},
        "vo2": {"mu": 43.2, "sigma": 7.0},
    },
}


def _member(member_id: str, *, tenure_days: int = 120, workouts: int = 3, base_hr: float = 60.0) -> dict:
    rows = []
    for i in range(workouts):
        rows.append(
            {
                "workout_id": f"{member_id}_w{i}",
                "recorded_ts": 1733100000 + i * 80000,
                "fold_id": i % 4,
                "resting_hr_bpm": base_hr + i,
                "rmssd_ms": 50.0 + i,
                "vo2_max_mlkg": 45.0 + i * 0.3,
                "session_hr_bpm": 138.0 + i * 4,
                "zone": "z2_endurance",
            }
        )
    return {
        "member_id": member_id,
        "age_bracket": "30-44",
        "tenure_days": tenure_days,
        "session_anchor_ts": 1733371200,
        "target_fold": 2,
        "workouts": rows,
    }


class TestBatchSlotNormalization(unittest.TestCase):
    def test_out_of_order_explicit_slot_index_preserved(self) -> None:
        raw = [
            {"member": _member("a"), "slot_index": 2},
            {"member": _member("b"), "slot_index": 0},
            {"member": _member("c"), "slot_index": 1},
        ]
        slots, width = normalize_batch_slots(raw, batch_width=3)
        self.assertEqual(width, 3)
        self.assertEqual([s.slot_index for s in slots], [2, 0, 1])
        ordered = sorted(slots, key=lambda s: s.slot_index)
        self.assertEqual([s.member_id for s in ordered], ["b", "c", "a"])

    def test_empty_and_null_slots_detected(self) -> None:
        raw = [_member("a"), None, {"is_empty": True}, {"member_id": ""}, "padding"]
        slots, width = normalize_batch_slots(raw)
        self.assertEqual(width, 5)
        self.assertFalse(slots[0].is_empty)
        self.assertTrue(all(s.is_empty for s in slots[1:]))

    def test_duplicate_slot_index_rejected(self) -> None:
        raw = [
            {"member": _member("a"), "slot_index": 1},
            {"member": _member("b"), "slot_index": 1},
        ]
        with self.assertRaises(ValueError):
            normalize_batch_slots(raw)

    def test_duplicate_member_id_rejected(self) -> None:
        with self.assertRaises(ValueError):
            normalize_batch_slots([_member("dup"), _member("dup")])


class TestBatchDispatch(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.db_path = Path(self._tmp.name) / "batch.db"
        self.orch = FitnessFeatureOrchestrator(self.db_path)
        self.active = self.orch.vault_svc.active_profile()

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def test_multi_member_batch_every_member_gets_own_profile(self) -> None:
        members = [
            _member("m1", base_hr=58.0),
            _member("m2", base_hr=68.0),
            _member("m3", base_hr=78.0),
        ]
        report = self.orch.compile_member_batch(members, request_id="req_abc", batch_width=4)
        self.assertEqual(report.batch_width, 4)
        self.assertEqual(report.active_members, 3)
        self.assertEqual(report.empty_slots, 1)
        ids = [r.member_id for r in report.rows if not r.is_empty]
        self.assertEqual(ids, ["m1", "m2", "m3"])
        # The trailing padding slot is masked and carries no profile.
        pad = report.rows[-1]
        self.assertTrue(pad.is_empty)
        self.assertIsNone(pad.packet)
        # Each packet is bound to its own member id and a distinct vector.
        active_rows = [r for r in report.rows if not r.is_empty]
        for r, member in zip(active_rows, members):
            self.assertEqual(r.packet["rows"][0]["member_id"], member["member_id"])
            self.assertEqual(r.packet_id, f"pkt_req_abc_{member['member_id']}_{self.active.cas_token}")
        vecs = {r.member_id: tuple(r.packet["rows"][0]["plan_input_vector"]) for r in active_rows}
        self.assertEqual(len(set(vecs.values())), 3)
        for r in active_rows:
            self.assertEqual(r.status, STATUS_QUEUED)
            self.assertEqual(r.view_config_hash, self.active.view_config_hash)

    def test_batch_matches_single_member_pipeline_exactly(self) -> None:
        member = _member("m_parity", tenure_days=4, workouts=1)
        single = self.orch.compile_member_features(member, batch_width=1)
        report = self.orch.compile_member_batch([member], request_id="req_parity")
        batch_vec = report.rows[0].packet["rows"][0]["plan_input_vector"]
        single_vec = single["compiled_packet"]["rows"][0]["plan_input_vector"]
        self.assertEqual(batch_vec, single_vec)
        # Rookie fallback tier must be identical between batch and single paths.
        self.assertEqual(
            report.rows[0].packet["rows"][0]["fallback_tier"],
            single["rookie_fallback"]["fallback_tier"],
        )

    def test_padded_batch8_members_equal_batch1_vectors(self) -> None:
        member = _member("m_pad")
        report = self.orch.compile_member_batch([member], request_id="req_p8", batch_width=8)
        self.assertEqual(report.batch_width, 8)
        self.assertEqual(report.active_members, 1)
        self.assertTrue(all(r.is_empty for r in report.rows[1:]))
        parity = self.orch.check_batch_parity(member)
        self.assertTrue(parity["passed"])
        self.assertLessEqual(parity["max_delta"], 1e-9)

    def test_retry_same_request_replays_audit_without_duplicate(self) -> None:
        members = [_member("m1"), _member("m2")]
        first = self.orch.compile_member_batch(members, request_id="req_idem")
        first_audit_ids = sorted(r.audit_id for r in first.rows if not r.is_empty)
        self.assertEqual(len(first_audit_ids), 2)

        # Simulate a lost receipt: the whole batch is retried with the same request id.
        second = self.orch.compile_member_batch(members, request_id="req_idem")
        second_audit_ids = sorted(r.audit_id for r in second.rows if not r.is_empty)
        self.assertEqual(first_audit_ids, second_audit_ids)
        self.assertEqual(second.replayed_members, 2)
        self.assertTrue(all(r.replayed for r in second.rows if not r.is_empty))

        stats = self.orch.audits.compute_stats(limit=100)
        self.assertEqual(stats.total_audits, 2)

    def test_partial_retry_only_missing_member_recomputes(self) -> None:
        first = self.orch.compile_member_batch([_member("m1"), _member("m2")], request_id="req_part")
        id_m1 = first.rows[0].audit_id
        # A second request with the same id adds a brand-new member alongside an old one.
        second = self.orch.compile_member_batch(
            [_member("m1"), _member("m3")], request_id="req_part", batch_width=2
        )
        by_member = {r.member_id: r for r in second.rows}
        self.assertTrue(by_member["m1"].replayed)
        self.assertEqual(by_member["m1"].audit_id, id_m1)
        self.assertFalse(by_member["m3"].replayed)
        self.assertEqual(self.orch.audits.compute_stats(limit=100).total_audits, 3)

    def test_single_compile_idempotency_key_dedupes(self) -> None:
        member = _member("m_single")
        a = self.orch.compile_member_features(member, idempotency_key="key-1")
        b = self.orch.compile_member_features(member, idempotency_key="key-1")
        self.assertEqual(a["audit_entry"]["audit_id"], b["audit_entry"]["audit_id"])
        self.assertTrue(b["audit_entry"]["replayed"])
        self.assertEqual(self.orch.audits.compute_stats(limit=100).total_audits, 1)

    def test_zero_workout_new_customer_is_not_empty_slot(self) -> None:
        # A legitimate rookie with zero workouts must still receive a TIER_2 profile.
        rookie = _member("rookie", tenure_days=2, workouts=0)
        slots, _ = normalize_batch_slots([rookie])
        self.assertEqual(len(slots), 1)
        self.assertFalse(slots[0].is_empty)
        report = self.orch.compile_member_batch([rookie], request_id="req_rookie")
        row = report.rows[0]
        self.assertFalse(row.is_empty)
        self.assertEqual(row.packet["rows"][0]["fallback_tier"], "TIER_2_AGE_BRACKET_PRIOR")

    def test_duplicate_slot_and_member_rejected_at_dispatch(self) -> None:
        with self.assertRaises(ValueError):
            self.orch.compile_member_batch([_member("dup"), _member("dup")], request_id="req_dup")


class TestVersionGateAndRollback(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.db_path = Path(self._tmp.name) / "rollback.db"
        self.orch = FitnessFeatureOrchestrator(self.db_path)
        self.v2 = self.orch.vault_svc.active_profile()

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def _activate_v3(self) -> dict:
        return self.orch.activate_profile_view(V3_SPEC, expected_cas_token=0, activate=True)

    def _rollback_to_v2(self) -> str:
        v2_row = self.orch.vault_svc.lookup_view("pulse_view_v2")
        # Re-registering the same view spec with its current CAS bumps the token and
        # flips active_flag back on, withdrawing v3 inside one WAL transaction.
        spec = {
            "view_name": "pulse_view_v2",
            "valid_from_ts": v2_row.valid_from_ts,
            "valid_to_ts": v2_row.valid_to_ts,
            "field_remaps": dict(v2_row.field_remaps),
            "zone_priors": dict(v2_row.zone_priors),
            "cardio_moments": {k: v.serialize() for k, v in v2_row.cardio_moments.items()},
        }
        outcome = self.orch.activate_profile_view(spec, expected_cas_token=v2_row.cas_token, activate=True)
        return outcome["profile"]["view_config_hash"]

    def test_pinned_stale_hash_rejected_after_rollback(self) -> None:
        v3 = self._activate_v3()
        v3_hash = v3["profile"]["view_config_hash"]
        # A batch pins its whole dispatch to the v3 hash.
        report = self.orch.compile_member_batch(
            [_member("m1")], request_id="req_pin", view_config_hash=v3_hash
        )
        self.assertEqual(report.view_config_hash, v3_hash)

        active_hash = self._rollback_to_v2()
        with self.assertRaises(StaleViewVersionError):
            self.orch.compile_member_batch(
                [_member("m1")], request_id="req_pin_retry", view_config_hash=v3_hash
            )

    def test_pending_packets_superseded_and_audit_keeps_only_valid_version(self) -> None:
        v3 = self._activate_v3()
        v3_hash = v3["profile"]["view_config_hash"]
        self.orch.compile_member_batch(
            [_member("m1"), _member("m2")], request_id="req_rb", view_config_hash=v3_hash
        )
        # Before rollback, packets are QUEUED and stamped with v3.
        pending = self.orch.gateway.get_request_packets("req_rb")
        self.assertTrue(all(p.status == STATUS_QUEUED for p in pending))

        active_hash = self._rollback_to_v2()
        recheck = self.orch.recheck_batch("req_rb")
        self.assertEqual(recheck["status_counts"][STATUS_SUPERSEDED], 2)
        self.assertEqual(recheck["active_view_config_hash"], active_hash)

        # Confirming delivery must not resurrect withdrawn-version packets.
        delivery = self.orch.confirm_batch_delivery("req_rb")
        self.assertTrue(all(p["status"] == STATUS_SUPERSEDED for p in delivery["packets"]))

        # Audit rows recorded under v3 remain, but nothing new is stamped with v3.
        audits = self.orch.audits.recent_audits(limit=100)
        self.assertTrue(all(a.view_config_hash == v3_hash for a in audits))

    def test_member_still_served_on_time_using_active_version_after_rollback(self) -> None:
        self._activate_v3()
        active_hash = self._rollback_to_v2()
        # No stale pin -> the member still gets a result immediately, on the valid version.
        report = self.orch.compile_member_batch([_member("m1")], request_id="req_live")
        self.assertEqual(report.view_config_hash, active_hash)
        self.assertEqual(report.rows[0].status, STATUS_QUEUED)
        delivery = self.orch.confirm_batch_delivery("req_live")
        self.assertEqual(delivery["packets"][0]["status"], STATUS_DELIVERED)

    def test_deliver_only_marks_packets_on_active_hash(self) -> None:
        v3 = self._activate_v3()
        v3_hash = v3["profile"]["view_config_hash"]
        self.orch.compile_member_batch([_member("m1")], request_id="req_d", view_config_hash=v3_hash)
        active_hash = self._rollback_to_v2()
        # A fresh batch on the valid version coexists with the stale one.
        self.orch.compile_member_batch([_member("m2")], request_id="req_d2")
        delivery = self.orch.confirm_batch_delivery("req_d2")
        self.assertEqual(delivery["packets"][0]["status"], STATUS_DELIVERED)
        self.assertEqual(delivery["packets"][0]["view_config_hash"], active_hash)

    def test_concurrent_rollback_and_batch_never_emits_withdrawn_packet(self) -> None:
        v3 = self._activate_v3()
        v3_hash = v3["profile"]["view_config_hash"]
        errors: list[Exception] = []
        results: list = []

        def worker(worker_id: int) -> None:
            for i in range(8):
                try:
                    rep = self.orch.compile_member_batch(
                        [_member(f"w{worker_id}_{i}")],
                        request_id=f"req_c_{worker_id}_{i}",
                        view_config_hash=v3_hash,
                    )
                    results.append(rep.view_config_hash)
                except StaleViewVersionError as exc:
                    errors.append(exc)

        threads = [threading.Thread(target=worker, args=(wid,)) for wid in range(6)]
        rollback = threading.Thread(target=self._rollback_to_v2)
        for t in threads:
            t.start()
        rollback.start()
        for t in threads:
            t.join()
        rollback.join()

        active_after = self.orch.vault_svc.active_profile().view_config_hash
        valid_hashes = {v3_hash, active_after}
        # Every emitted hash was valid at emit time; no packet carries a withdrawn label.
        self.assertTrue(all(h in valid_hashes for h in results))
        request_ids = {f"req_c_{w}_{i}" for w in range(6) for i in range(8)}
        persisted = 0
        for request_id in request_ids:
            for rec in self.orch.gateway.get_request_packets(request_id):
                self.assertIn(rec.view_config_hash, valid_hashes)
                persisted += 1
        # Every attempt either succeeded (persisted packet) or was rejected (stale pin).
        self.assertEqual(persisted + len(errors), 48)


class TestBatchHttpApi(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.db_path = Path(self._tmp.name) / "http_batch.db"
        httpd, self.orch = start_pulse_server(host="127.0.0.1", port=0, vault_db=str(self.db_path))
        self.httpd = httpd
        self.port = httpd.server_address[1]
        self.thread = threading.Thread(target=httpd.serve_forever, daemon=True)
        self.thread.start()

    def tearDown(self) -> None:
        self.httpd.shutdown()
        self.httpd.server_close()
        self.thread.join(timeout=2)
        self._tmp.cleanup()

    def _post(self, path: str, body: dict) -> tuple[int, dict]:
        req = urllib.request.Request(
            f"http://127.0.0.1:{self.port}{path}",
            data=json.dumps(body).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=5) as resp:
                return resp.status, json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as err:
            return err.code, json.loads(err.read().decode("utf-8"))

    def test_batch_endpoint_idempotent_retry_and_delivery(self) -> None:
        body = {"request_id": "req_http", "batch_width": 3, "members": [_member("a"), None, _member("b")]}
        code, rep = self._post("/api/pulse/features/batch", body)
        self.assertEqual(code, 200)
        self.assertEqual(rep["active_members"], 2)
        self.assertEqual(rep["empty_slots"], 1)

        code, replay = self._post("/api/pulse/features/batch", body)
        self.assertEqual(code, 200)
        self.assertEqual(replay["replayed_members"], 2)

        code, delivery = self._post("/api/pulse/batch/deliver", {"request_id": "req_http"})
        self.assertEqual(code, 200)
        self.assertTrue(all(p["status"] == STATUS_DELIVERED for p in delivery["packets"]))

    def test_stale_hash_returns_conflict(self) -> None:
        v3 = self.orch.activate_profile_view(V3_SPEC, expected_cas_token=0, activate=True)
        v3_hash = v3["profile"]["view_config_hash"]
        v2_row = self.orch.vault_svc.lookup_view("pulse_view_v2")
        spec = {
            "view_name": "pulse_view_v2",
            "valid_from_ts": v2_row.valid_from_ts,
            "valid_to_ts": v2_row.valid_to_ts,
            "field_remaps": dict(v2_row.field_remaps),
            "zone_priors": dict(v2_row.zone_priors),
            "cardio_moments": {k: v.serialize() for k, v in v2_row.cardio_moments.items()},
        }
        self.orch.activate_profile_view(spec, expected_cas_token=v2_row.cas_token, activate=True)
        code, err = self._post(
            "/api/pulse/features/batch",
            {"request_id": "req_stale", "members": [_member("a")], "view_config_hash": v3_hash},
        )
        self.assertEqual(code, 409)
        self.assertEqual(err["error"], "StaleViewVersionError")


if __name__ == "__main__":
    unittest.main()

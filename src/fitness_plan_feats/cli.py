from __future__ import annotations

import argparse
import json
import tempfile
from pathlib import Path
from typing import Any, Callable

from fitness_plan_feats import FitnessFeatureOrchestrator, read_sample_fixture


def handle_demo(args: argparse.Namespace) -> dict[str, Any]:
    with tempfile.TemporaryDirectory() as tmp:
        db_file = Path(args.vault_db) if args.vault_db else Path(tmp) / "pulse_demo.db"
        orch = FitnessFeatureOrchestrator(db_file)
        members = read_sample_fixture("member_wearable_streams.json")
        compiled = [orch.compile_member_features(m, batch_width=4) for m in members]
        parity = orch.check_batch_parity(members[0])

        upgraded_spec = {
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
        activation = orch.activate_profile_view(upgraded_spec, expected_cas_token=0, activate=True)
        post_upgrade_member = dict(members[0])
        post_upgrade_member.pop("view_name", None)
        post_compile = orch.compile_member_features(post_upgrade_member, batch_width=1)

        return {
            "mode": "demo",
            "compiled_members": compiled,
            "batch1_vs_batch8_parity": parity,
            "view_upgrade": activation,
            "post_upgrade_packet": post_compile,
            "audit_stats": orch.audits.compute_stats().as_dict(),
        }


def handle_degraded(args: argparse.Namespace) -> dict[str, Any]:
    with tempfile.TemporaryDirectory() as tmp:
        db_file = Path(args.vault_db) if args.vault_db else Path(tmp) / "pulse_degraded.db"
        orch = FitnessFeatureOrchestrator(db_file)
        corrupted = read_sample_fixture("corrupted_sensor_cases.json")
        oof_res = orch.compile_member_features(corrupted["oof_and_future_leakage"])
        dropout_res = orch.compile_member_features(corrupted["sensor_dropout_all_missing"])
        flatline_res = orch.compile_member_features(corrupted["offset_flatline_hr_ood"])
        return {
            "mode": "degraded",
            "oof_and_future_leakage": oof_res,
            "sensor_dropout_all_missing": dropout_res,
            "offset_flatline_hr_ood": flatline_res,
            "audit_stats": orch.audits.compute_stats().as_dict(),
        }


def handle_migrate_view(args: argparse.Namespace) -> dict[str, Any]:
    spec = json.loads(Path(args.spec_file).read_text(encoding="utf-8"))
    orch = FitnessFeatureOrchestrator(args.vault_db)
    return orch.activate_profile_view(spec, expected_cas_token=args.expected_cas, activate=not args.standby)


def handle_compile_pack(args: argparse.Namespace) -> dict[str, Any]:
    member = json.loads(Path(args.member_file).read_text(encoding="utf-8"))
    orch = FitnessFeatureOrchestrator(args.vault_db)
    return orch.compile_member_features(
        member,
        batch_width=args.batch_width,
        idempotency_key=args.idempotency_key,
    )


def handle_compile_batch(args: argparse.Namespace) -> dict[str, Any]:
    payload = json.loads(Path(args.batch_file).read_text(encoding="utf-8"))
    if isinstance(payload, dict):
        members = list(payload.get("members") or [])
        request_id = payload.get("request_id") or args.request_id
        batch_width = payload.get("batch_width") or args.batch_width
        view_name = payload.get("view_name")
        view_config_hash = payload.get("view_config_hash")
    else:
        members = list(payload)
        request_id = args.request_id
        batch_width = args.batch_width
        view_name = None
        view_config_hash = None
    orch = FitnessFeatureOrchestrator(args.vault_db)
    report = orch.compile_member_batch(
        members,
        request_id=request_id,
        batch_width=batch_width,
        view_name=view_name,
        view_config_hash=view_config_hash,
    )
    return report.as_dict()


def handle_recheck_batch(args: argparse.Namespace) -> dict[str, Any]:
    orch = FitnessFeatureOrchestrator(args.vault_db)
    return orch.recheck_batch(args.request_id)


def handle_verify_oof(args: argparse.Namespace) -> dict[str, Any]:
    member = json.loads(Path(args.member_file).read_text(encoding="utf-8"))
    orch = FitnessFeatureOrchestrator(args.vault_db)
    rep = orch.oof_guard.filter_member_workouts(
        member_id=str(member.get("member_id", "mem")),
        workouts=list(member.get("workouts") or []),
        session_anchor_ts=int(member["session_anchor_ts"]),
        target_fold=member.get("target_fold"),
    )
    return {
        "oof_report": rep.as_dict(),
        "verification": orch.oof_guard.validate_zero_leakage(rep),
    }


COMMAND_HANDLERS: dict[str, Callable[[argparse.Namespace], dict[str, Any]]] = {
    "demo": handle_demo,
    "degraded": handle_degraded,
    "migrate-view": handle_migrate_view,
    "compile-pack": handle_compile_pack,
    "compile-batch": handle_compile_batch,
    "recheck-batch": handle_recheck_batch,
    "verify-oof": handle_verify_oof,
}


def build_cli_parser() -> argparse.ArgumentParser:
    root = argparse.ArgumentParser(prog="fitness-plan-feats", description="Wearable cardio feature migration CLI")
    root.add_argument("--vault-db", default=None, help="SQLite WAL vault file")
    root.add_argument("--compact", action="store_true", help="Emit single-line JSON")
    sub = root.add_subparsers(dest="subcmd", required=True)

    sub.add_parser("demo", help="Run normal cardio view migration & batch parity demo")
    sub.add_parser("degraded", help="Run OOF leakage, sensor dropout, and flatline OOD degraded demo")

    mig = sub.add_parser("migrate-view", help="Activate a wearable profile view via CAS optimistic lock")
    mig.add_argument("--spec-file", required=True)
    mig.add_argument("--expected-cas", type=int, default=None)
    mig.add_argument("--standby", action="store_true")
    mig.add_argument("--vault-db", default="./pulse_vault.db")

    comp = sub.add_parser("compile-pack", help="Compile feature packet for a member JSON")
    comp.add_argument("--member-file", required=True)
    comp.add_argument("--batch-width", type=int, default=1)
    comp.add_argument("--idempotency-key", default=None)
    comp.add_argument("--vault-db", default="./pulse_vault.db")

    batch = sub.add_parser("compile-batch", help="Compile a pinned, idempotent multi-member batch")
    batch.add_argument("--batch-file", required=True)
    batch.add_argument("--request-id", default=None)
    batch.add_argument("--batch-width", type=int, default=None)
    batch.add_argument("--vault-db", default="./pulse_vault.db")

    recheck = sub.add_parser("recheck-batch", help="Re-evaluate a batch request after view rollback")
    recheck.add_argument("--request-id", required=True)
    recheck.add_argument("--vault-db", default="./pulse_vault.db")

    oof = sub.add_parser("verify-oof", help="Run OOF & PIT leakage verification on member workouts")
    oof.add_argument("--member-file", required=True)
    oof.add_argument("--vault-db", default="./pulse_vault.db")
    return root


def entrypoint(argv: list[str] | None = None) -> int:
    parser = build_cli_parser()
    args = parser.parse_args(argv)
    fn = COMMAND_HANDLERS[args.subcmd]
    payload = fn(args)
    if args.compact:
        print(json.dumps(payload, ensure_ascii=False))
    else:
        print(json.dumps(payload, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(entrypoint())

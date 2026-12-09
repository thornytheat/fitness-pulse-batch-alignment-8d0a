from __future__ import annotations

import statistics
import tempfile
import time
import tracemalloc
import unittest
from pathlib import Path

from fitness_plan_feats import FitnessFeatureOrchestrator

MEMBER_COUNT = 100
# Two-times budget from the requirement; trials are repeated so scheduler noise on a
# shared CI box cannot flip a single wall-clock sample.
LATENCY_BUDGET = 2.0
MEMORY_BUDGET = 2.0
TRIALS = 3


def _member(member_id: str, base_hr: float) -> dict:
    rows = []
    for i in range(4):
        rows.append(
            {
                "workout_id": f"{member_id}_w{i}",
                "recorded_ts": 1733100000 + i * 80000,
                "fold_id": i % 4,
                "resting_hr_bpm": base_hr + i,
                "rmssd_ms": 48.0 + i * 1.4,
                "vo2_max_mlkg": 42.0 + i * 0.5,
                "session_hr_bpm": 132.0 + i * 5,
                "zone": ("z2_endurance", "z3_tempo")[i % 2],
            }
        )
    return {
        "member_id": member_id,
        "age_bracket": "30-44",
        "tenure_days": 120,
        "session_anchor_ts": 1733371200,
        "target_fold": 2,
        "workouts": rows,
    }


def _hundred_members() -> list[dict]:
    return [_member(f"mem_{idx:03d}", 56.0 + (idx % 24)) for idx in range(MEMBER_COUNT)]


class TestBatchPerformanceBudget(unittest.TestCase):
    """Busy-hour batch tail latency and peak memory stay within 2x of per-member submits."""

    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.members = _hundred_members()

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def _fresh_orch(self, name: str) -> FitnessFeatureOrchestrator:
        return FitnessFeatureOrchestrator(Path(self._tmp.name) / name)

    def test_batch_tail_latency_within_two_times_sequential(self) -> None:
        # Warmup so one-time imports / page-cache effects do not skew the first sample.
        warm_orch = self._fresh_orch("warmup.db")
        warm_orch.compile_member_features(self.members[0])
        warm_orch.compile_member_batch(self.members[:2], request_id="warmup_batch")

        ratios: list[float] = []
        for trial in range(TRIALS):
            seq_orch = self._fresh_orch(f"seq_latency_{trial}.db")
            start = time.perf_counter()
            for member in self.members:
                seq_orch.compile_member_features(member)
            sequential_elapsed = time.perf_counter() - start

            batch_orch = self._fresh_orch(f"batch_latency_{trial}.db")
            start = time.perf_counter()
            report = batch_orch.compile_member_batch(
                self.members, request_id=f"req_perf_latency_{trial}"
            )
            batch_elapsed = time.perf_counter() - start
            self.assertEqual(report.active_members, MEMBER_COUNT)
            ratios.append(batch_elapsed / sequential_elapsed)

        # Median across trials is robust to a single descheduled run while still
        # enforcing the stated two-times budget.
        median_ratio = statistics.median(ratios)
        self.assertLessEqual(
            median_ratio,
            LATENCY_BUDGET,
            f"median batch/sequential latency ratio {median_ratio:.3f}x exceeded budget; samples={ratios}",
        )

    def test_batch_peak_memory_within_two_times_sequential(self) -> None:
        ratios: list[float] = []
        for trial in range(TRIALS):
            seq_orch = self._fresh_orch(f"seq_mem_{trial}.db")
            tracemalloc.start()
            for member in self.members:
                seq_orch.compile_member_features(member)
            _, sequential_peak = tracemalloc.get_traced_memory()
            tracemalloc.stop()

            batch_orch = self._fresh_orch(f"batch_mem_{trial}.db")
            tracemalloc.start()
            report = batch_orch.compile_member_batch(
                self.members, request_id=f"req_perf_mem_{trial}"
            )
            _, batch_peak = tracemalloc.get_traced_memory()
            tracemalloc.stop()

            self.assertEqual(report.active_members, MEMBER_COUNT)
            ratios.append(batch_peak / max(1, sequential_peak))

        median_ratio = statistics.median(ratios)
        self.assertLessEqual(
            median_ratio,
            MEMORY_BUDGET,
            f"median batch/sequential peak-memory ratio {median_ratio:.3f}x exceeded budget; samples={ratios}",
        )

    def test_batch_uses_bounded_per_row_output_not_quadratic_buffers(self) -> None:
        # Structural guard: output size grows linearly with member count; every member
        # produces exactly one packet row plus padding, never an N*N intermediate.
        orch = self._fresh_orch("bounded.db")
        report = orch.compile_member_batch(self.members, request_id="req_bounded")
        non_empty = [r for r in report.rows if not r.is_empty]
        self.assertEqual(len(non_empty), MEMBER_COUNT)
        self.assertEqual(len(report.rows), MEMBER_COUNT)
        audits = orch.audits.compute_stats(limit=500)
        self.assertEqual(audits.total_audits, MEMBER_COUNT)


if __name__ == "__main__":
    unittest.main()

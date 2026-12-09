from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from fitness_plan_feats.cardio_zscore_norm.contracts import CardioNormBundle, NormalizedWorkoutStep
from fitness_plan_feats.plan_vector_compiler import PlanVectorCompilerService
from fitness_plan_feats.pulse_schema_vault import PulseSchemaVaultService
from fitness_plan_feats.rookie_tier_fallback.contracts import RookieFallbackDecision


class TestPlanVectorCompiler(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.vault = PulseSchemaVaultService(Path(self._tmp.name) / "cmp.db")
        self.profile = self.vault.bootstrap_defaults()
        self.compiler = PlanVectorCompilerService(max_steps=8)
        self.bundle = CardioNormBundle(
            member_id="mem_1",
            view_name=self.profile.view_name,
            view_config_hash=self.profile.view_config_hash,
            steps=[
                NormalizedWorkoutStep("w1", -0.3, 0.4, 0.2, -0.5, 0.55),
                NormalizedWorkoutStep("w2", 0.2, -0.1, 0.3, 0.5, 0.62),
            ],
            member_profile_vec=[-0.05, 0.15, 0.25, 0.0, 0.585],
            flatline_channels=[],
            cache_generation=1,
            served_from_cache=False,
        )
        self.decision = RookieFallbackDecision(
            member_id="mem_1",
            view_config_hash=self.profile.view_config_hash,
            fallback_tier="TIER_0_MATURE_LIVE",
            is_rookie=False,
            ood_flagged=False,
            js_drift_score=0.02,
            z_radius=0.3,
            degraded_flag=False,
            blended_profile_vec=[-0.05, 0.15, 0.25, 0.0, 0.585],
            cache_generation=1,
        )

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def test_batch1_vs_padded_batch8_parity(self) -> None:
        """single-member packet matches padded batch=8 row-0 within 1e-9."""
        parity = self.compiler.verify_parity(self.profile, self.bundle, self.decision)
        self.assertTrue(parity.passed)
        self.assertLessEqual(parity.max_delta, 1e-9)
        self.assertEqual(parity.single_vec, parity.padded8_row0_vec)

    def test_padded_slots_stay_masked_zero(self) -> None:
        pkt = self.compiler.compile_packet("p8", self.profile, [self.bundle], [self.decision], target_batch_width=8)
        self.assertEqual(pkt.batch_width, 8)
        self.assertEqual(pkt.active_members, 1)
        for pad_row in pkt.rows[1:]:
            self.assertFalse(pad_row.is_valid)
            self.assertEqual(pad_row.fallback_tier, "PADDING_MASKED")
            self.assertEqual(pad_row.plan_input_vector, [0.0, 0.0, 0.0, 0.0, 0.0])
            self.assertEqual(pad_row.workout_mask, [0] * 8)

    def test_workout_mask_marks_observed_steps_only(self) -> None:
        pkt = self.compiler.compile_packet("pmask", self.profile, [self.bundle], [self.decision], target_batch_width=1)
        self.assertEqual(pkt.rows[0].workout_mask, [1, 1, 0, 0, 0, 0, 0, 0])

    def test_zero_steps_bundle_compiles_without_nan(self) -> None:
        empty_b = CardioNormBundle(
            member_id="mem_e",
            view_name=self.profile.view_name,
            view_config_hash=self.profile.view_config_hash,
            steps=[],
            member_profile_vec=[0.0, 0.0, 0.0, 0.0, 0.0],
            flatline_channels=["resting_hr_bpm"],
            cache_generation=1,
            served_from_cache=False,
        )
        zero_dec = RookieFallbackDecision(
            member_id="mem_e",
            view_config_hash=self.profile.view_config_hash,
            fallback_tier="TIER_2_AGE_BRACKET_PRIOR",
            is_rookie=True,
            ood_flagged=False,
            js_drift_score=0.0,
            z_radius=0.0,
            degraded_flag=True,
            blended_profile_vec=[0.0, 0.0, 0.0, 0.0, 0.0],
            cache_generation=1,
        )
        pkt = self.compiler.compile_packet("pz", self.profile, [empty_b], [zero_dec])
        self.assertEqual(pkt.rows[0].plan_input_vector, [0.0, 0.0, 0.0, 0.0, 0.0])

    def test_sync_view_hash_invalidates_channel_gains_cache(self) -> None:
        self.compiler.compile_packet("p1", self.profile, [self.bundle], [self.decision])
        g0 = self.compiler.cache_generation
        self.assertTrue(self.compiler.sync_view_hash("hash_changed_456"))
        self.assertGreater(self.compiler.cache_generation, g0)

    def test_two_active_members_remain_row_independent(self) -> None:
        b2 = CardioNormBundle(
            member_id="mem_2",
            view_name=self.profile.view_name,
            view_config_hash=self.profile.view_config_hash,
            steps=[NormalizedWorkoutStep("w9", 1.1, -0.8, 0.9, 0.0, 0.8)],
            member_profile_vec=[1.1, -0.8, 0.9, 0.0, 0.8],
            flatline_channels=[],
            cache_generation=1,
            served_from_cache=False,
        )
        d2 = RookieFallbackDecision(
            member_id="mem_2",
            view_config_hash=self.profile.view_config_hash,
            fallback_tier="TIER_0_MATURE_LIVE",
            is_rookie=False,
            ood_flagged=False,
            js_drift_score=0.04,
            z_radius=1.6,
            degraded_flag=False,
            blended_profile_vec=[1.1, -0.8, 0.9, 0.0, 0.8],
            cache_generation=1,
        )
        p_single = self.compiler.compile_packet("s", self.profile, [self.bundle], [self.decision])
        p_pair = self.compiler.compile_packet("p", self.profile, [self.bundle, b2], [self.decision, d2])
        self.assertEqual(p_single.rows[0].plan_input_vector, p_pair.rows[0].plan_input_vector)


if __name__ == "__main__":
    unittest.main()

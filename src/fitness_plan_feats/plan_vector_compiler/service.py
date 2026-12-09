from __future__ import annotations

from typing import Sequence

from fitness_plan_feats.cardio_zscore_norm.contracts import CardioNormBundle
from fitness_plan_feats.pulse_schema_vault.contracts import PulseViewProfile
from fitness_plan_feats.rookie_tier_fallback.contracts import RookieFallbackDecision
from .batch_compiler import compile_plan_packet, verify_batch1_vs_batch8
from .contracts import CompiledPlanPacket, PacketParityReport


class PlanVectorCompilerService:
    """Compiles member heart-rate features into course recommendation packets."""

    def __init__(self, max_steps: int = 8) -> None:
        self.max_steps = int(max_steps)
        self._bound_hash: str | None = None
        self._generation: int = 0
        self._gains_cache: dict[str, list[float]] = {}

    @property
    def cache_generation(self) -> int:
        return self._generation

    def sync_view_hash(self, view_config_hash: str) -> bool:
        if self._bound_hash != view_config_hash:
            self._gains_cache.clear()
            self._bound_hash = view_config_hash
            self._generation += 1
            return True
        return False

    def _get_channel_gains(self, profile: PulseViewProfile) -> list[float]:
        self.sync_view_hash(profile.view_config_hash)
        cached = self._gains_cache.get(profile.view_config_hash)
        if cached is not None:
            return cached
        endurance = float(profile.zone_priors.get("z2_endurance", 0.35))
        peak = float(profile.zone_priors.get("z5_peak", 0.05))
        gains = [
            1.10,
            1.05,
            round(0.95 + 0.35 * endurance, 6),
            0.90,
            round(1.00 + 0.50 * peak, 6),
        ]
        self._gains_cache[profile.view_config_hash] = gains
        return gains

    def compile_packet(
        self,
        packet_id: str,
        profile: PulseViewProfile,
        bundles: Sequence[CardioNormBundle],
        decisions: Sequence[RookieFallbackDecision],
        target_batch_width: int | None = None,
    ) -> CompiledPlanPacket:
        gains = self._get_channel_gains(profile)
        return compile_plan_packet(
            packet_id=packet_id,
            view_name=profile.view_name,
            view_config_hash=profile.view_config_hash,
            bundles=bundles,
            decisions=decisions,
            channel_gains=gains,
            target_batch_width=target_batch_width,
            max_steps=self.max_steps,
            cache_generation=self._generation,
        )

    def verify_parity(
        self,
        profile: PulseViewProfile,
        bundle: CardioNormBundle,
        decision: RookieFallbackDecision,
    ) -> PacketParityReport:
        p1 = self.compile_packet("parity_w1", profile, [bundle], [decision], target_batch_width=1)
        p8 = self.compile_packet("parity_w8", profile, [bundle], [decision], target_batch_width=8)
        return verify_batch1_vs_batch8(p1, p8)

    def compile_single_member_packet(
        self,
        packet_id: str,
        profile: PulseViewProfile,
        bundle: CardioNormBundle,
        decision: RookieFallbackDecision,
    ) -> CompiledPlanPacket:
        """Compile one isolated member packet, numerically identical to its batch row."""
        return self.compile_packet(
            packet_id=packet_id,
            profile=profile,
            bundles=[bundle],
            decisions=[decision],
            target_batch_width=1,
        )

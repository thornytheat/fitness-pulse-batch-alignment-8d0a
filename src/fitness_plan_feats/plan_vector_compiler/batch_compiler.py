from __future__ import annotations

import math
from typing import Sequence

from fitness_plan_feats.cardio_zscore_norm.contracts import CardioNormBundle
from fitness_plan_feats.rookie_tier_fallback.contracts import RookieFallbackDecision
from .contracts import CompiledPlanPacket, CompiledPlanRow, PacketParityReport


def pool_masked_workouts(bundle: CardioNormBundle, max_steps: int) -> tuple[list[float], list[int]]:
    """Average normalized workout vectors over valid step positions only."""
    dims = 5
    totals = [0.0] * dims
    mask: list[int] = []
    hits = 0
    for idx in range(max_steps):
        if idx < len(bundle.steps):
            row_vals = bundle.steps[idx].to_row()
            for d in range(dims):
                totals[d] += float(row_vals[d])
            mask.append(1)
            hits += 1
        else:
            mask.append(0)
    if hits == 0:
        return [0.0] * dims, mask
    return [round(v / hits, 8) for v in totals], mask


def row_unit_l2_scale(vec: Sequence[float], is_valid: bool, eps: float = 1e-10) -> list[float]:
    """Row-isolated L2 normalization preventing padded batch rows from shifting active rows."""
    if not is_valid:
        return [0.0 for _ in vec]
    vals = [float(x) for x in vec]
    sq_sum = math.fsum(x * x for x in vals)
    if sq_sum <= 1e-14:
        return [0.0 for _ in vals]
    norm = math.sqrt(sq_sum + eps)
    return [round(x / norm, 8) for x in vals]


def compile_plan_packet(
    packet_id: str,
    view_name: str,
    view_config_hash: str,
    bundles: Sequence[CardioNormBundle],
    decisions: Sequence[RookieFallbackDecision],
    channel_gains: Sequence[float],
    target_batch_width: int | None = None,
    max_steps: int = 8,
    cache_generation: int = 1,
) -> CompiledPlanPacket:
    """Compile course recommendation input packet preserving batch=1 vs batch=8 parity."""
    compiled_rows: list[CompiledPlanRow] = []
    active_count = 0

    for bundle, dec in zip(bundles, decisions):
        pooled_mean, w_mask = pool_masked_workouts(bundle, max_steps=max_steps)
        merged: list[float] = []
        for idx, (bv, pm) in enumerate(zip(dec.blended_profile_vec, pooled_mean)):
            gain = float(channel_gains[idx]) if idx < len(channel_gains) else 1.0
            merged.append(gain * (0.65 * float(bv) + 0.35 * float(pm)))
        unit_vec = row_unit_l2_scale(merged, is_valid=True)
        compiled_rows.append(
            CompiledPlanRow(
                member_id=dec.member_id,
                is_valid=True,
                fallback_tier=dec.fallback_tier,
                plan_input_vector=unit_vec,
                pooled_workout_mean=pooled_mean,
                workout_mask=w_mask,
            )
        )
        active_count += 1

    width = target_batch_width if target_batch_width is not None else len(compiled_rows)
    while len(compiled_rows) < width:
        pad_num = len(compiled_rows)
        compiled_rows.append(
            CompiledPlanRow(
                member_id=f"__pad_slot_{pad_num}",
                is_valid=False,
                fallback_tier="PADDING_MASKED",
                plan_input_vector=[0.0, 0.0, 0.0, 0.0, 0.0],
                pooled_workout_mean=[0.0, 0.0, 0.0, 0.0, 0.0],
                workout_mask=[0] * max_steps,
            )
        )

    return CompiledPlanPacket(
        packet_id=packet_id,
        view_name=view_name,
        view_config_hash=view_config_hash,
        batch_width=len(compiled_rows),
        active_members=active_count,
        cache_generation=cache_generation,
        rows=compiled_rows,
    )


def verify_batch1_vs_batch8(
    pkt1: CompiledPlanPacket,
    pkt8: CompiledPlanPacket,
    tol: float = 1e-9,
) -> PacketParityReport:
    v1 = pkt1.rows[0].plan_input_vector if pkt1.rows else []
    v8 = pkt8.rows[0].plan_input_vector if pkt8.rows else []
    if not v1 or len(v1) != len(v8):
        return PacketParityReport(max_delta=float("inf"), passed=False, single_vec=list(v1), padded8_row0_vec=list(v8))
    delta = max(abs(a - b) for a, b in zip(v1, v8))
    return PacketParityReport(max_delta=delta, passed=delta <= tol, single_vec=list(v1), padded8_row0_vec=list(v8))

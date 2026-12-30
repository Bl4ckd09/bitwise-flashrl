from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Iterable, Sequence
import math


@dataclass(frozen=True)
class MismatchStats:
    num_tokens: int
    bitwise_exact_frac: float
    max_abs_diff: float
    mean_abs_diff: float
    kl_k1: float
    kl_k3: float
    min_is_ratio: float
    max_is_ratio: float

    def to_dict(self) -> dict[str, float | int]:
        return asdict(self)


def compute_logprob_mismatch(
    logp_rollout: Sequence[float],
    logp_train: Sequence[float],
    mask: Sequence[bool | int] | None = None,
) -> MismatchStats:
    """Measure train-inference logprob divergence on generated tokens.

    Args:
        logp_rollout: Token log-probabilities recorded by the rollout engine (vLLM).
        logp_train: Token log-probabilities recomputed by the trainer on the same tokens.
        mask: Optional boolean/0-1 mask (True/1 = response token to include).
    """
    if len(logp_rollout) != len(logp_train):
        raise ValueError(
            f"Length mismatch: rollout={len(logp_rollout)} vs train={len(logp_train)}"
        )
    if mask is not None and len(mask) != len(logp_rollout):
        raise ValueError(
            f"Mask length mismatch: mask={len(mask)} vs rollout={len(logp_rollout)}"
        )

    pairs: list[tuple[float, float]] = []
    for idx, (lr, lt) in enumerate(zip(logp_rollout, logp_train)):
        if mask is None or bool(mask[idx]):
            pairs.append((float(lr), float(lt)))

    if not pairs:
        raise ValueError("No active tokens after applying mask.")

    n = len(pairs)
    exact = 0
    abs_diffs: list[float] = []
    k1_vals: list[float] = []
    k3_vals: list[float] = []
    ratios: list[float] = []

    for lr, lt in pairs:
        if lr == lt:
            exact += 1
        diff = lt - lr
        abs_diffs.append(abs(diff))
        # k1 = E_rollout[logp_rollout - logp_train]
        k1_vals.append(lr - lt)
        # Schulman k3 unbiased non-negative KL estimator: exp(logp_train - logp_rollout) - (logp_train - logp_rollout) - 1
        ratio = math.exp(max(min(diff, 40.0), -40.0))
        ratios.append(ratio)
        k3_vals.append(ratio - diff - 1.0)

    return MismatchStats(
        num_tokens=n,
        bitwise_exact_frac=exact / n,
        max_abs_diff=max(abs_diffs),
        mean_abs_diff=sum(abs_diffs) / n,
        kl_k1=sum(k1_vals) / n,
        kl_k3=sum(k3_vals) / n,
        min_is_ratio=min(ratios),
        max_is_ratio=max(ratios),
    )


def grpo_tis_loss(
    logp_train: Sequence[float],
    logp_rollout: Sequence[float],
    advantages: Sequence[float],
    mask: Sequence[bool | int] | None = None,
    tis_clip: float | None = 2.0,
    *,
    no_is: bool = False,
) -> tuple[float, float]:
    """Return the trainer's mean policy loss (without KL) and clipped fraction.

    Each token contributes -weight * advantage * logp_train. With tis_clip=None
    use raw ratios, or pass no_is=True as well for unit weights.
    """
    n_total = len(logp_train)
    if len(logp_rollout) != n_total or len(advantages) != n_total:
        raise ValueError("logp_train, logp_rollout, and advantages must have equal length.")
    if mask is not None and len(mask) != n_total:
        raise ValueError("mask must match sequence length.")
    if tis_clip is not None and (no_is or not math.isfinite(tis_clip) or tis_clip <= 0):
        raise ValueError("Use a finite positive clip or None for raw or disabled IS")

    losses: list[float] = []
    clipped = 0
    for idx in range(n_total):
        if mask is not None and not bool(mask[idx]):
            continue
        diff = float(logp_train[idx]) - float(logp_rollout[idx])
        ratio = 1.0 if no_is else math.exp(max(min(diff, 20.0), -20.0))
        if tis_clip is not None and ratio > tis_clip:
            ratio = tis_clip
            clipped += 1
        losses.append(-ratio * float(advantages[idx]) * float(logp_train[idx]))

    if not losses:
        return 0.0, 0.0

    return sum(losses) / len(losses), clipped / len(losses)


def merge_lora_delta(
    base_weight: Sequence[Sequence[float]],
    lora_a: Sequence[Sequence[float]],
    lora_b: Sequence[Sequence[float]],
    alpha: float,
    rank: int,
) -> list[list[float]]:
    """Reference CPU merge: W_merged = W_base + (alpha / rank) * (B @ A).

    Used to verify LoRA weight merging before syncing updated BF16 weights into
    vLLM (for both Bitwise RL and FlashRL FP8 re-quantization).
    """
    if rank <= 0:
        raise ValueError("rank must be positive.")
    out_dim = len(base_weight)
    in_dim = len(base_weight[0]) if out_dim else 0
    if len(lora_b) != out_dim or any(len(row) != rank for row in lora_b):
        raise ValueError("lora_b shape must be (out_dim, rank).")
    if len(lora_a) != rank or any(len(row) != in_dim for row in lora_a):
        raise ValueError("lora_a shape must be (rank, in_dim).")

    scale = alpha / float(rank)
    merged: list[list[float]] = []
    for i in range(out_dim):
        row: list[float] = []
        for j in range(in_dim):
            delta = 0.0
            for k in range(rank):
                delta += float(lora_b[i][k]) * float(lora_a[k][j])
            row.append(float(base_weight[i][j]) + scale * delta)
        merged.append(row)
    return merged

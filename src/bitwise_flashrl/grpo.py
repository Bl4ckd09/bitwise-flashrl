from __future__ import annotations

import math
import re
from typing import Sequence


def extract_last_boxed(text: str) -> str | None:
    """Return stripped contents of the last \\boxed{...}, or None if absent or unclosed."""
    idx = text.rfind("\\boxed{")
    if idx != -1:
        start = idx + len("\\boxed{")
        depth = 1
        pos = start
        while pos < len(text) and depth > 0:
            ch = text[pos]
            if ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
            pos += 1
        if depth == 0:
            return text[start : pos - 1].strip()
    return None


def extract_boxed(text: str) -> str | None:
    """Extract an answer for scoring, allowing the GSM8K fallback."""
    boxed = extract_last_boxed(text)
    if boxed is not None:
        return boxed

    # Fallback for GSM8K "#### <answer>" format
    m = re.findall(r"####\s*([^\n]+)", text)
    if m:
        return m[-1].strip()
    return None


_INTEGER = r"[+-]?(?:\d+|[1-9]\d{0,2}(?:,\d{3})+)"
_SCALAR = re.compile(rf"{_INTEGER}(?:\.\d+)?(?:\\?%|\\pi)?")
_TEX_FRACTION = re.compile(rf"\\d?frac\{{({_INTEGER})\}}\{{({_INTEGER})\}}")
_FRACTION = re.compile(rf"{_INTEGER}/{_INTEGER}")


def _normalize_numbers(s: str) -> str:
    # Split at spaced commas before compacting TeX whitespace. A comma in
    # a tuple or another composite expression must never disappear.
    parts = [
        re.sub(r"(?<!\d) | (?!\d)", "", part)
        for part in re.split(r" , ?|, ", s)
    ]
    if all(_SCALAR.fullmatch(part) for part in parts):
        numbers = [part.replace(",", "") for part in parts]
        joined = ",".join(numbers)
        # Gold can be normalized twice. Preserve the list boundary if a
        # second pass could mistake the result for a grouped number.
        return ", ".join(numbers) if _SCALAR.fullmatch(joined) else joined

    compact = ",".join(parts)
    frac = _TEX_FRACTION.fullmatch(compact)
    if not frac and not _FRACTION.fullmatch(compact):
        return compact
    if len(parts) > 1:
        return ", ".join(parts)
    if frac:
        compact = f"{frac[1]}/{frac[2]}"
    return compact.replace(",", "")


def normalize_answer(ans: str | None) -> str:
    if ans is None:
        return ""
    s = ans.replace("$", "").strip().rstrip(".").strip()
    # Strip outer \text{...}
    if s.startswith("\\text{") and s.endswith("}"):
        s = s[len("\\text{") : -1]
    s = _normalize_numbers(" ".join(s.split()))
    # Normalize integer-valued decimals like "66.0" -> "66"
    if re.fullmatch(r"-?\d+\.0+", s):
        s = s.split(".", 1)[0]
    return s


def math_reward(completion: str, gold: str, format_bonus: float = 0.0) -> float:
    """Binary verifiable math reward with optional small format bonus."""
    pred = extract_boxed(completion)
    if pred is None:
        return 0.0
    if normalize_answer(pred) == normalize_answer(gold):
        return 1.0
    return format_bonus


def compute_group_advantages(
    rewards: Sequence[float],
    group_size: int,
    eps: float = 1e-8,
) -> list[float]:
    """GRPO group-relative z-score advantages.

    Groups with zero reward variance get 0.0 advantage (no noisy gradient).
    """
    if group_size <= 0:
        raise ValueError("group_size must be positive.")
    if len(rewards) % group_size != 0:
        raise ValueError(
            f"len(rewards)={len(rewards)} must be divisible by group_size={group_size}"
        )

    advantages: list[float] = []
    for start in range(0, len(rewards), group_size):
        grp = [float(r) for r in rewards[start : start + group_size]]
        mean = sum(grp) / group_size
        var = sum((r - mean) ** 2 for r in grp) / group_size
        std = math.sqrt(var)
        if std < eps:
            advantages.extend([0.0] * group_size)
        else:
            advantages.extend([(r - mean) / (std + eps) for r in grp])
    return advantages


def sampling_tag(mode: str, clip: float | None, no_is: bool) -> str:
    if no_is:
        return f"{mode}_no_is"
    return f"{mode}_clip{clip}" if clip else f"{mode}_raw_is"


def grpo_tis_loss_torch(
    logp_train,
    logp_rollout,
    advantages,
    mask,
    tis_clip: float | None = 2.0,
    logp_ref=None,
    kl_beta: float = 0.0,
    *, no_is: bool = False,
):
    """Differentiable PyTorch GRPO loss with FlashRL Token-level Importance Sampling.

    Uses stop-gradient importance weights:
        w_t = clamp(exp(logp_train.detach() - logp_rollout), max=tis_clip)
        L_pg = -sum(w_t * A_t * logp_train * mask) / sum(mask)

    When logp_train == logp_rollout (Bitwise RL, KL=0), w_t == 1.0 identically.
    When FP8 rollout introduces mismatch, tis_clip bounds gradient spikes.
    """
    import torch

    if tis_clip is not None and (no_is or not math.isfinite(tis_clip) or tis_clip <= 0):
        raise ValueError("Use a finite positive clip or None for raw or disabled IS")
    diff = (logp_train.detach() - logp_rollout.detach()).clamp(-20.0, 20.0)
    is_ratio = torch.exp(diff)
    if tis_clip is not None:
        clipped = (is_ratio > tis_clip).to(mask.dtype)
        weights = is_ratio.clamp(max=tis_clip)
    else:
        clipped = torch.zeros_like(mask)
        weights = torch.ones_like(is_ratio) if no_is else is_ratio

    denom = mask.sum().clamp(min=1.0)
    pg_loss = -(weights * advantages * logp_train * mask).sum() / denom

    kl_loss = torch.zeros((), device=logp_train.device, dtype=logp_train.dtype)
    if kl_beta > 0.0 and logp_ref is not None:
        ref_diff = (logp_ref - logp_train).clamp(-20.0, 20.0)
        k3 = torch.exp(ref_diff) - ref_diff - 1.0
        kl_loss = (k3 * mask).sum() / denom

    total_loss = pg_loss + kl_beta * kl_loss
    metrics = {
        "pg_loss": float(pg_loss.detach().item()),
        "kl_loss": float(kl_loss.detach().item()),
        "tis_clip_frac": float((clipped * mask).sum().item() / denom.item()),
        "mean_weight": float(((weights * mask).sum() / denom).item()),
        "mean_is_ratio": float((is_ratio * mask).sum().item() / denom.item()),
        "max_is_ratio": float((is_ratio * mask).max().item()),
    }
    return total_loss, metrics

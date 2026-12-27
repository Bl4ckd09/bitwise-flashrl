#!/usr/bin/env python3
"""Plot 40-step Qwen3-8B LoRA GRPO curves (Bitwise KL=0 vs FlashRL FP8 + TIS vs raw IS)."""

from __future__ import annotations

import json
from pathlib import Path
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results"


def rolling_mean(vals: list[float], window: int = 5) -> list[float]:
    out = []
    for i in range(len(vals)):
        lo = max(0, i - window + 1)
        chunk = vals[lo : i + 1]
        out.append(sum(chunk) / len(chunk))
    return out


def main() -> None:
    series = [
        ("Bitwise KL=0 (BF16)", "grpo_qwen3-8b_bitwise_s40_t1024_summary.json", "#1f77b4", "-"),
        ("FlashRL FP8 + TIS (clip=2.0)", "grpo_qwen3-8b_flashrl_fp8_s40_t1024_summary.json", "#2ca02c", "-"),
        ("FlashRL FP8 raw IS", "grpo_qwen3-8b_flashrl_fp8_notis_s40_t1024_summary.json", "#d62728", "--"),
    ]

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.2), dpi=160)
    ax_acc, ax_kl, ax_gn = axes

    for label, fname, color, ls in series:
        data = json.loads((RESULTS / fname).read_text())
        logs = data["steps_log"]
        steps = [r["step"] for r in logs]
        acc = rolling_mean([r["accuracy"] * 100.0 for r in logs], window=5)
        kl = [r["mismatch"]["kl_k3"] for r in logs]
        gn = [r["grad_norm"] for r in logs]

        ax_acc.plot(steps, acc, label=label, color=color, linestyle=ls, linewidth=2.0)
        ax_kl.plot(steps, kl, label=label, color=color, linestyle=ls, linewidth=2.0)
        ax_gn.plot(steps, gn, label=label, color=color, linestyle=ls, linewidth=1.8)

    ax_acc.set_title("GSM8K accuracy (5-step rolling)")
    ax_acc.set_xlabel("GRPO step")
    ax_acc.set_ylabel("Accuracy (%)")
    ax_acc.set_ylim(30, 95)
    ax_acc.grid(True, alpha=0.25)
    ax_acc.legend(loc="lower right", fontsize=8.5, frameon=True)

    ax_kl.set_title("Train-inference KL (k3) per step")
    ax_kl.set_xlabel("GRPO step")
    ax_kl.set_ylabel("kl_k3 (rollout vs trainer)")
    ax_kl.grid(True, alpha=0.25)

    ax_gn.set_title("LoRA gradient norm per step")
    ax_gn.set_xlabel("GRPO step")
    ax_gn.set_ylabel("Grad norm")
    ax_gn.grid(True, alpha=0.25)

    fig.suptitle(
        "Qwen3-8B LoRA GRPO on 1x H100 (40 steps, max_tokens=1024, B=4 x G=4)",
        fontsize=11.5,
        y=1.02,
    )
    fig.tight_layout()
    out_path = RESULTS / "grpo_qwen3_8b_s40_t1024.png"
    fig.savefig(out_path, bbox_inches="tight")
    print(f"Saved {out_path}")


if __name__ == "__main__":
    main()

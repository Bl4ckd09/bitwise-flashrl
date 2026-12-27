#!/usr/bin/env python3
"""Fair BF16 evaluation of saved LoRA checkpoints (Bitwise, FP8+TIS, FP8 raw IS).

Merges each saved LoRA checkpoint into the BF16 base weights of Qwen3-8B, loads
them into the exact same BF16 vLLM engine (VLLM_BATCH_INVARIANT=1), and evaluates
the same 200 held-out GSM8K test problems greedily (temp=0, max_tokens=1024).
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import re
import time

os.environ["VLLM_BATCH_INVARIANT"] = "1"
os.environ["VLLM_ENABLE_V1_MULTIPROCESSING"] = "0"

from bitwise_flashrl.grpo import extract_boxed, math_reward, normalize_answer


def load_gsm8k_test(n: int) -> list[dict[str, str]]:
    from datasets import load_dataset

    ds = load_dataset("openai/gsm8k", "main", split="test")
    rows = []
    for row in ds:
        gold = extract_boxed(row["answer"]) or row["answer"].split("####")[-1].strip()
        rows.append(
            {
                "prompt": f"Solve step by step and end with \\boxed{{answer}}: {row['question']}",
                "answer": normalize_answer(gold),
            }
        )
    return rows[:n]


def parse_lora_pairs(sd: dict) -> dict[str, tuple]:
    """Map either BitwiseQwen3 or PEFT LoRA state_dict keys to HF weight names."""
    pairs: dict[str, dict[str, object]] = {}
    attn_projs = {"q_proj", "k_proj", "v_proj", "o_proj"}
    mlp_projs = {"gate_proj", "up_proj", "down_proj"}

    for k, v in sd.items():
        # Format 1 (BitwiseQwen3ForCausalLM): layers.{i}.{proj}.lora_A / lora_B
        m1 = re.fullmatch(r"layers\.(\d+)\.(\w+)\.(lora_[AB])", k)
        if m1:
            layer_idx, proj, ab = m1.group(1), m1.group(2), m1.group(3)
            sub = "self_attn" if proj in attn_projs else "mlp"
            hf_key = f"model.layers.{layer_idx}.{sub}.{proj}.weight"
            pairs.setdefault(hf_key, {})[ab] = v
            continue

        # Format 2 (PEFT): base_model.model.model.layers.{i}.{sub}.{proj}.lora_A.default.weight
        m2 = re.search(r"layers\.(\d+)\.(self_attn|mlp)\.(\w+)\.(lora_[AB])", k)
        if m2:
            layer_idx, sub, proj, ab = m2.group(1), m2.group(2), m2.group(3), m2.group(4)
            hf_key = f"model.layers.{layer_idx}.{sub}.{proj}.weight"
            pairs.setdefault(hf_key, {})[ab] = v
            continue

    result = {}
    for hf_key, d in pairs.items():
        if "lora_A" in d and "lora_B" in d:
            result[hf_key] = (d["lora_A"], d["lora_B"])
    return result


def eval_vllm(llm, rows: list[dict[str, str]], max_tokens: int) -> dict:
    from vllm import SamplingParams

    t0 = time.perf_counter()
    prompts = [r["prompt"] for r in rows]
    golds = [r["answer"] for r in rows]
    sp = SamplingParams(temperature=0.0, max_tokens=max_tokens, seed=42)
    outputs = llm.generate(prompts, sp)
    correct = 0
    boxed = 0
    total_tokens = 0
    for out, gold in zip(outputs, golds):
        seq = out.outputs[0]
        total_tokens += len(seq.token_ids)
        if extract_boxed(seq.text) is not None:
            boxed += 1
        if math_reward(seq.text, gold, format_bonus=0.0) >= 1.0:
            correct += 1
    elapsed = time.perf_counter() - t0
    n = max(len(rows), 1)
    return {
        "num_samples": len(rows),
        "correct": correct,
        "accuracy": correct / n,
        "boxed_frac": boxed / n,
        "total_tokens": total_tokens,
        "eval_sec": elapsed,
        "eval_tok_per_sec": total_tokens / max(elapsed, 1e-6),
    }


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", default="Qwen/Qwen3-8B")
    p.add_argument("--ckpt-dir", type=Path, default=Path("/results/grpo/checkpoints"))
    p.add_argument("--eval-samples", type=int, default=200)
    p.add_argument("--max-tokens", type=int, default=1024)
    p.add_argument("--lora-alpha", type=float, default=64.0)
    p.add_argument("--out", type=Path, default=Path("/results/eval_bf16_fair_v2_qwen3-8b.json"))
    args = p.parse_args()

    import torch
    from transformers import AutoModelForCausalLM
    from vllm import LLM

    eval_rows = load_gsm8k_test(args.eval_samples)

    # Load clean BF16 base state dict on CPU for exact merging
    hf_model = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.bfloat16, device_map="cpu")
    base_sd = {k: v.detach().clone() for k, v in hf_model.state_dict().items()}
    del hf_model

    llm = LLM(
        model=args.model,
        dtype="bfloat16",
        seed=42,
        gpu_memory_utilization=0.65,
    )

    results = {"model": args.model, "eval_samples": args.eval_samples, "eval_precision": "bf16_bitwise", "runs": {}}

    # 1. Base model (no LoRA)
    base_res = eval_vllm(llm, eval_rows, args.max_tokens)
    results["runs"]["base_bf16"] = base_res
    print(f"[base_bf16] acc={base_res['accuracy']:.4f} ({base_res['correct']}/{base_res['num_samples']})", flush=True)

    # 2. Each saved LoRA checkpoint merged into BF16 and evaluated on the exact same BF16 engine
    ckpts = [
        ("bitwise_kl0", args.ckpt_dir / "lora_qwen3-8b_bitwise_s40.pt"),
        ("flashrl_fp8_tis", args.ckpt_dir / "lora_qwen3-8b_flashrl_fp8_s40.pt"),
        ("flashrl_fp8_notis", args.ckpt_dir / "lora_qwen3-8b_flashrl_fp8_notis_s40.pt"),
    ]
    # Include explicitly tagged sampling runs alongside legacy checkpoints.
    for pattern in ("*_clip*", "*_raw_is", "*_no_is"):
        for path in sorted(args.ckpt_dir.glob(f"lora_qwen3-8b_{pattern}_s40.pt")):
            ckpts.append((path.stem, path))
    if not any(p.is_file() for _, p in ckpts):
        ckpts = [(p.stem, p) for p in sorted(args.ckpt_dir.glob("*.pt"))]

    for tag, path in ckpts:
        if not path.is_file():
            print(f"[skip] missing checkpoint {path}", flush=True)
            continue
        lora_sd = torch.load(path, map_location="cpu", weights_only=True)
        pairs = parse_lora_pairs(lora_sd)
        assert len(pairs) > 0, f"Parsed 0 LoRA pairs from {path} (keys sample: {list(lora_sd.keys())[:4]})"

        merged_weights = []
        for k, base_w in base_sd.items():
            if k in pairs:
                la, lb = pairs[k]
                rank = la.shape[0]
                scale = args.lora_alpha / float(rank)
                # Preserve the saved adapter precision until the final BF16 cast.
                w_merged = (base_w.cuda() + (lb.cuda() @ la.cuda()) * scale).to(torch.bfloat16)
                merged_weights.append((k, w_merged))
            else:
                merged_weights.append((k, base_w.cuda()))

        llm.apply_model(lambda m: m.load_weights(merged_weights))
        llm.reset_prefix_cache()
        del merged_weights
        torch.cuda.empty_cache()

        res = eval_vllm(llm, eval_rows, args.max_tokens)
        res["num_merged_lora_layers"] = len(pairs)
        res["checkpoint"] = str(path)
        results["runs"][tag] = res
        print(
            f"[{tag} -> bf16 eval] acc={res['accuracy']:.4f} ({res['correct']}/{res['num_samples']}) "
            f"merged_layers={len(pairs)}",
            flush=True,
        )

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(results, indent=2) + "\n")
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()

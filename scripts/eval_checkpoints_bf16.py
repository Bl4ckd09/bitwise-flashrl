#!/usr/bin/env python3
"""Fair BF16 evaluation of saved LoRA checkpoints (Bitwise, FP8+TIS, FP8 raw IS).

Merges each saved LoRA checkpoint into the BF16 base weights of Qwen3-8B, loads
them into the exact same BF16 vLLM engine (VLLM_BATCH_INVARIANT=1), and evaluates
the same 200 held-out GSM8K test problems greedily (temp=0, max_tokens=1024).
"""

from __future__ import annotations

import argparse
import io
import json
import os
from pathlib import Path
import re
import time

os.environ["VLLM_BATCH_INVARIANT"] = "1"
os.environ["VLLM_ENABLE_V1_MULTIPROCESSING"] = "0"

from bitwise_flashrl.provenance import (
    begin, checkpoint_bytes, fingerprint, model_revision, training_checkpoint, write_report,
)
from bitwise_flashrl.grpo import extract_boxed, extract_last_boxed, math_reward, normalize_answer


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


def validated_lora_pairs(lora_sd: dict, base_sd: dict) -> dict[str, tuple]:
    """Validate the entire checkpoint before transferring weights for the merge."""
    import torch

    pairs = parse_lora_pairs(lora_sd)
    if not pairs or len(pairs) * 2 != len(lora_sd) or not pairs.keys() <= base_sd.keys():
        raise ValueError("Incomplete or incompatible LoRA pairs")
    for key, (a, b) in pairs.items():
        base = base_sd[key]
        if not all(isinstance(t, torch.Tensor) and t.ndim == 2 for t in (base, a, b)):
            raise ValueError(f"Expected matrix tensors for {key}")
        # Addition would silently broadcast a single row or column across the base.
        rows, cols = base.shape
        rank = a.shape[0]
        if min(rows, cols, rank) < 1 or a.shape[1] != cols or b.shape != (rows, rank):
            raise ValueError(
                f"Incompatible LoRA dimensions for {key}: "
                f"base={tuple(base.shape)}, A={tuple(a.shape)}, B={tuple(b.shape)}"
            )
    return pairs


def eval_vllm(llm, rows: list[dict[str, str]], max_tokens: int, seed: int) -> dict:
    from vllm import SamplingParams

    t0 = time.perf_counter()
    prompts = [r["prompt"] for r in rows]
    golds = [r["answer"] for r in rows]
    sp = SamplingParams(temperature=0.0, max_tokens=max_tokens, seed=seed)
    outputs = llm.generate(prompts, sp)
    correct = 0
    boxed = 0
    total_tokens = 0
    for out, gold in zip(outputs, golds, strict=True):
        seq = out.outputs[0]
        total_tokens += len(seq.token_ids)
        if extract_last_boxed(seq.text):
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


def legacy_checkpoints(directory: Path):
    ckpts = [
        ("bitwise_kl0", directory / "lora_qwen3-8b_bitwise_s40.pt"),
        ("flashrl_fp8_tis", directory / "lora_qwen3-8b_flashrl_fp8_s40.pt"),
        ("flashrl_fp8_notis", directory / "lora_qwen3-8b_flashrl_fp8_notis_s40.pt"),
    ]
    # Include explicitly tagged sampling runs alongside legacy checkpoints.
    for pattern in ("*_clip*", "*_raw_is", "*_no_is"):
        for path in sorted(directory.glob(f"lora_qwen3-8b_{pattern}_s40.pt")):
            ckpts.append((path.stem, path))
    if not any(p.is_file() for _, p in ckpts):
        ckpts = [(p.stem, p) for p in sorted(directory.glob("*.pt"))]
    return [(tag, path) for tag, path in ckpts if path.is_file()]


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", default="Qwen/Qwen3-8B")
    p.add_argument("--ckpt-dir", type=Path, default=Path("/results/grpo/checkpoints"))
    p.add_argument("--training-run", help="Select one saved GRPO run by ID instead of legacy files")
    p.add_argument("--training-digest", help="Canonical SHA-256 of the local training report")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--eval-samples", type=int, default=200)
    p.add_argument("--max-tokens", type=int, default=1024)
    p.add_argument("--lora-alpha", type=float, default=64.0)
    p.add_argument("--out", type=Path, default=None)
    args = p.parse_args()
    provenance = begin(__file__, args)
    output = args.out or Path("results/runs") / provenance["run_id"] / "bf16.json"
    binding = {}
    if bool(args.training_run) != bool(args.training_digest):
        p.error("Provide both --training-run and --training-digest")
    if args.training_run:
        path, binding = training_checkpoint(
            args.ckpt_dir.parent / "runs", args.training_run,
            args.model, args.lora_alpha, args.training_digest,
        )
        ckpts = [(args.training_run, path)]
    else:
        # The original volume contains unbound, pre-provenance checkpoints.
        ckpts = legacy_checkpoints(args.ckpt_dir)
    if not ckpts:
        raise ValueError("No matching checkpoints")

    import torch
    from transformers import AutoModelForCausalLM
    from vllm import LLM

    eval_rows = load_gsm8k_test(args.eval_samples)
    if not eval_rows or len(eval_rows) != args.eval_samples:
        raise ValueError("Incomplete evaluation sample")
    provenance["eval_rows_sha256"] = fingerprint(eval_rows)

    # Load clean BF16 base state dict on CPU for exact merging
    hf_model = AutoModelForCausalLM.from_pretrained(
        args.model, revision=binding.get("model_revision"), dtype=torch.bfloat16, device_map="cpu"
    )
    provenance["model_revision"] = model_revision(args.model, hf_model.config)
    if binding and provenance["model_revision"] != binding["model_revision"]:
        raise ValueError("Evaluation base model differs from training")
    base_sd = {k: v.detach().clone() for k, v in hf_model.state_dict().items()}
    del hf_model

    llm = LLM(
        model=args.model,
        revision=provenance["model_revision"],
        dtype="bfloat16",
        seed=args.seed,
        gpu_memory_utilization=0.65,
    )

    results = {"provenance": provenance, "model": args.model, "eval_samples": args.eval_samples, "eval_precision": "bf16_bitwise", "runs": {}}

    # 1. Base model (no LoRA)
    base_res = eval_vllm(llm, eval_rows, args.max_tokens, args.seed)
    results["runs"]["base_bf16"] = base_res
    print(f"[base_bf16] acc={base_res['accuracy']:.4f} ({base_res['correct']}/{base_res['num_samples']})", flush=True)

    for tag, path in ckpts:
        raw, checksum = checkpoint_bytes(path, binding.get("checkpoint_sha256"))
        lora_sd = torch.load(io.BytesIO(raw), map_location="cpu", weights_only=True)
        del raw
        pairs = validated_lora_pairs(lora_sd, base_sd)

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

        res = eval_vllm(llm, eval_rows, args.max_tokens, args.seed)
        res["num_merged_lora_layers"] = len(pairs)
        res.update(binding)
        res["checkpoint"] = str(path)
        res["checkpoint_sha256"] = checksum
        res["training_source"] = "linked" if binding else "legacy_unverified"
        results["runs"][tag] = res
        print(
            f"[{tag} -> bf16 eval] acc={res['accuracy']:.4f} ({res['correct']}/{res['num_samples']}) "
            f"merged_layers={len(pairs)}",
            flush=True,
        )

    write_report(output, results)
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()

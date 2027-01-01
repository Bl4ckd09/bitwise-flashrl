#!/usr/bin/env python3
"""Single-H100 LoRA GRPO loop comparing Baseline BF16, Bitwise BF16, and FP8 + TIS.

Usage:
  python scripts/train_grpo_lora.py --model Qwen/Qwen3-1.7B --mode bitwise --steps 3
  python scripts/train_grpo_lora.py --model Qwen/Qwen3-8B --mode flashrl_fp8 --steps 20 --tis-clip 2.0
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import os
from pathlib import Path
import random
import time

from bitwise_flashrl.provenance import begin, fingerprint, model_revision, sha, write_report
from bitwise_flashrl.grpo import (
    compute_group_advantages,
    extract_boxed,
    extract_last_boxed,
    grpo_tis_loss_torch,
    math_reward,
    normalize_answer,
    sampling_tag,
)
from bitwise_flashrl.metrics import compute_logprob_mismatch


def configure_env(mode: str) -> dict[str, str]:
    applied: dict[str, str] = {
        # In-process V1 engine core so apply_model() can sync weights directly on 1 GPU.
        "VLLM_ENABLE_V1_MULTIPROCESSING": "0",
    }
    if mode == "bitwise":
        applied["VLLM_BATCH_INVARIANT"] = "1"
    for k, v in applied.items():
        os.environ[k] = v
    return applied


def load_math_dataset(
    dataset: str,
    prompts_path: Path | None,
    limit: int,
    seed: int,
    split: str = "train",
) -> list[dict[str, str]]:
    if prompts_path is not None:
        items = json.loads(prompts_path.read_text())
        return [{"prompt": x["prompt"], "answer": str(x["answer"])} for x in items]

    from datasets import load_dataset

    if dataset == "math500":
        ds = load_dataset("HuggingFaceH4/MATH-500", split="test")
        all_rows = [
            {
                "prompt": f"Solve step by step and end with \\boxed{{answer}}: {row['problem']}",
                "answer": normalize_answer(str(row["answer"])),
            }
            for row in ds
        ]
        # Deterministic 350 train / 150 held-out test split of MATH-500
        if split == "test":
            rows = all_rows[350:]
        else:
            rows = list(all_rows[:350])
            rng = random.Random(seed)
            rng.shuffle(rows)
        return rows[:limit] if limit > 0 else rows

    ds = load_dataset(dataset, "main", split=split)
    rows: list[dict[str, str]] = []
    for row in ds:
        gold = extract_boxed(row["answer"]) or row["answer"].split("####")[-1].strip()
        rows.append(
            {
                "prompt": f"Solve step by step and end with \\boxed{{answer}}: {row['question']}",
                "answer": normalize_answer(gold),
            }
        )
    if split == "train":
        rng = random.Random(seed)
        rng.shuffle(rows)
    return rows[:limit] if limit > 0 else rows


def evaluate_heldout(llm, eval_rows: list[dict[str, str]], max_tokens: int, seed: int) -> dict:
    """Greedy pass@1 evaluation on held-out GSM8K test split."""
    from vllm import SamplingParams

    t0 = time.perf_counter()
    prompts = [r["prompt"] for r in eval_rows]
    golds = [r["answer"] for r in eval_rows]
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
    n = max(len(eval_rows), 1)
    return {
        "num_samples": len(eval_rows),
        "correct": correct,
        "accuracy": correct / n,
        "boxed_frac": boxed / n,
        "total_tokens": total_tokens,
        "eval_sec": elapsed,
        "eval_tok_per_sec": total_tokens / max(elapsed, 1e-6),
    }


def extract_merged_hf_weights(peft_model) -> list[tuple[str, object]]:
    """Export the trainer's single linear LoRA adapter without modifying BF16 bases."""
    import torch
    from peft.tuners.lora import LoraLayer

    base = peft_model.get_base_model()
    layers = {
        f"{name}.base_layer.weight": layer
        for name, layer in base.named_modules() if isinstance(layer, LoraLayer)
    }
    if not layers:
        raise ValueError("No PEFT LoRA layers to export")

    weights = []
    with torch.no_grad():
        for name, param in base.named_parameters():
            if "lora_" in name:
                continue
            layer = layers.pop(name, None)
            if layer is None:
                value = param.detach().clone()
            else:
                if (layer.merged or layer.disable_adapters or layer.active_adapters != ["default"]
                        or not isinstance(layer.get_base_layer(), torch.nn.Linear)
                        or layer.use_dora.get("default", False)):
                    raise ValueError(f"Expected one active, unmerged linear LoRA adapter at {name}")
                # Adding and subtracting a delta in BF16 is lossy. Round only the
                # exported copy, as in the standalone checkpoint evaluator.
                value = (param + layer.get_delta_weight("default")).to(param.dtype)
            weights.append((name.replace(".base_layer.", "."), value))
    if layers:
        raise ValueError(f"Missing base weights for LoRA layers: {list(layers)}")
    return weights


def sync_lora_to_vllm(trainer_model, llm, is_fp8: bool) -> float:
    """Sync merged BF16 LoRA weights into vLLM (re-quantizing to FP8 when enabled)."""
    import torch

    t0 = time.perf_counter()
    if hasattr(trainer_model, "merged_hf_weights"):
        weights = trainer_model.merged_hf_weights()
    else:
        weights = extract_merged_hf_weights(trainer_model)

    def _reload(vllm_model):
        fp8_modules = []
        if is_fp8:
            # Online FP8 linear layers store transposed float8 weights (in, out) with
            # stride (1, in) and a (1,) weight_scale tensor captured by Inductor/CUDA graphs.
            # Load merged BF16 into temporary (out, in) storage, then quantize back in-place.
            for module in vllm_model.modules():
                qm = getattr(module, "quant_method", None)
                w = getattr(module, "weight", None)
                if (
                    qm is not None
                    and hasattr(qm, "process_weights_after_loading")
                    and w is not None
                    and w.dtype == torch.float8_e4m3fn
                ):
                    orig_buf = w.data
                    out_dim = getattr(module, "output_size_per_partition", orig_buf.shape[1])
                    in_dim = getattr(module, "input_size_per_partition", orig_buf.shape[0])
                    fp8_modules.append((module, orig_buf))
                    w.data = torch.empty((out_dim, in_dim), dtype=torch.bfloat16, device=orig_buf.device)

        vllm_model.load_weights(weights)

        if is_fp8 and fp8_modules:
            fp8_max = torch.finfo(torch.float8_e4m3fn).max
            for module, orig_buf in fp8_modules:
                bf16_w = module.weight.data
                scale = (bf16_w.abs().max().float() / fp8_max).clamp(min=1e-12)
                q_out_in = (bf16_w.float() / scale).clamp(-fp8_max, fp8_max).to(torch.float8_e4m3fn)
                q_t = q_out_in.t()
                if orig_buf.shape == q_t.shape:
                    orig_buf.copy_(q_t)
                    module.weight.data = orig_buf
                else:
                    module.weight.data = q_t
                ws = getattr(module, "weight_scale", None)
                if ws is not None:
                    ws.data.fill_(scale.to(ws.dtype))

    llm.apply_model(_reload)
    llm.reset_prefix_cache()
    del weights
    return time.perf_counter() - t0


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model-name", help="Original model ID when loading a cached path.")
    p.add_argument("--model", default="Qwen/Qwen3-1.7B")
    p.add_argument("--mode", choices=("baseline", "bitwise", "flashrl_fp8"), default="bitwise")
    p.add_argument("--dataset", default="openai/gsm8k")
    p.add_argument("--prompts", type=Path, default=None, help="Optional local JSON prompts file.")
    p.add_argument("--dataset-limit", type=int, default=256)
    p.add_argument("--steps", type=int, default=10)
    p.add_argument("--batch-size", type=int, default=4, help="Prompts per GRPO step.")
    p.add_argument("--group-size", type=int, default=4, help="Completions per prompt (G).")
    p.add_argument("--max-tokens", type=int, default=256)
    p.add_argument("--temperature", type=float, default=0.8)
    p.add_argument("--lr", type=float, default=2e-5)
    p.add_argument("--lora-rank", type=int, default=32)
    p.add_argument("--lora-alpha", type=int, default=64)
    sampling = p.add_mutually_exclusive_group()
    sampling.add_argument("--no-is", action="store_true", help="Use unit policy weights.")
    sampling.add_argument(
        "--tis-clip",
        type=float,
        default=2.0,
        help="FlashRL TIS ratio clip threshold (0 keeps raw importance ratios).",
    )
    p.add_argument("--format-bonus", type=float, default=0.1)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--gpu-mem-util", type=float, default=0.40)
    p.add_argument("--eval-samples", type=int, default=0, help="Held-out GSM8K test samples (0=skip).")
    p.add_argument("--save-lora", action="store_true", help="Save trained LoRA weights to out-dir/checkpoints.")
    p.add_argument("--out-dir", type=Path, default=Path("results"))
    args = p.parse_args()
    if not math.isfinite(args.tis_clip) or args.tis_clip < 0:
        p.error("--tis-clip must be finite and nonnegative")
    if args.no_is:
        args.tis_clip = 0.0
    return args


def collect_rollouts(outputs, golds, *, group_size: int, format_bonus: float):
    """Keep prompt boundaries intact when flattening rollouts for GRPO."""
    trajectories = []
    rewards: list[float] = []
    correct_count = 0
    total_gen_tokens = 0

    for i, (out, gold) in enumerate(zip(outputs, golds, strict=True)):
        if len(out.outputs) != group_size:
            raise ValueError(
                f"Prompt {i}: expected {group_size} completions, got {len(out.outputs)}"
            )
        prompt_ids = list(out.prompt_token_ids)
        for j, seq in enumerate(out.outputs):
            gen_ids = list(seq.token_ids)
            if not gen_ids:
                raise ValueError(f"Prompt {i}: empty completion at index {j}")
            total_gen_tokens += len(gen_ids)
            r = math_reward(seq.text, gold, format_bonus=format_bonus)
            if r >= 1.0:
                correct_count += 1
            rewards.append(r)
            roll_lps = [seq.logprobs[pos][tid].logprob for pos, tid in enumerate(gen_ids)]
            trajectories.append(
                {
                    "prompt_ids": prompt_ids,
                    "gen_ids": gen_ids,
                    "roll_lps": roll_lps,
                }
            )

    advantages = compute_group_advantages(rewards, group_size=group_size)
    return trajectories, rewards, advantages, correct_count, total_gen_tokens


def main() -> None:
    args = parse_args()
    provenance = begin(__file__, args)
    out_dir = args.out_dir / "runs" / provenance["run_id"]
    out_dir.mkdir(parents=True, exist_ok=False)
    applied_env = configure_env(args.mode)
    tis_clip = args.tis_clip if args.tis_clip > 0 else None

    import torch
    import torch.nn.functional as F
    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForCausalLM
    from vllm import LLM, SamplingParams

    torch.manual_seed(args.seed)
    data = load_math_dataset(args.dataset, args.prompts, args.dataset_limit, args.seed)
    provenance["train_rows_sha256"] = fingerprint(data)
    is_fp8 = args.mode == "flashrl_fp8"

    llm_kwargs = dict(
        model=args.model,
        dtype="bfloat16",
        seed=args.seed,
        gpu_memory_utilization=args.gpu_mem_util,
        enable_sleep_mode=True,
    )
    if is_fp8:
        llm_kwargs["quantization"] = "fp8"
    llm = LLM(**llm_kwargs)

    base_model = AutoModelForCausalLM.from_pretrained(
        args.model,
        dtype=torch.bfloat16,
        device_map="cuda",
    )
    provenance["model_revision"] = model_revision(args.model, base_model.config)
    use_bitwise_trainer = args.mode == "bitwise"
    if use_bitwise_trainer:
        from bitwise_flashrl.bitwise_qwen3 import BitwiseQwen3ForCausalLM

        peft_model = BitwiseQwen3ForCausalLM(
            base_model,
            lora_rank=args.lora_rank,
            lora_alpha=float(args.lora_alpha),
        )
        peft_model.gradient_checkpointing_enable()
        del base_model
        torch.cuda.empty_cache()
    else:
        base_model.gradient_checkpointing_enable()
        lora_cfg = LoraConfig(
            r=args.lora_rank,
            lora_alpha=args.lora_alpha,
            target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
            lora_dropout=0.0,
            bias="none",
        )
        peft_model = get_peft_model(base_model, lora_cfg)
    if any(p.dtype != torch.float32 for p in peft_model.parameters() if p.requires_grad):
        raise RuntimeError("Expected FP32 master parameters for LoRA")
    optimizer = torch.optim.AdamW(
        [p for p in peft_model.parameters() if p.requires_grad],
        lr=args.lr,
        weight_decay=0.01,
    )

    slug = (args.model_name or args.model).rstrip("/").split("/")[-1].lower()
    run_tag = sampling_tag(args.mode, tis_clip, args.no_is)
    log_path = out_dir / f"grpo_{slug}_{run_tag}.jsonl"
    summary_path = out_dir / f"grpo_{slug}_{run_tag}_summary.json"

    step_records: list[dict] = []
    eval_before = None
    eval_rows: list[dict[str, str]] = []
    if args.eval_samples > 0 and args.prompts is None:
        eval_rows = load_math_dataset(args.dataset, None, args.eval_samples, args.seed, split="test")
        eval_before = evaluate_heldout(llm, eval_rows, max_tokens=args.max_tokens, seed=args.seed)
        print(
            f"[eval before] mode={args.mode} acc={eval_before['accuracy']:.4f} "
            f"({eval_before['correct']}/{eval_before['num_samples']}) "
            f"boxed={eval_before['boxed_frac']:.3f} sec={eval_before['eval_sec']:.1f}s",
            flush=True,
        )

    run_t0 = time.perf_counter()

    for step in range(1, args.steps + 1):
        step_t0 = time.perf_counter()
        batch = [data[(step * args.batch_size + i) % len(data)] for i in range(args.batch_size)]
        prompts = [b["prompt"] for b in batch]
        golds = [b["answer"] for b in batch]

        sampling = SamplingParams(
            n=args.group_size,
            temperature=args.temperature,
            max_tokens=args.max_tokens,
            seed=args.seed + step,
            logprobs=1,
        )

        roll_t0 = time.perf_counter()
        outputs = llm.generate(prompts, sampling)
        rollout_sec = time.perf_counter() - roll_t0

        trajectories, rewards, advantages, correct_count, total_gen_tokens = collect_rollouts(
            outputs, golds, group_size=args.group_size, format_bonus=args.format_bonus
        )

        # Sleep vLLM to free KV cache & weights HBM during backward pass.
        llm.sleep(level=1)
        torch.cuda.empty_cache()

        train_t0 = time.perf_counter()
        peft_model.train()
        optimizer.zero_grad(set_to_none=True)

        all_roll_lps: list[float] = []
        all_train_lps: list[float] = []
        loss_accum = 0.0
        clip_frac_accum = 0.0
        n_active = 0

        for traj, adv in zip(trajectories, advantages):
            prompt_ids = traj["prompt_ids"]
            gen_ids = traj["gen_ids"]
            full_ids = torch.tensor([prompt_ids + gen_ids], dtype=torch.long, device="cuda")
            out_raw = peft_model(full_ids)
            logits = out_raw if isinstance(out_raw, torch.Tensor) else out_raw.logits[0]
            start = len(prompt_ids) - 1
            end = start + len(gen_ids)
            log_probs = F.log_softmax(logits[start:end].float(), dim=-1)
            target = torch.tensor(gen_ids, dtype=torch.long, device="cuda")
            train_lps = log_probs.gather(-1, target.unsqueeze(-1)).squeeze(-1)

            roll_t = torch.tensor(traj["roll_lps"], dtype=torch.float32, device="cuda")
            all_roll_lps.extend(traj["roll_lps"])
            all_train_lps.extend(train_lps.detach().cpu().tolist())

            if adv == 0.0:
                continue

            adv_t = torch.full_like(train_lps, float(adv))
            mask_t = torch.ones_like(train_lps)
            loss, m = grpo_tis_loss_torch(
                train_lps,
                roll_t,
                adv_t,
                mask_t,
                tis_clip=tis_clip,
                no_is=args.no_is,
            )
            (loss / max(len(trajectories), 1)).backward()
            loss_accum += m["pg_loss"]
            clip_frac_accum += m["tis_clip_frac"]
            n_active += 1

        grad_norm = float(
            torch.nn.utils.clip_grad_norm_(
                [p for p in peft_model.parameters() if p.requires_grad],
                max_norm=1.0,
            ).item()
        )
        if n_active > 0:
            optimizer.step()
        optimizer.zero_grad(set_to_none=True)
        train_sec = time.perf_counter() - train_t0

        torch.cuda.empty_cache()
        gc.collect()
        llm.wake_up()
        sync_sec = sync_lora_to_vllm(peft_model, llm, is_fp8=is_fp8)

        mismatch = compute_logprob_mismatch(all_roll_lps, all_train_lps)
        rec = {
            "step": step,
            "reward_mean": sum(rewards) / max(len(rewards), 1),
            "accuracy": correct_count / max(len(rewards), 1),
            "active_trajs": n_active,
            "total_gen_tokens": total_gen_tokens,
            "rollout_tok_per_sec": total_gen_tokens / max(rollout_sec, 1e-6),
            "rollout_sec": rollout_sec,
            "train_sec": train_sec,
            "sync_sec": sync_sec,
            "step_sec": time.perf_counter() - step_t0,
            "pg_loss": loss_accum / max(n_active, 1),
            "tis_clip_frac": clip_frac_accum / max(n_active, 1),
            "grad_norm": grad_norm,
            "mismatch": mismatch.to_dict(),
        }
        step_records.append(rec)
        with log_path.open("a") as f:
            f.write(json.dumps(rec) + "\n")
        print(
            f"[step {step}/{args.steps}] mode={args.mode} acc={rec['accuracy']:.3f} "
            f"rew={rec['reward_mean']:.3f} tok/s={rec['rollout_tok_per_sec']:.1f} "
            f"kl_k3={mismatch.kl_k3:.2e} max_diff={mismatch.max_abs_diff:.3f} "
            f"sync={sync_sec:.2f}s step={rec['step_sec']:.1f}s",
            flush=True,
        )

    eval_after = None
    if eval_rows:
        eval_after = evaluate_heldout(llm, eval_rows, max_tokens=args.max_tokens, seed=args.seed)
        print(
            f"[eval after] mode={args.mode} acc={eval_after['accuracy']:.4f} "
            f"({eval_after['correct']}/{eval_after['num_samples']}) "
            f"boxed={eval_after['boxed_frac']:.3f} sec={eval_after['eval_sec']:.1f}s",
            flush=True,
        )

    ckpt_path = None
    if args.save_lora:
        ckpt_dir = out_dir / "checkpoints"
        ckpt_dir.mkdir(parents=True, exist_ok=True)
        ckpt_file = ckpt_dir / f"lora_{slug}_{run_tag}_s{args.steps}.pt"
        lora_sd = {k: v.detach().cpu() for k, v in peft_model.named_parameters() if v.requires_grad}
        torch.save(lora_sd, ckpt_file)
        ckpt_path = str(ckpt_file)

    total_sec = time.perf_counter() - run_t0
    provenance["eval_rows_sha256"] = fingerprint(eval_rows) if eval_rows else None
    summary = {
        "provenance": provenance,
        "checkpoint_sha256": sha(ckpt_file.read_bytes()) if ckpt_path else None,
        "model": args.model,
        "requested_model": args.model_name or args.model,
        "run_tag": run_tag,
        "mode": args.mode,
        "env": applied_env,
        "tis_clip": tis_clip,
        "is_mode": "disabled" if args.no_is else ("clipped" if tis_clip else "raw"),
        "adapter_dtype": "float32",
        "steps": args.steps,
        "batch_size": args.batch_size,
        "group_size": args.group_size,
        "lora_rank": args.lora_rank,
        "total_sec": total_sec,
        "mean_rollout_tok_per_sec": sum(r["rollout_tok_per_sec"] for r in step_records) / len(step_records),
        "mean_kl_k3": sum(r["mismatch"]["kl_k3"] for r in step_records) / len(step_records),
        "max_abs_diff": max(r["mismatch"]["max_abs_diff"] for r in step_records),
        "mean_sync_sec": sum(r["sync_sec"] for r in step_records) / len(step_records),
        "mean_accuracy": sum(r["accuracy"] for r in step_records) / len(step_records),
        "eval_before": eval_before,
        "eval_after": eval_after,
        "lora_checkpoint": ckpt_path,
        "steps_log": step_records,
    }
    write_report(summary_path, summary)
    print(json.dumps({k: v for k, v in summary.items() if k != "steps_log"}, indent=2))


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Verify KL=0 bitwise match between vLLM (VLLM_BATCH_INVARIANT=1) and BitwiseQwen3ForCausalLM.

Also checks that a LoRA backward pass produces finite, non-zero gradients and that
re-syncing merged weights back into vLLM preserves KL=0 after an optimizer step.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import time

os.environ["VLLM_BATCH_INVARIANT"] = "1"
os.environ["VLLM_ENABLE_V1_MULTIPROCESSING"] = "0"

from bitwise_flashrl.bitwise_qwen3 import BitwiseQwen3ForCausalLM
from bitwise_flashrl.provenance import begin, fingerprint, model_revision, write_report
from bitwise_flashrl.metrics import compute_logprob_mismatch


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", default="Qwen/Qwen3-1.7B")
    p.add_argument("--prompts", type=Path, default=Path("prompts_math.json"))
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--max-tokens", type=int, default=256)
    p.add_argument("--lora-rank", type=int, default=32)
    p.add_argument("--lora-alpha", type=float, default=64.0)
    p.add_argument("--out", type=Path, default=None)
    return p.parse_args()


def main() -> None:
    args = parse_args()
    provenance = begin(__file__, args)
    import torch
    import torch.nn.functional as F
    from transformers import AutoModelForCausalLM
    from vllm import LLM, SamplingParams

    torch.manual_seed(args.seed)
    items = json.loads(args.prompts.read_text())
    prompts = [item["prompt"] for item in items]

    t0 = time.perf_counter()
    llm = LLM(
        model=args.model,
        dtype="bfloat16",
        seed=args.seed,
        gpu_memory_utilization=0.40,
        enable_sleep_mode=True,
    )
    sampling = SamplingParams(temperature=0.0, max_tokens=args.max_tokens, seed=args.seed, logprobs=1)
    outputs = llm.generate(prompts, sampling)

    rollout_records = []
    for out in outputs:
        seq = out.outputs[0]
        gen_ids = list(seq.token_ids)
        roll_lps = [seq.logprobs[i][tid].logprob for i, tid in enumerate(gen_ids)]
        rollout_records.append(
            {
                "prompt_ids": list(out.prompt_token_ids),
                "gen_ids": gen_ids,
                "roll_lps": roll_lps,
            }
        )

    # Also score the exact generated sequences with vLLM's own prefill pass (prompt_logprobs=1)
    # to separate (a) trainer-vs-vLLM prefill parity from (b) vLLM's internal decode-vs-prefill diff.
    prefill_sp = SamplingParams(temperature=0.0, max_tokens=1, prompt_logprobs=1)
    full_token_prompts = [
        {"prompt_token_ids": rec["prompt_ids"] + rec["gen_ids"]} for rec in rollout_records
    ]
    prefill_outs = llm.generate(full_token_prompts, prefill_sp)
    all_vllm_prefill: list[float] = []
    for rec, pout in zip(rollout_records, prefill_outs):
        p_len = len(rec["prompt_ids"])
        for offset, tid in enumerate(rec["gen_ids"]):
            all_vllm_prefill.append(pout.prompt_logprobs[p_len + offset][tid].logprob)

    llm.sleep(level=1)
    torch.cuda.empty_cache()

    hf_model = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.bfloat16, device_map="cuda")
    provenance["model_revision"] = model_revision(args.model, hf_model.config)
    trainer = BitwiseQwen3ForCausalLM(hf_model, lora_rank=args.lora_rank, lora_alpha=args.lora_alpha)
    del hf_model
    torch.cuda.empty_cache()

    # 1. Forward KL=0 verification (before any weight update)
    all_roll: list[float] = []
    all_train: list[float] = []
    prefill_roll: list[float] = []
    prefill_train: list[float] = []
    with torch.no_grad():
        for rec in rollout_records:
            p_ids, g_ids = rec["prompt_ids"], rec["gen_ids"]
            full_ids = torch.tensor(p_ids + g_ids, dtype=torch.long, device="cuda")
            logits = trainer(full_ids)
            start = len(p_ids) - 1
            end = start + len(g_ids)
            log_probs = F.log_softmax(logits[start:end].float(), dim=-1)
            target = torch.tensor(g_ids, dtype=torch.long, device="cuda")
            train_lps = log_probs.gather(-1, target.unsqueeze(-1)).squeeze(-1).cpu().tolist()
            all_roll.extend(rec["roll_lps"])
            all_train.extend(train_lps)
            prefill_roll.append(rec["roll_lps"][0])
            prefill_train.append(train_lps[0])

    step0_stats = compute_logprob_mismatch(all_roll, all_train)
    prefill_tok0_stats = compute_logprob_mismatch(prefill_roll, prefill_train)
    vllm_prefill_vs_trainer = compute_logprob_mismatch(all_vllm_prefill, all_train)
    vllm_decode_vs_prefill = compute_logprob_mismatch(all_roll, all_vllm_prefill)

    # 2. Backward pass + 1 optimizer step + sync back to vLLM + re-verify KL=0
    opt = torch.optim.AdamW([p for p in trainer.parameters() if p.requires_grad], lr=5e-4)
    opt.zero_grad(set_to_none=True)
    rec0 = rollout_records[0]
    full_ids0 = torch.tensor(rec0["prompt_ids"] + rec0["gen_ids"], dtype=torch.long, device="cuda")
    logits0 = trainer(full_ids0)
    s0 = len(rec0["prompt_ids"]) - 1
    e0 = s0 + len(rec0["gen_ids"])
    lp0 = F.log_softmax(logits0[s0:e0].float(), dim=-1)
    tgt0 = torch.tensor(rec0["gen_ids"], dtype=torch.long, device="cuda")
    loss = -lp0.gather(-1, tgt0.unsqueeze(-1)).squeeze(-1).mean()
    loss.backward()

    grad_norms = [
        float(p.grad.norm().item())
        for p in trainer.parameters()
        if p.requires_grad and p.grad is not None
    ]
    opt.step()
    opt.zero_grad(set_to_none=True)

    # Sync updated LoRA weights into vLLM and verify step-1 KL=0!
    llm.wake_up()
    merged = trainer.merged_hf_weights()
    llm.apply_model(lambda m: m.load_weights(merged))
    llm.reset_prefix_cache()
    del merged

    outputs1 = llm.generate(prompts[:2], sampling)
    roll1, train1 = [], []
    with torch.no_grad():
        for out in outputs1:
            seq = out.outputs[0]
            p_ids = list(out.prompt_token_ids)
            g_ids = list(seq.token_ids)
            roll1.extend([seq.logprobs[i][tid].logprob for i, tid in enumerate(g_ids)])
            full_ids = torch.tensor(p_ids + g_ids, dtype=torch.long, device="cuda")
            logits = trainer(full_ids)
            st = len(p_ids) - 1
            en = st + len(g_ids)
            lp = F.log_softmax(logits[st:en].float(), dim=-1)
            tgt = torch.tensor(g_ids, dtype=torch.long, device="cuda")
            train1.extend(lp.gather(-1, tgt.unsqueeze(-1)).squeeze(-1).cpu().tolist())

    step1_stats = compute_logprob_mismatch(roll1, train1)

    provenance["prompts_sha256"] = fingerprint(prompts)
    report = {
        "provenance": provenance,
        "checkpoint_sha256": None,
        "model": args.model,
        "lora_rank": args.lora_rank,
        "elapsed_sec": time.perf_counter() - t0,
        "prefill_tok0_stats": prefill_tok0_stats.to_dict(),
        "vllm_prefill_vs_trainer_all_2048": vllm_prefill_vs_trainer.to_dict(),
        "vllm_decode_vs_vllm_prefill_all_2048": vllm_decode_vs_prefill.to_dict(),
        "step0_before_update": step0_stats.to_dict(),
        "backward_check": {
            "loss": float(loss.item()),
            "num_lora_grads": len(grad_norms),
            "nonzero_lora_grads": sum(1 for g in grad_norms if g > 0.0),
            "max_lora_grad_norm": max(grad_norms) if grad_norms else 0.0,
        },
        "step1_after_lora_step_and_sync": step1_stats.to_dict(),
    }

    slug = args.model.rstrip("/").split("/")[-1].lower()
    out_path = args.out or Path("results/runs") / provenance["run_id"] / f"kl0_verify_{slug}.json"
    write_report(out_path, report)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Day-1 GPU check: measure vLLM rollout vs PyTorch trainer logprob mismatch.

Supports three modes on Qwen3-1.7B (bring-up) and Qwen3-8B (H100 target):
  - baseline:    standard vLLM BF16 rollout vs HuggingFace BF16 forward pass
  - bitwise:     VLLM_BATCH_INVARIANT=1 rollout vs PyTorch forward pass + BS1-vs-BS8 check
  - flashrl_fp8: FLASHRL_CONFIG=fp8 rollout vs HuggingFace BF16 forward pass
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import time

from bitwise_flashrl.metrics import compute_logprob_mismatch


def configure_env(mode: str) -> dict[str, str]:
    applied: dict[str, str] = {}
    if mode in ("bitwise", "bitwise_fp8"):
        applied["VLLM_BATCH_INVARIANT"] = "1"
        applied["VLLM_ENABLE_V1_MULTIPROCESSING"] = "0"
    for k, v in applied.items():
        os.environ[k] = v
    return applied


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--model",
        default="Qwen/Qwen3-1.7B",
        help="HF model ID (bring-up: Qwen/Qwen3-1.7B, target: Qwen/Qwen3-8B).",
    )
    parser.add_argument(
        "--mode",
        choices=("baseline", "bitwise", "flashrl_fp8", "bitwise_fp8"),
        default="baseline",
    )
    parser.add_argument(
        "--prompts",
        type=Path,
        default=Path("prompts_math.json"),
    )
    parser.add_argument("--max-tokens", type=int, default=256)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--lora-rank", type=int, default=32)
    parser.add_argument("--lora-alpha", type=int, default=64)
    parser.add_argument(
        "--attach-lora",
        action="store_true",
        help="Attach zero-init PEFT LoRA adapter on the trainer side to verify merged parity.",
    )
    parser.add_argument(
        "--check-batch-invariance",
        action="store_true",
        help="Also compare vLLM logprobs for prompt[0] at batch size 1 vs full batch.",
    )
    parser.add_argument(
        "--enforce-eager",
        action="store_true",
        help="Disable CUDA graphs in vLLM.",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=None,
        help="Output JSON path (default: results/logprob_diff_<mode>.json).",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    applied_env = configure_env(args.mode)

    # Import GPU packages after env vars are set so vLLM picks them up.
    import torch
    import torch.nn.functional as F
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from vllm import LLM, SamplingParams

    items = json.loads(args.prompts.read_text())
    prompts = [item["prompt"] for item in items]

    t0 = time.perf_counter()
    llm_kwargs = dict(
        model=args.model,
        dtype="bfloat16",
        seed=args.seed,
        gpu_memory_utilization=0.45,
        enforce_eager=args.enforce_eager,
    )
    if args.mode in ("flashrl_fp8", "bitwise_fp8"):
        llm_kwargs["quantization"] = "fp8"
    llm = LLM(**llm_kwargs)
    sampling = SamplingParams(
        temperature=args.temperature,
        max_tokens=args.max_tokens,
        seed=args.seed,
        logprobs=1,
    )

    gen_t0 = time.perf_counter()
    outputs = llm.generate(prompts, sampling)
    gen_elapsed = time.perf_counter() - gen_t0

    batch_inv_stats = None
    if args.check_batch_invariance:
        single_out = llm.generate([prompts[0]], sampling)[0].outputs[0]
        batch_out = outputs[0].outputs[0]
        n_common = min(len(single_out.token_ids), len(batch_out.token_ids))
        lp_bs1 = [single_out.logprobs[i][single_out.token_ids[i]].logprob for i in range(n_common)]
        lp_bsn = [batch_out.logprobs[i][batch_out.token_ids[i]].logprob for i in range(n_common)]
        batch_inv_stats = {
            "tokens_match_exact": list(single_out.token_ids) == list(batch_out.token_ids),
            **compute_logprob_mismatch(lp_bs1, lp_bsn).to_dict(),
        }

    rollout_records = []
    total_gen_tokens = 0
    for out in outputs:
        seq = out.outputs[0]
        token_ids = list(seq.token_ids)
        total_gen_tokens += len(token_ids)
        rollout_lps = [seq.logprobs[i][tid].logprob for i, tid in enumerate(token_ids)]
        rollout_records.append(
            {
                "prompt_token_ids": list(out.prompt_token_ids),
                "gen_token_ids": token_ids,
                "rollout_logprobs": rollout_lps,
            }
        )

    # Free vLLM engine before loading trainer model on single GPU.
    del llm
    torch.cuda.empty_cache()

    tokenizer = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(
        args.model,
        dtype=torch.bfloat16,
        device_map="cuda",
    )
    if args.attach_lora:
        from peft import LoraConfig, get_peft_model

        lora_cfg = LoraConfig(
            r=args.lora_rank,
            lora_alpha=args.lora_alpha,
            target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
            lora_dropout=0.0,
            bias="none",
        )
        model = get_peft_model(model, lora_cfg)
        model = model.merge_and_unload()

    model.eval()
    all_rollout_lps: list[float] = []
    all_train_lps: list[float] = []

    with torch.no_grad():
        for rec in rollout_records:
            prompt_ids = rec["prompt_token_ids"]
            gen_ids = rec["gen_token_ids"]
            if not gen_ids:
                continue
            full_ids = torch.tensor([prompt_ids + gen_ids], dtype=torch.long, device="cuda")
            logits = model(full_ids).logits[0]  # (seq_len, vocab)
            start = len(prompt_ids) - 1
            end = start + len(gen_ids)
            log_probs = F.log_softmax(logits[start:end].float(), dim=-1)
            target = torch.tensor(gen_ids, dtype=torch.long, device="cuda")
            train_lps = log_probs.gather(-1, target.unsqueeze(-1)).squeeze(-1).cpu().tolist()
            all_rollout_lps.extend(rec["rollout_logprobs"])
            all_train_lps.extend(train_lps)

    mismatch = compute_logprob_mismatch(all_rollout_lps, all_train_lps)
    report = {
        "model": args.model,
        "mode": args.mode,
        "env": applied_env,
        "attach_lora": args.attach_lora,
        "lora_rank": args.lora_rank if args.attach_lora else None,
        "num_prompts": len(prompts),
        "total_gen_tokens": total_gen_tokens,
        "rollout_tok_per_sec": total_gen_tokens / max(gen_elapsed, 1e-6),
        "elapsed_sec": time.perf_counter() - t0,
        "train_inference_mismatch": mismatch.to_dict(),
        "vllm_batch_invariance": batch_inv_stats,
        "tokenizer_vocab_size": len(tokenizer),
    }

    out_path = args.out or Path("results") / f"logprob_diff_{args.mode}.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()

# bitwise-flashrl

Single-H100 LoRA GRPO benchmark comparing exact bitwise parity (`KL = 0.0`) against FP8 quantized rollouts with Token-level Importance Sampling (TIS) clipping on Qwen3.

**On Qwen3-8B (40 GRPO steps on GSM8K, `max_tokens=1024`, 1x H100, LoRA r=32), `BitwiseQwen3ForCausalLM` held `KL = 0.0` and `max|Δlogp| = 0.0` across all 647,771 generated tokens with 49 ms live weight sync, while FP8 rollouts ran 1.56x faster (3159 vs 2021 tok/s) and matched Bitwise's 0.10 max gradient norm once `tis_clip=2.0` was enabled.** Removing TIS clipping on FP8 spiked max gradient norm 2.5x to 0.25 and dropped steps 31-40 accuracy from 78% to 72%.

![Qwen3-8B 40-step GRPO curves](results/grpo_qwen3_8b_s40_t1024.png)

## Main results (Qwen3-8B, 40 steps, 1024 tokens)

All three runs used the same seed (42), GSM8K train split, LoRA rank 32 (alpha 64), `lr=2e-5`, batch size 4 prompts x 4 completions (640 trajectories per mode), and one NVIDIA H100 80 GB on Modal (`vllm 0.36.0`).

| Mode | Rollout tok/s (rollout time) | Live sync | Mean `kl_k3` (`max\|Δlogp\|`) | Max grad norm | Acc (s1-10 -> s31-40) | Mean acc |
|---|---|---|---|---|---|---|
| Bitwise KL=0 (`VLLM_BATCH_INVARIANT=1` + `BitwiseQwen3ForCausalLM`) | 2021.4 (320.4s) | 0.049s | `0.0` (`0.0`) | 0.10 | 59% -> 76% | 68.1% |
| FlashRL FP8 + TIS (`quantization="fp8"`, `tis_clip=2.0`) | 3159.1 (204.1s, 1.56x) | 0.235s | `3.37e-3` (`7.13`) | 0.10 | 55% -> 78% | 62.8% |
| FlashRL FP8 no-TIS (`quantization="fp8"`, `tis_clip=None`) | 3179.9 (205.2s, 1.57x) | 0.199s | `3.14e-3` (`7.13`) | 0.25 | 53% -> 72% | 63.9% |

In a shorter 20-step, 512-token run that also included unaligned baseline BF16 (`results/grpo_qwen3-8b_*_summary.json`), baseline BF16 ran at 2248 tok/s (`kl_k3=5.50e-4`, 38% -> 70% acc) and `VLLM_BATCH_INVARIANT=1` ran at 2101 tok/s (a 6.5% rollout tax at batch 16).

## Held-out GSM8K test eval (200 samples, greedy)

Running the same 40-step Qwen3-8B LoRA GRPO setup with `--eval-samples 200 --save-lora` evaluates the first 200 problems of `openai/gsm8k` (`test` split, `temperature=0.0`, `max_tokens=1024`) before step 1 and after step 40.

| Mode (`Qwen3-8B`, 40 steps) | Base test acc | Post-GRPO test acc | Gain | Eval tok/s (200 prompts) | Train `kl_k3` |
|---|---|---|---|---|---|
| Bitwise KL=0 (BF16) | 51.0% (102/200) | 80.0% (160/200) | +29.0 pt | 7128 (28.2s) | `0.0` |
| FlashRL FP8 + TIS (`tis_clip=2.0`) | 45.0% (90/200) | 76.0% (152/200) | +31.0 pt | 12839 (15.9s, 1.77x) | `3.82e-3` |
| FlashRL FP8 no-TIS (`tis_clip=None`) | 45.0% (90/200) | 73.0% (146/200) | +28.0 pt | 12816 (16.0s, 1.76x) | `3.63e-3` |

Bitwise KL=0 reached the highest held-out test accuracy (80.0%). On FP8, online per-tensor quantization started 6 points below BF16 (45.0% vs 51.0%), and adding `tis_clip=2.0` gained 3.0 points over unclipped FP8 (76.0% vs 73.0%) while keeping 1.53x faster training rollouts and 1.77x faster batched eval.

### Fair BF16-bitwise checkpoint eval (200 GSM8K test samples)

Re-evaluating all three saved 40-step LoRA checkpoints under the same `bf16_bitwise` vLLM engine (`results/eval_bf16_fair_qwen3-8b.json`, `modal_eval_bf16.py`) removes FP8 eval quantization noise:

| Checkpoint (`Qwen3-8B`, 40 steps) | Fair BF16 test acc | Gain vs base | Boxed % | Eval tok/s |
|---|---|---|---|---|
| Base BF16 (no LoRA) | 51.0% (102/200) | 0.0 pt | 52.0% | 10780 |
| Bitwise KL=0 LoRA | 80.0% (160/200) | +29.0 pt | 84.0% | 10685 |
| FlashRL FP8 + TIS LoRA | 74.5% (149/200) | +23.5 pt | 84.0% | 10705 |
| FlashRL FP8 no-TIS LoRA | 79.0% (158/200) | +28.0 pt | 87.0% | 10757 |

## How KL = 0 works

Turning on `VLLM_BATCH_INVARIANT=1` alone makes vLLM batch-invariant (BS=1 vs BS=8 hits `0.0` logprob diff on Qwen3-1.7B and Qwen3-8B), yet a stock HuggingFace PyTorch trainer still diverges by `kl_k3=1.58e-4` to `2.35e-4` because HF calls different kernels and layer layouts.

`src/bitwise_flashrl/bitwise_qwen3.py` wraps vLLM's forward ops inside differentiable PyTorch `autograd.Function` blocks so the forward pass matches vLLM bit-for-bit while backward passes compute gradients for LoRA adapters. Five alignments closed the gap from `0.281` max logprob diff down to `0.0` across all 36 layers of Qwen3-8B:

1. `rms_norm_batch_invariant` from `vllm.model_executor.determinism.batch_invariant` for layer norms and Qwen3 Q/K norms.
2. Fused `[W_q; W_k; W_v]` and `[W_gate; W_up]` linear projections with LoRA merged algebraically inside autograd (`W_eff = W_base + (alpha / r) * (B @ A)`), so training and rollout multiply by the exact same BF16 tensor.
3. `vllm._custom_ops.rotary_embedding` with vLLM's exact `cos_sin_cache` layout.
4. `torch.ops._C.silu_and_mul` for the SwiGLU MLP activation.
5. Paged `vllm.vllm_flash_attn.flash_attn_varlen_func` with `block_size=16`, `num_splits=1`, and `fa_version=3` on Hopper.

| Verification (`VLLM_BATCH_INVARIANT=1`, H100) | Step 0 exact (2048 tok) | Step 0 `max\|Δlogp\|` (`kl_k3`) | Post-LoRA-step + sync exact (512 tok) | Post-sync `kl_k3` |
|---|---|---|---|---|
| Qwen3-1.7B + stock HF | 30.8% | `0.1707` (`1.58e-4`) | n/a | n/a |
| Qwen3-1.7B + `BitwiseQwen3ForCausalLM` | 100.0% | `0.0` (`0.0`) | 100.0% (`IS=1.0000000`) | `0.0` |
| Qwen3-8B + stock HF | 53.7% | `0.2810` (`2.35e-4`) | n/a | n/a |
| Qwen3-8B + `BitwiseQwen3ForCausalLM` | 100.0% | `0.0` (`0.0`) | 100.0% (`IS=1.0000000`) | `0.0` |

## In-place FP8 weight sync

The upstream `flash-llm-rl` PyPI package failed on `vllm 0.36.0` because `vllm.envs.VLLM_USE_V1` was removed and `vllm.v1.sample.sampler` moved. Instead of pinning an older vLLM release that lacks `VLLM_BATCH_INVARIANT=1`, `scripts/train_grpo_lora.py` uses vLLM's native `quantization="fp8"` rollout engine on the same `vllm 0.36.0` build.

Reloading merged BF16 LoRA weights into vLLM's online FP8 layers broke Inductor stride guards on step 2 because vLLM transposes FP8 weights to `(in, out)` with stride `(1, in)` after initial load. `sync_lora_to_vllm` fixes this by loading the merged BF16 weights into temporary `(out, in)` storage, quantizing per-tensor back to `float8_e4m3fn`, transposing, and copying in-place into vLLM's original weight and `weight_scale` GPU buffers. Live FP8 re-quantization takes 0.20s per step on Qwen3-8B without invalidating CUDA graphs.

## Static mismatch checks (8 math prompts, 2048 tokens)

| Model + Mode | Rollout tok/s | BS=1 vs BS=8 exact (`kl_k3`) | vLLM vs stock HF `max\|Δlogp\|` (`kl_k3`) | vLLM vs HF IS range |
|---|---|---|---|---|
| Qwen3-1.7B baseline BF16 | 2822.9 (1.00x) | 28.5% (`9.21e-3`) | `0.1710` (`1.59e-4`) | 0.843-1.117 |
| Qwen3-1.7B bitwise BF16 | 1263.1 (0.45x) | 100.0% (`0.0`) | `0.1707` (`1.58e-4`) | 0.843-1.127 |
| Qwen3-1.7B FP8 rollout | 3613.5 (1.28x) | 16.0% (`2.43e-2`) | `1.6628` (`3.23e-3`) | 0.190-1.867 |
| Qwen3-8B baseline BF16 | 1173.5 (1.00x) | 37.1% (`8.37e-3`) | `0.2042` (`1.97e-4`) | 0.815-1.148 |
| Qwen3-8B bitwise BF16 | 857.4 (0.73x) | 100.0% (`0.0`) | `0.2810` (`2.35e-4`) | 0.755-1.172 |
| Qwen3-8B FP8 rollout | 1703.5 (1.45x) | 53.1% (`2.15e-3`) | `1.7088` (`2.36e-3`) | 0.181-1.555 |
| Qwen3-8B bitwise FP8 rollout | 1172.0 (1.00x) | 100.0% (`0.0`) | `1.5234` (`2.05e-3`) | 0.218-1.485 |

Even at `temperature=0.0`, baseline vLLM and FP8 vLLM changed generated tokens when batch size moved from 1 to 8. `VLLM_BATCH_INVARIANT=1` kept 100% token and logprob identity on both 1.7B and 8B.

## Reproducing

Run local CPU unit tests (reward extraction, GRPO group advantages, TIS clipping, LoRA delta merge):

```bash
uv run --extra dev pytest
```

Run the static logprob-diff checks, `KL = 0` verification, and 40-step GRPO runs on Modal H100 (pinned via `.modal-profile`):

```bash
# Static 3-way mismatch check
modal-pick run modal_app.py --model Qwen/Qwen3-8B --mode baseline
modal-pick run modal_app.py --model Qwen/Qwen3-8B --mode bitwise
modal-pick run modal_app.py --model Qwen/Qwen3-8B --mode flashrl_fp8

# Bitwise KL=0 forward + LoRA backward + post-sync verification
modal-pick run modal_kl0.py --model Qwen/Qwen3-8B

# 40-step 1024-token LoRA GRPO comparison on GSM8K
modal-pick run modal_grpo.py --model Qwen/Qwen3-8B --mode bitwise --steps 40 --max-tokens 1024 --tis-clip 0
modal-pick run modal_grpo.py --model Qwen/Qwen3-8B --mode flashrl_fp8 --steps 40 --max-tokens 1024 --tis-clip 2.0
modal-pick run modal_grpo.py --model Qwen/Qwen3-8B --mode flashrl_fp8 --steps 40 --max-tokens 1024 --tis-clip 0

# Regenerate the 3-panel plot from saved JSON summaries
python scripts/plot_results.py
```

## Repo layout

- `src/bitwise_flashrl/bitwise_qwen3.py` holds the differentiable `BitwiseQwen3ForCausalLM` trainer and autograd wrappers for vLLM's batch-invariant ops.
- `src/bitwise_flashrl/grpo.py` implements math reward extraction, group-relative advantages, and stop-gradient TIS loss.
- `src/bitwise_flashrl/metrics.py` computes exact match fraction, `kl_k1`, Schulman `kl_k3`, and IS ratio bounds.
- `scripts/train_grpo_lora.py` runs the single-H100 sleep/wake LoRA GRPO loop with live BF16 and in-place FP8 weight sync.
- `scripts/verify_bitwise_kl0.py` verifies `KL = 0` before and after a LoRA optimizer step and weight reload.
- `scripts/check_logprob_diff.py` runs the static vLLM vs HF mismatch and BS=1 vs BS=8 batch-invariance checks.
- `scripts/plot_results.py` generates `results/grpo_qwen3_8b_s40_t1024.png` from the saved JSON summaries.

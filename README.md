# bitwise-flashrl

> The tables and plots below predate FP32 master weights in the bitwise trainer. Historical `_notis` runs used raw importance ratios with a numerical log ratio bound of 20. Use `--tis-clip 0` for that mode, a positive cap for clipped ratios, or `--no-is` for unit weights. No historical score measures the unit weight mode. [PR #6](https://github.com/Bl4ckd09/bitwise-flashrl/pull/6) reports a one-step `KL = 0` recheck on 27 December 2026 with vLLM 0.36.0. The repository contains no run manifest linking that result to the FP32 code.

Single-H100 LoRA GRPO benchmark comparing exact bitwise parity (`KL = 0.0`) against FP8 quantized rollouts with Token-level Importance Sampling (TIS) clipping on Qwen3.

**On Qwen3-8B (40 GRPO steps on GSM8K, `max_tokens=1024`, 1x H100, LoRA r=32), `BitwiseQwen3ForCausalLM` held `KL = 0.0` and `max|Δlogp| = 0.0` across all 647,771 generated tokens with 49 ms live weight sync, while FP8 rollouts ran 1.56x faster (3159 vs 2021 tok/s) and matched Bitwise's 0.10 max gradient norm once `tis_clip=2.0` was enabled.** Turning clipping off on FP8 raised the max gradient norm 2.5x to 0.25 in this run. It did not change accuracy reliably. Across 3 seeds, mean held-out accuracy was 69.0% with clipping and 69.3% without it.

![Qwen3-8B 40-step GRPO curves](results/grpo_qwen3_8b_s40_t1024.png)

## Main results (Qwen3-8B, 40 steps, 1024 tokens)

All three runs used the same seed (42), GSM8K train split, LoRA rank 32 (alpha 64), `lr=2e-5`, batch size 4 prompts x 4 completions (640 trajectories per mode), and one NVIDIA H100 80 GB on Modal (`vllm 0.36.0`).

| Mode | Rollout tok/s (rollout time) | Live sync | Mean `kl_k3` (`max\|Δlogp\|`) | Max grad norm | Acc (s1-10 -> s31-40) | Mean acc |
|---|---|---|---|---|---|---|
| Bitwise KL=0 (`VLLM_BATCH_INVARIANT=1` + `BitwiseQwen3ForCausalLM`) | 2021.4 (320.4s) | 0.049s | `0.0` (`0.0`) | 0.10 | 59% -> 76% | 68.1% |
| FlashRL FP8 + TIS (`quantization="fp8"`, `tis_clip=2.0`) | 3159.1 (204.1s, 1.56x) | 0.235s | `3.37e-3` (`7.13`) | 0.10 | 55% -> 78% | 62.8% |
| FlashRL FP8 raw IS (`quantization="fp8"`, `tis_clip=None`) | 3179.9 (205.2s, 1.57x) | 0.199s | `3.14e-3` (`7.13`) | 0.25 | 53% -> 72% | 63.9% |

In a shorter 20-step, 512-token run that also included unaligned baseline BF16 (raw logs not in this repo), baseline BF16 ran at 2248 tok/s (`kl_k3=5.50e-4`, 38% -> 70% acc) and `VLLM_BATCH_INVARIANT=1` ran at 2101 tok/s (a 6.5% rollout tax at batch 16).

## Held-out GSM8K test eval (3 seeds, 200 samples, greedy)

Running the same 40-step Qwen3-8B LoRA GRPO setup with `--eval-samples 200` across seeds 42, 43, and 44 evaluates the first 200 problems of `openai/gsm8k` (`test` split, `temperature=0.0`, `max_tokens=1024`) before step 1 and after step 40.

| Mode (`Qwen3-8B`, 40 steps, 3 seeds) | Base test acc | Seeds (42 / 43 / 44) | Mean post-GRPO acc | Mean rollout tok/s | Mean train `kl_k3` (`max\|Δlogp\|`) |
|---|---|---|---|---|---|
| Baseline BF16 | 47.7% (47 / 50 / 46) | 78.0 / 77.5 / 75.0 | 76.8% +/- 1.3% | 2349 (1.00x) | `5.28e-4` (`7.83`) |
| Bitwise KL=0 (BF16) | 51.0% (51 / 51 / 51) | 80.0 / 77.5 / 71.5 | 76.3% +/- 3.6% | 2025 (0.86x) | `0.0` (`0.0`) |
| FlashRL FP8 + TIS (`tis_clip=2.0`) | 45.0% (45 / 45 / 45) | 76.0 / 59.0 / 72.0 | 69.0% +/- 7.3% | 3375 (1.44x) | `3.74e-3` (`17.82`) |
| FlashRL FP8 raw IS (`tis_clip=None`) | 45.0% (45 / 45 / 45) | 73.0 / 68.5 / 66.5 | 69.3% +/- 2.7% | 3342 (1.42x) | `3.69e-3` (`28.69`) |

Across the three runs, Bitwise recorded zero KL over 1,916,556 generated tokens. Its mean accuracy was 76.3% versus 76.8% for baseline BF16, at 14% lower rollout throughput. Clipped FP8 led raw IS by 3 points on seed 42 but trailed by 0.3 points on average. The common BF16 evaluation below covers seed 42 only.

## Fair BF16 eval of saved LoRA checkpoints (seed 42, GSM8K test n=200)

Merging each seed-42 LoRA checkpoint into the same BF16 Qwen3-8B weights and evaluating on the same BF16 `VLLM_BATCH_INVARIANT=1` engine (`scripts/eval_checkpoints_bf16.py`) isolates training quality from serving precision.

| Seed-42 checkpoint | Native-precision eval | Fair BF16 eval | Delta vs base BF16 (`51.0%`) |
|---|---|---|---|
| Base Qwen3-8B (no LoRA) | 51.0% (102/200) | 51.0% (102/200) | 0.0 pt |
| Bitwise KL=0 LoRA | 80.0% (160/200) | 80.0% (160/200) | +29.0 pt |
| FlashRL FP8 + TIS LoRA | 76.0% (152/200) | 74.5% (149/200) | +23.5 pt |
| FlashRL FP8 raw IS LoRA | 73.0% (146/200) | 79.0% (158/200) | +28.0 pt |

On seed 42, evaluating the raw IS checkpoint in BF16 raised accuracy from 73.0% to 79.0%. In the same seed's training runs with held-out evaluation, raw IS rollouts averaged 3,149 tokens/s versus 2,063 for Bitwise (1.53x). The 1.44x figure in the three-seed table compares clipped FP8 with baseline BF16. These ratios measure rollout throughput only.

## Long-CoT MATH-500 benchmark (40 steps, 2048 tokens)

Training on the first 350 problems of `HuggingFaceH4/MATH-500` with `max_tokens=2048` and evaluating greedily on 100 held-out MATH-500 problems stretches rollout length to ~1.25M tokens per run.

| Mode (`Qwen3-8B`, MATH-500, 40 steps, 2048 tok) | Rollout tok/s | 40-step wall time | Mean train `kl_k3` (`max\|Δlogp\|`) | MATH-500 test (n=100) |
|---|---|---|---|---|
| Bitwise KL=0 (BF16) | 1857.9 (1.00x) | 1222.7s | `0.0` (`0.0`) | 61% -> 68% (+7 pt) |
| FlashRL FP8 + TIS (`tis_clip=2.0`) | 3460.3 (1.86x) | 598.9s (2.04x) | `1.78e-3` (`9.74`) | 51% -> 63% (+12 pt) |
| FlashRL FP8 raw IS (`tis_clip=None`) | 2804.5 (1.51x) | 848.8s (1.44x) | `1.74e-3` (`4.09`) | 51% -> 68% (+17 pt) |

At 2048-token CoT, FP8 + TIS reached 2.04x faster end-to-end training wall time (599s vs 1223s), while Bitwise KL=0 kept `0.0` logprob mismatch on every token across all 40 steps.

## 100-step FP8 stress test (GSM8K, 1024 tokens)

Extending `FlashRL FP8 + TIS` vs `FlashRL FP8 raw IS` to 100 GRPO steps (~1.6M generated tokens per run, `lr=2e-5`, `max_grad_norm=1.0`, seed 42) tests whether unclipped FP8 collapses on dense Qwen3-8B LoRA.

| 100-step mode (`Qwen3-8B`, 1024 tok) | FP8 test (n=200) | Fair BF16 test (n=200) | `kl_k3` (s1-20 -> s81-100) | `max\|Δlogp\|` | Max grad norm | Wall time |
|---|---|---|---|---|---|---|
| FlashRL FP8 + TIS (`tis_clip=2.0`) | 45.0% -> 85.5% (171/200) | 84.5% (169/200) | `3.89e-3 -> 3.09e-3` (-21%) | `8.17` | 0.17 | 22.4 min |
| FlashRL FP8 raw IS (`tis_clip=None`) | 45.0% -> 89.0% (178/200) | 89.5% (179/200) | `4.11e-3 -> 5.78e-3` (+41%) | `11.49` | 0.25 | 29.3 min |

Unclipped FP8 drifted to 1.87x higher late-stage KL (`5.78e-3` vs `3.09e-3`) and higher gradient spikes (0.25 vs 0.17), yet did not collapse within 100 steps on dense 8B LoRA and reached 89.5% when evaluated in BF16.

### Fair BF16-bitwise checkpoint eval (200 GSM8K test samples)

Re-evaluating all three saved 40-step LoRA checkpoints under the same `bf16_bitwise` vLLM engine (`modal_eval_bf16.py`, raw output not in this repo) removes FP8 eval quantization noise:

| Checkpoint (`Qwen3-8B`, 40 steps) | Fair BF16 test acc | Gain vs base | Boxed % | Eval tok/s |
|---|---|---|---|---|
| Base BF16 (no LoRA) | 51.0% (102/200) | 0.0 pt | 52.0% | 10780 |
| Bitwise KL=0 LoRA | 80.0% (160/200) | +29.0 pt | 84.0% | 10685 |
| FlashRL FP8 + TIS LoRA | 74.5% (149/200) | +23.5 pt | 84.0% | 10705 |
| FlashRL FP8 raw IS LoRA | 79.0% (158/200) | +28.0 pt | 87.0% | 10757 |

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

Even at `temperature=0.0`, baseline vLLM and FP8 vLLM changed generated tokens when batch size moved from 1 to 8. `VLLM_BATCH_INVARIANT=1` kept 100% token and logprob identity on both 1.7B and 8B, including the bitwise FP8 hybrid (1172 tok/s, matching baseline BF16 speed while cutting FP8 `kl_k3` by 13%).

## Reproducing

Run local CPU unit tests (reward extraction, GRPO group advantages, TIS clipping, LoRA delta merge):

```bash
uv run --extra dev pytest
```

The sampling and FP32 update tests require PyTorch. Check the skip count before reporting a full pass.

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

### Linking a new training run to BF16 evaluation

Run from a clean Git checkout. Add `--save-lora` to a GRPO run to keep its adapter. Each launch saves a local report under `results/runs/<run-id>/`. To evaluate that adapter on the same Modal volume, replace `RUN_ID` below with the training directory name.

```bash
modal-pick run modal_eval_bf16.py --model Qwen/Qwen3-8B --training-run RUN_ID
```

The worker checks the uploaded Python sources against the launch manifest. Reports include the Git commit, parsed arguments, seed, package versions and input hashes. Keep the local training report. Linked evaluation compares it with the remote summary and checks the base model revision and adapter digest before loading the adapter. Without a run ID the evaluator reads legacy checkpoints and marks their training source as unverified. KL checks perform one update in memory and save no adapter.

These hashes detect mismatches. They cannot authenticate the person or machine that wrote a report. The plot script reads the original historical filenames.

## Repo layout

- `src/bitwise_flashrl/bitwise_qwen3.py` holds the differentiable `BitwiseQwen3ForCausalLM` trainer and autograd wrappers for vLLM's batch-invariant ops.
- `src/bitwise_flashrl/grpo.py` implements math reward extraction, group-relative advantages, and stop-gradient TIS loss.
- `src/bitwise_flashrl/metrics.py` computes exact match fraction, `kl_k1`, Schulman `kl_k3`, and IS ratio bounds.
- `scripts/train_grpo_lora.py` runs the single-H100 sleep/wake LoRA GRPO loop with live BF16 and in-place FP8 weight sync.
- `scripts/verify_bitwise_kl0.py` verifies `KL = 0` before and after a LoRA optimizer step and weight reload.
- `scripts/check_logprob_diff.py` runs the static vLLM vs HF mismatch and BS=1 vs BS=8 batch-invariance checks.
- `scripts/plot_results.py` generates `results/grpo_qwen3_8b_s40_t1024.png` from the saved JSON summaries.

## License

The original benchmark code is [MIT licensed](LICENSE). Upstream projects and datasets retain their own licenses. The trainer uses [vLLM](https://github.com/vllm-project/vllm) (Apache 2.0) and the comparison follows [FlashRL](https://github.com/yaof20/Flash-RL) (MIT). The experiments use [Qwen3](https://huggingface.co/Qwen/Qwen3-8B), [GSM8K](https://huggingface.co/datasets/openai/gsm8k), and [MATH-500](https://huggingface.co/datasets/HuggingFaceH4/MATH-500).

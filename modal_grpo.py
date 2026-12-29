"""Modal H100 runner for single-GPU LoRA GRPO (Baseline, Bitwise, FlashRL FP8 + TIS).

Pinned to `nvidiahackathon` (test-for-sun-2) via `.modal-profile`.
Run with:
  modal-pick run modal_grpo.py --model Qwen/Qwen3-1.7B --mode bitwise --steps 3
"""

from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess

import modal

ROOT = Path(__file__).resolve().parent
WEIGHTS_VOL = modal.Volume.from_name("spec-decoding", create_if_missing=True)
RESULTS_VOL = modal.Volume.from_name("bitwise-flashrl", create_if_missing=True)

CACHED_MODELS = {
    "Qwen/Qwen3-1.7B": "/weights/hf/Qwen3-1.7B/70d244cc86ccca08cf5af4e1e306ecf908b1ad5e",
    "Qwen/Qwen3-8B": "/weights/hf/Qwen3-8B/b968826d9c46dd6066d109eabc6255188de91218",
}

image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("git")
    .pip_install(
        "vllm>=0.8.5",
        "transformers>=4.51.0",
        "peft>=0.15.0",
        "accelerate>=1.6.0",
        "huggingface-hub>=0.30.0",
        "flash-llm-rl",
    )
    .pip_install("datasets>=3.0.0")
    .env({"HF_HOME": "/weights/hf_cache", "PYTHONPATH": "/app/src"})
    .add_local_dir(ROOT / "src", "/app/src")
    .add_local_file(ROOT / "scripts/train_grpo_lora.py", "/app/scripts/train_grpo_lora.py")
    .add_local_file(ROOT / "prompts_math.json", "/app/prompts_math.json")
)

app = modal.App("bitwise-flashrl-grpo")


@app.function(
    image=image,
    gpu="H100",
    volumes={"/weights": WEIGHTS_VOL, "/results": RESULTS_VOL},
    timeout=3600,
    retries=0,
)
def run_grpo(
    source: dict,
    model: str = "Qwen/Qwen3-1.7B",
    mode: str = "bitwise",
    dataset: str = "openai/gsm8k",
    steps: int = 3,
    batch_size: int = 4,
    group_size: int = 4,
    max_tokens: int = 256,
    tis_clip: float | None = None,
    no_is: bool = False,
    lora_rank: int = 32,
    seed: int = 42,
    eval_samples: int = 0,
    save_lora: bool = False,
    use_local_prompts: bool = False,
) -> dict:
    resolved_model = model
    cached = CACHED_MODELS.get(model)
    if cached and Path(cached).is_dir():
        resolved_model = cached

    slug = model.split("/")[-1].lower()
    out_dir = Path("/results/grpo")
    cmd = [
        "python",
        "/app/scripts/train_grpo_lora.py",
        "--model",
        resolved_model,
        "--model-name",
        model,
        "--mode",
        mode,
        "--dataset",
        dataset,
        "--steps",
        str(steps),
        "--batch-size",
        str(batch_size),
        "--group-size",
        str(group_size),
        "--max-tokens",
        str(max_tokens),
        "--lora-rank",
        str(lora_rank),
        "--seed",
        str(seed),
        "--eval-samples",
        str(eval_samples),
        "--out-dir",
        str(out_dir),
    ]
    from bitwise_flashrl.grpo import sampling_tag

    if no_is:
        cmd.append("--no-is")
    if tis_clip is not None:
        cmd.extend(["--tis-clip", str(tis_clip)])
    if save_lora:
        cmd.append("--save-lora")
    if use_local_prompts:
        cmd.extend(["--prompts", "/app/prompts_math.json"])

    env = dict(os.environ, FLASHRL_SOURCE=json.dumps(source))
    env["PYTHONPATH"] = "/app/src"
    subprocess.run(cmd, check=True, env=env)
    RESULTS_VOL.commit()

    run_tag = sampling_tag(mode, 2.0 if tis_clip is None else tis_clip, no_is)
    summary_path = out_dir / "runs" / source["run_id"] / f"grpo_{slug}_{run_tag}_summary.json"
    report = json.loads(summary_path.read_text())
    report["requested_model"] = model
    report["run_tag"] = run_tag
    return report


@app.local_entrypoint()
def main(
    model: str = "Qwen/Qwen3-1.7B",
    mode: str = "bitwise",
    dataset: str = "openai/gsm8k",
    steps: int = 3,
    batch_size: int = 4,
    group_size: int = 4,
    max_tokens: int = 256,
    tis_clip: float | None = None,
    no_is: bool = False,
    lora_rank: int = 32,
    seed: int = 42,
    eval_samples: int = 0,
    save_lora: bool = False,
    use_local_prompts: bool = False,
) -> None:
    import math
    if tis_clip is not None and (no_is or not math.isfinite(tis_clip) or tis_clip < 0):
        raise ValueError("Choose --no-is or a finite, nonnegative --tis-clip")
    from src.bitwise_flashrl.provenance import launch, save_local

    source = launch(ROOT, "train_grpo_lora.py", Path(__file__).name)
    report = run_grpo.remote(
        source=source,
        model=model,
        mode=mode,
        dataset=dataset,
        steps=steps,
        batch_size=batch_size,
        group_size=group_size,
        max_tokens=max_tokens,
        tis_clip=tis_clip,
        no_is=no_is,
        lora_rank=lora_rank,
        seed=seed,
        eval_samples=eval_samples,
        save_lora=save_lora,
        use_local_prompts=use_local_prompts,
    )
    slug = model.split("/")[-1].lower()
    run_tag = report["run_tag"]
    ds_tag = f"_{dataset.split('/')[-1].lower()}" if dataset != "openai/gsm8k" else ""
    seed_tag = f"_seed{seed}" if seed != 42 else ""
    eval_suffix = f"_eval{eval_samples}" if eval_samples > 0 else ""
    local_out = save_local(ROOT, source, report, f"grpo_{slug}_{run_tag}{ds_tag}{seed_tag}_s{steps}_t{max_tokens}{eval_suffix}_summary.json")
    print(f"Saved summary to {local_out}")
    print(
        json.dumps(
            {k: v for k, v in report.items() if k != "steps_log"},
            indent=2,
        )
    )

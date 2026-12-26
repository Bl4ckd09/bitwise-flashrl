"""Modal H100 runner for Bitwise RL + FlashRL logprob-diff checks.

Pinned to `nvidiahackathon` (test-for-sun-2) via `.modal-profile`.
Run with:
  modal-pick run modal_app.py --model Qwen/Qwen3-1.7B --mode bitwise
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
    .env({"HF_HOME": "/weights/hf_cache", "PYTHONPATH": "/app/src"})
    .add_local_dir(ROOT / "src", "/app/src")
    .add_local_file(ROOT / "scripts/check_logprob_diff.py", "/app/scripts/check_logprob_diff.py")
    .add_local_file(ROOT / "prompts_math.json", "/app/prompts_math.json")
)

app = modal.App("bitwise-flashrl")


@app.function(
    image=image,
    gpu="H100",
    volumes={"/weights": WEIGHTS_VOL, "/results": RESULTS_VOL},
    timeout=1800,
    retries=0,
)
def run_logprob_diff(
    model: str = "Qwen/Qwen3-1.7B",
    mode: str = "bitwise",
    max_tokens: int = 256,
    attach_lora: bool = True,
    check_batch_invariance: bool = True,
    lora_rank: int = 32,
    lora_alpha: int = 64,
) -> dict:
    resolved_model = model
    cached = CACHED_MODELS.get(model)
    if cached and Path(cached).is_dir():
        resolved_model = cached

    slug = model.split("/")[-1].lower()
    out_path = Path("/results") / f"logprob_diff_{slug}_{mode}.json"

    cmd = [
        "python",
        "/app/scripts/check_logprob_diff.py",
        "--model",
        resolved_model,
        "--mode",
        mode,
        "--prompts",
        "/app/prompts_math.json",
        "--max-tokens",
        str(max_tokens),
        "--lora-rank",
        str(lora_rank),
        "--lora-alpha",
        str(lora_alpha),
        "--out",
        str(out_path),
    ]
    if attach_lora:
        cmd.append("--attach-lora")
    if check_batch_invariance:
        cmd.append("--check-batch-invariance")

    env = dict(os.environ)
    env["PYTHONPATH"] = "/app/src"
    subprocess.run(cmd, check=True, env=env)
    RESULTS_VOL.commit()

    report = json.loads(out_path.read_text())
    report["requested_model"] = model
    return report


@app.local_entrypoint()
def main(
    model: str = "Qwen/Qwen3-1.7B",
    mode: str = "bitwise",
    max_tokens: int = 256,
    attach_lora: bool = True,
    check_batch_invariance: bool = True,
) -> None:
    report = run_logprob_diff.remote(
        model=model,
        mode=mode,
        max_tokens=max_tokens,
        attach_lora=attach_lora,
        check_batch_invariance=check_batch_invariance,
    )
    slug = model.split("/")[-1].lower()
    local_out = ROOT / "results" / f"logprob_diff_{slug}_{mode}.json"
    local_out.parent.mkdir(parents=True, exist_ok=True)
    local_out.write_text(json.dumps(report, indent=2) + "\n")
    print(f"Saved report to {local_out}")
    print(json.dumps(report["train_inference_mismatch"], indent=2))

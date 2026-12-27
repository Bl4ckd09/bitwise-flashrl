"""Modal H100 runner for fair BF16 eval of saved LoRA checkpoints on GSM8K test."""

from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess

import modal

ROOT = Path(__file__).resolve().parent
WEIGHTS_VOL = modal.Volume.from_name("spec-decoding", create_if_missing=True)
RESULTS_VOL = modal.Volume.from_name("bitwise-flashrl", create_if_missing=True)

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
    .add_local_file(ROOT / "scripts/eval_checkpoints_bf16.py", "/app/scripts/eval_checkpoints_bf16.py")
)

app = modal.App("bitwise-flashrl-eval-bf16")


@app.function(
    image=image,
    gpu="H100",
    volumes={"/weights": WEIGHTS_VOL, "/results": RESULTS_VOL},
    timeout=1200,
    retries=0,
)
def run_eval_bf16(model: str = "Qwen/Qwen3-8B", eval_samples: int = 200) -> dict:
    out_path = Path("/results/eval_bf16_fair_v2_qwen3-8b.json")
    env = dict(os.environ)
    env["PYTHONPATH"] = "/app/src"
    subprocess.run(
        [
            "python",
            "/app/scripts/eval_checkpoints_bf16.py",
            "--model",
            model,
            "--eval-samples",
            str(eval_samples),
            "--out",
            str(out_path),
        ],
        check=True,
        env=env,
    )
    RESULTS_VOL.commit()
    return json.loads(out_path.read_text())


@app.local_entrypoint()
def main(model: str = "Qwen/Qwen3-8B", eval_samples: int = 200) -> None:
    report = run_eval_bf16.remote(model=model, eval_samples=eval_samples)
    local_out = ROOT / "results" / "eval_bf16_fair_v2_qwen3-8b.json"
    local_out.parent.mkdir(parents=True, exist_ok=True)
    local_out.write_text(json.dumps(report, indent=2) + "\n")
    print(f"Saved report to {local_out}")
    print(json.dumps(report, indent=2))

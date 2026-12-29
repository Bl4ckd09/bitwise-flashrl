"""Modal H100 runner for fair BF16 eval of the 100-step FP8 LoRA checkpoints on test-for-sun."""

from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess

import modal

ROOT = Path(__file__).resolve().parent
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
        "datasets>=3.0.0",
    )
    .env({"HF_HOME": "/results/hf_cache", "PYTHONPATH": "/app/src"})
    .add_local_dir(ROOT / "src", "/app/src")
    .add_local_file(ROOT / "scripts/eval_checkpoints_bf16.py", "/app/scripts/eval_checkpoints_bf16.py")
    .add_local_dir(ROOT / "checkpoints_s100", "/app/checkpoints_s100")
)

app = modal.App("bitwise-flashrl-eval-s100")


@app.function(
    image=image,
    gpu="H100",
    volumes={"/results": RESULTS_VOL},
    timeout=1200,
    retries=0,
)
def run_eval_s100(source: dict, model: str = "Qwen/Qwen3-8B", eval_samples: int = 200) -> dict:
    out_path = Path("/results/runs") / source["run_id"] / "bf16_s100.json"
    env = dict(os.environ, FLASHRL_SOURCE=json.dumps(source))
    env["PYTHONPATH"] = "/app/src"
    subprocess.run(
        [
            "python",
            "/app/scripts/eval_checkpoints_bf16.py",
            "--model",
            model,
            "--ckpt-dir",
            "/app/checkpoints_s100",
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
    from src.bitwise_flashrl.provenance import launch, save_local

    source = launch(ROOT, "eval_checkpoints_bf16.py", Path(__file__).name)
    report = run_eval_s100.remote(source=source, model=model, eval_samples=eval_samples)
    local_out = save_local(ROOT, source, report, "bf16_s100.json")
    print(f"Saved report to {local_out}")
    print(json.dumps(report, indent=2))

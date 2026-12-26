"""Modal H100 runner for op-by-op vLLM vs HF bitwise audit."""

from __future__ import annotations

import os
from pathlib import Path
import subprocess

import modal

ROOT = Path(__file__).resolve().parent
WEIGHTS_VOL = modal.Volume.from_name("spec-decoding", create_if_missing=True)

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
    .add_local_file(ROOT / "scripts/audit_bitwise_ops.py", "/app/scripts/audit_bitwise_ops.py")
)

app = modal.App("bitwise-flashrl-audit")


@app.function(image=image, gpu="H100", volumes={"/weights": WEIGHTS_VOL}, timeout=600, retries=0)
def run_audit(model: str = "Qwen/Qwen3-1.7B") -> None:
    env = dict(os.environ)
    env["AUDIT_MODEL"] = model
    subprocess.run(["python", "/app/scripts/audit_bitwise_ops.py"], check=True, env=env)


@app.local_entrypoint()
def main(model: str = "Qwen/Qwen3-1.7B") -> None:
    run_audit.remote(model=model)

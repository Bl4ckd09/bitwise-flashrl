"""Modal H100 runner for KL=0 BitwiseQwen3ForCausalLM verification."""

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
    .add_local_file(ROOT / "scripts/verify_bitwise_kl0.py", "/app/scripts/verify_bitwise_kl0.py")
    .add_local_file(ROOT / "prompts_math.json", "/app/prompts_math.json")
)

app = modal.App("bitwise-flashrl-kl0")


@app.function(
    image=image,
    gpu="H100",
    volumes={"/weights": WEIGHTS_VOL, "/results": RESULTS_VOL},
    timeout=1200,
    retries=0,
)
def run_kl0(source: dict, model: str = "Qwen/Qwen3-1.7B", max_tokens: int = 256) -> dict:
    resolved_model = model
    cached = CACHED_MODELS.get(model)
    if cached and Path(cached).is_dir():
        resolved_model = cached

    slug = model.split("/")[-1].lower()
    out_path = Path("/results/runs") / source["run_id"] / f"kl0_verify_{slug}.json"
    env = dict(os.environ, FLASHRL_SOURCE=json.dumps(source))
    env["PYTHONPATH"] = "/app/src"
    subprocess.run(
        [
            "python",
            "/app/scripts/verify_bitwise_kl0.py",
            "--model",
            resolved_model,
            "--prompts",
            "/app/prompts_math.json",
            "--max-tokens",
            str(max_tokens),
            "--out",
            str(out_path),
        ],
        check=True,
        env=env,
    )
    RESULTS_VOL.commit()
    report = json.loads(out_path.read_text())
    report["requested_model"] = model
    return report


@app.local_entrypoint()
def main(model: str = "Qwen/Qwen3-1.7B", max_tokens: int = 256) -> None:
    from src.bitwise_flashrl.provenance import launch, save_local

    source = launch(ROOT, "verify_bitwise_kl0.py", Path(__file__).name)
    report = run_kl0.remote(source=source, model=model, max_tokens=max_tokens)
    slug = model.split("/")[-1].lower()
    local_out = save_local(ROOT, source, report, f"kl0_verify_{slug}.json")
    print(f"Saved report to {local_out}")
    print(json.dumps(report, indent=2))

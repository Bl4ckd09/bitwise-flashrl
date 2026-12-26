"""5-second CPU Modal inspection of vllm 0.36.0 batch_invariant & qwen3 ops."""

from __future__ import annotations

import modal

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
)

app = modal.App("bitwise-inspect-vllm")


@app.function(image=image, timeout=120)
def inspect_vllm() -> None:
    from pathlib import Path

    bi = Path("/usr/local/lib/python3.12/site-packages/vllm/model_executor/determinism/batch_invariant.py")
    lines = bi.read_text().splitlines()
    print(f"batch_invariant.py: {len(lines)} lines")
    for i, line in enumerate(lines, 1):
        if any(k in line for k in ("def ", "impl(", "Library(", "flash_attn", "rms_norm", "log_softmax", "VLLM_BATCH_INVARIANT", "num_splits")):
            print(f"{i:4d}: {line}")


@app.local_entrypoint()
def main() -> None:
    inspect_vllm.remote()

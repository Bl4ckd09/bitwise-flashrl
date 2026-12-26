#!/usr/bin/env python3
"""Op-by-op numerical audit: vLLM (VLLM_BATCH_INVARIANT=1) vs HF Qwen3ForCausalLM.

Pinpoints the exact first op in layer 0 where HF diverges from vLLM, and inspects
vLLM's active batch-invariant kernels and attention backend.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

os.environ["VLLM_BATCH_INVARIANT"] = "1"
os.environ["VLLM_ENABLE_V1_MULTIPROCESSING"] = "0"

import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer
from vllm import LLM, SamplingParams


def diff_stats(name: str, a: torch.Tensor, b: torch.Tensor) -> dict:
    a_f = a.detach().float().reshape(-1)
    b_f = b.detach().float().reshape(-1)
    n = min(a_f.numel(), b_f.numel())
    a_f, b_f = a_f[:n], b_f[:n]
    d = (a_f - b_f).abs()
    exact = float((a.detach().reshape(-1)[:n] == b.detach().reshape(-1)[:n]).float().mean().item())
    return {
        "op": name,
        "shape_vllm": list(a.shape),
        "shape_hf": list(b.shape),
        "dtype_vllm": str(a.dtype),
        "dtype_hf": str(b.dtype),
        "exact_frac": exact,
        "max_abs": float(d.max().item()),
        "mean_abs": float(d.mean().item()),
    }


def main() -> None:
    model_id = os.environ.get("AUDIT_MODEL", "Qwen/Qwen3-1.7B")
    prompt = "Solve step by step and end with \\boxed{answer}: If 3x + 7 = 22, what is 6x - 5?"

    llm = LLM(
        model=model_id,
        dtype="bfloat16",
        seed=42,
        gpu_memory_utilization=0.40,
        enforce_eager=True,
    )

    # 1. Inspect vLLM internal layer 0 modules & attention backend
    vllm_info = {}
    vllm_acts: dict[str, torch.Tensor] = {}

    def _inspect_and_hook(vllm_model):
        layer0 = vllm_model.model.layers[0]
        vllm_info["model_cls"] = type(vllm_model).__name__
        vllm_info["layer0_cls"] = type(layer0).__name__
        vllm_info["input_layernorm"] = type(layer0.input_layernorm).__name__
        vllm_info["qkv_proj"] = type(layer0.self_attn.qkv_proj).__name__
        vllm_info["q_norm"] = type(layer0.self_attn.q_norm).__name__
        vllm_info["rotary_emb"] = type(layer0.self_attn.rotary_emb).__name__
        vllm_info["attn"] = type(layer0.self_attn.attn).__name__
        attn_impl = getattr(layer0.self_attn.attn, "impl", None)
        vllm_info["attn_impl"] = type(attn_impl).__name__ if attn_impl is not None else None
        vllm_info["act_fn"] = type(layer0.mlp.act_fn).__name__

        # Capture prefill activations on the first forward pass
        def _save(key):
            def _hook(_mod, _inp, out):
                if key not in vllm_acts:
                    t = out[0] if isinstance(out, tuple) else out
                    vllm_acts[key] = t.detach().clone().cpu()
            return _hook

        vllm_model.model.embed_tokens.register_forward_hook(_save("embed"))
        layer0.input_layernorm.register_forward_hook(_save("input_layernorm"))
        layer0.self_attn.qkv_proj.register_forward_hook(_save("qkv_proj"))
        layer0.self_attn.attn.register_forward_hook(_save("attn_out"))
        layer0.self_attn.o_proj.register_forward_hook(_save("o_proj"))
        layer0.mlp.gate_up_proj.register_forward_hook(_save("gate_up_proj"))
        layer0.mlp.act_fn.register_forward_hook(_save("act_fn"))
        layer0.mlp.down_proj.register_forward_hook(_save("down_proj"))
        layer0.register_forward_hook(_save("layer0_out"))
        vllm_model.model.norm.register_forward_hook(_save("final_norm"))

    llm.apply_model(_inspect_and_hook)

    # Generate 16 tokens so we also get prompt+gen logprobs; first hook call is prefill of prompt
    sampling = SamplingParams(temperature=0.0, max_tokens=16, seed=42, logprobs=1)
    out = llm.generate([prompt], sampling)[0]
    prompt_ids = list(out.prompt_token_ids)
    gen_ids = list(out.outputs[0].token_ids)
    roll_lps = [out.outputs[0].logprobs[i][tid].logprob for i, tid in enumerate(gen_ids)]

    del llm
    torch.cuda.empty_cache()

    # 2. Run HF Qwen3ForCausalLM on the exact same prompt_ids (prefill)
    hf_model = AutoModelForCausalLM.from_pretrained(model_id, dtype=torch.bfloat16, device_map="cuda")
    hf_model.eval()
    hf_acts: dict[str, torch.Tensor] = {}

    hf_l0 = hf_model.model.layers[0]

    def _save_hf(key):
        def _hook(_mod, _inp, out):
            t = out[0] if isinstance(out, tuple) else out
            hf_acts[key] = t.detach().clone().cpu()
        return _hook

    hf_model.model.embed_tokens.register_forward_hook(_save_hf("embed"))
    hf_l0.input_layernorm.register_forward_hook(_save_hf("input_layernorm"))
    hf_l0.self_attn.q_proj.register_forward_hook(_save_hf("q_proj"))
    hf_l0.self_attn.k_proj.register_forward_hook(_save_hf("k_proj"))
    hf_l0.self_attn.v_proj.register_forward_hook(_save_hf("v_proj"))
    hf_l0.self_attn.o_proj.register_forward_hook(_save_hf("o_proj"))
    hf_l0.mlp.gate_proj.register_forward_hook(_save_hf("gate_proj"))
    hf_l0.mlp.up_proj.register_forward_hook(_save_hf("up_proj"))
    hf_l0.mlp.down_proj.register_forward_hook(_save_hf("down_proj"))
    hf_l0.register_forward_hook(_save_hf("layer0_out"))
    hf_model.model.norm.register_forward_hook(_save_hf("final_norm"))

    with torch.no_grad():
        inp = torch.tensor([prompt_ids], dtype=torch.long, device="cuda")
        _ = hf_model(inp)

    # Concatenate HF q/k/v and gate/up for direct comparison against vLLM fused projections
    hf_qkv = torch.cat([hf_acts["q_proj"][0], hf_acts["k_proj"][0], hf_acts["v_proj"][0]], dim=-1)
    hf_gate_up = torch.cat([hf_acts["gate_proj"][0], hf_acts["up_proj"][0]], dim=-1)

    # Check fused vs separate matmul on the exact same input
    diffs = [
        diff_stats("embed", vllm_acts["embed"], hf_acts["embed"][0]),
        diff_stats("input_layernorm", vllm_acts["input_layernorm"], hf_acts["input_layernorm"][0]),
        diff_stats("qkv_proj", vllm_acts["qkv_proj"], hf_qkv),
        diff_stats("o_proj", vllm_acts["o_proj"], hf_acts["o_proj"][0]),
        diff_stats("gate_up_proj", vllm_acts["gate_up_proj"], hf_gate_up),
        diff_stats("down_proj", vllm_acts["down_proj"], hf_acts["down_proj"][0]),
        diff_stats("layer0_out", vllm_acts["layer0_out"], hf_acts["layer0_out"][0]),
        diff_stats("final_norm", vllm_acts["final_norm"], hf_acts["final_norm"][0]),
    ]

    # Also test vLLM's C++ rms_norm op directly vs HF's RMSNorm on the same input tensor
    x_test = vllm_acts["embed"].cuda()
    w_test = hf_l0.input_layernorm.weight.detach()
    eps = hf_l0.input_layernorm.variance_epsilon
    with torch.no_grad():
        hf_rn = hf_l0.input_layernorm(x_test)
        from vllm import _custom_ops as vllm_ops
        vllm_rn = torch.empty_like(x_test)
        vllm_ops.rms_norm(vllm_rn, x_test, w_test, eps)
    diffs.append(diff_stats("isolated_vllm_vs_hf_rmsnorm", vllm_rn.cpu(), hf_rn.cpu()))
    diffs.append(diff_stats("isolated_vllm_rmsnorm_vs_hook", vllm_rn.cpu(), vllm_acts["input_layernorm"]))

    report = {
        "model": model_id,
        "prompt_len": len(prompt_ids),
        "vllm_info": vllm_info,
        "diffs": diffs,
    }
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()

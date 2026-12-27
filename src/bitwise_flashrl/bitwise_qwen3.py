"""Differentiable Bitwise-Aligned Qwen3 LoRA Trainer matching vLLM (VLLM_BATCH_INVARIANT=1).

Every forward op dispatches to the exact same CUDA/Triton kernel used by vLLM's
Qwen3ForCausalLM under VLLM_BATCH_INVARIANT=1:
  - Fused QKV and Gate+Up linear projections via batch-invariant aten::mm
  - vLLM C++ rms_norm & fused_add_rms_norm (including Q/K RMSNorm)
  - vLLM C++ rotary_embedding with matching cos_sin_cache
  - vLLM flash_attn_varlen_func with num_splits=1 (Hopper FA3 / FA2)
  - vLLM C++ silu_and_mul
  - LoRA merged algebraically into W_eff = W_base + (alpha/r) * (B @ A) inside autograd
    so forward matmuls use the exact same weight tensor synced into vLLM.

Backward passes use exact analytical / PyTorch autograd formulas so LoRA adapters
train end-to-end with zero forward train-inference mismatch (KL = 0).
"""

from __future__ import annotations

import math
from typing import Iterable

import torch
import torch.nn as nn
import torch.nn.functional as F


class _BitwiseRMSNormFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
        from vllm.model_executor.determinism.batch_invariant import rms_norm_batch_invariant

        orig_shape = x.shape
        x2d = x.contiguous().view(-1, orig_shape[-1])
        out = rms_norm_batch_invariant(x2d, weight, eps)
        ctx.save_for_backward(x2d, weight)
        ctx.eps = eps
        ctx.orig_shape = orig_shape
        return out.view(orig_shape)

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        x2d, weight = ctx.saved_tensors
        eps = ctx.eps
        go2d = grad_output.contiguous().view(-1, x2d.shape[-1]).float()
        xf = x2d.float()
        wf = weight.float()
        rstd = torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + eps)
        normed = xf * rstd
        grad_w = (go2d * normed).sum(dim=0).to(weight.dtype) if ctx.needs_input_grad[1] else None
        gw = go2d * wf
        mean_dot = (gw * normed).mean(dim=-1, keepdim=True)
        grad_x = ((gw - normed * mean_dot) * rstd).to(x2d.dtype).view(ctx.orig_shape)
        return grad_x, grad_w, None


class _BitwiseFusedAddRMSNormFn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx, x: torch.Tensor, residual: torch.Tensor, weight: torch.Tensor, eps: float
    ) -> tuple[torch.Tensor, torch.Tensor]:
        from vllm.model_executor.determinism.batch_invariant import rms_norm_batch_invariant

        x_out = x.contiguous().clone()
        res_out = residual.contiguous().clone()
        x_out, res_out = rms_norm_batch_invariant(x_out, weight, eps, residual=res_out)
        ctx.save_for_backward(res_out, weight)
        ctx.eps = eps
        return x_out, res_out

    @staticmethod
    def backward(ctx, grad_x: torch.Tensor, grad_res: torch.Tensor):
        res_out, weight = ctx.saved_tensors
        eps = ctx.eps
        go = grad_x.contiguous().float()
        rf = res_out.float()
        wf = weight.float()
        rstd = torch.rsqrt(rf.pow(2).mean(dim=-1, keepdim=True) + eps)
        normed = rf * rstd
        grad_w = (go * normed).sum(dim=0).to(weight.dtype) if ctx.needs_input_grad[2] else None
        gw = go * wf
        mean_dot = (gw * normed).mean(dim=-1, keepdim=True)
        grad_sum = ((gw - normed * mean_dot) * rstd).to(res_out.dtype) + grad_res
        return grad_sum, grad_sum, grad_w, None


class _BitwiseSiluAndMulFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, gate_up: torch.Tensor) -> torch.Tensor:
        d = gate_up.shape[-1] // 2
        g = gate_up.contiguous()
        out = torch.empty((*g.shape[:-1], d), dtype=g.dtype, device=g.device)
        torch.ops._C.silu_and_mul(out, g)
        ctx.save_for_backward(g)
        return out

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        (gate_up,) = ctx.saved_tensors
        d = gate_up.shape[-1] // 2
        gate = gate_up[..., :d].float()
        up = gate_up[..., d:].float()
        go = grad_output.float()
        sig = torch.sigmoid(gate)
        silu = gate * sig
        d_silu = sig * (1.0 + gate * (1.0 - sig))
        grad_gate = (go * up * d_silu).to(gate_up.dtype)
        grad_up = (go * silu).to(gate_up.dtype)
        return torch.cat([grad_gate, grad_up], dim=-1)


class _BitwiseRoPEFn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        positions: torch.Tensor,
        q: torch.Tensor,
        k: torch.Tensor,
        head_dim: int,
        cos_sin_cache: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        from vllm import _custom_ops as vllm_ops

        q_out = q.contiguous().clone()
        k_out = k.contiguous().clone()
        vllm_ops.rotary_embedding(positions, q_out, k_out, head_dim, cos_sin_cache, True)
        ctx.save_for_backward(positions, cos_sin_cache)
        ctx.head_dim = head_dim
        return q_out, k_out

    @staticmethod
    def backward(ctx, grad_q: torch.Tensor, grad_k: torch.Tensor):
        positions, cos_sin_cache = ctx.saved_tensors
        head_dim = ctx.head_dim
        half = head_dim // 2
        cs = cos_sin_cache[positions].float()
        cos = cs[:, :half].unsqueeze(1)  # (T, 1, half)
        sin = cs[:, half:].unsqueeze(1)

        def _inv_rope(g: torch.Tensor) -> torch.Tensor:
            orig_shape = g.shape
            gf = g.contiguous().view(orig_shape[0], -1, head_dim).float()
            g1, g2 = gf[..., :half], gf[..., half:]
            # Inverse of (x1*c - x2*s, x2*c + x1*s) is (g1*c + g2*s, g2*c - g1*s)
            out = torch.cat([g1 * cos + g2 * sin, g2 * cos - g1 * sin], dim=-1)
            return out.to(g.dtype).view(orig_shape)

        return None, _inv_rope(grad_q), _inv_rope(grad_k), None, None


class _BitwiseFlashAttnFn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        softmax_scale: float,
    ) -> torch.Tensor:
        from vllm.vllm_flash_attn import flash_attn_varlen_func

        seq_len, _n_kv, head_dim = k.shape
        block_size = 16
        num_blocks = (seq_len + block_size - 1) // block_size
        pad = num_blocks * block_size - seq_len
        if pad > 0:
            k_pad = F.pad(k, (0, 0, 0, 0, 0, pad))
            v_pad = F.pad(v, (0, 0, 0, 0, 0, pad))
        else:
            k_pad, v_pad = k, v
        k_paged = k_pad.contiguous().view(num_blocks, block_size, _n_kv, head_dim)
        v_paged = v_pad.contiguous().view(num_blocks, block_size, _n_kv, head_dim)
        cu_q = torch.tensor([0, seq_len], dtype=torch.int32, device=q.device)
        seqused_k = torch.tensor([seq_len], dtype=torch.int32, device=q.device)
        block_table = torch.arange(num_blocks, dtype=torch.int32, device=q.device).unsqueeze(0)

        out = flash_attn_varlen_func(
            q.contiguous(),
            k_paged,
            v_paged,
            max_seqlen_q=seq_len,
            cu_seqlens_q=cu_q,
            max_seqlen_k=seq_len,
            seqused_k=seqused_k,
            softmax_scale=softmax_scale,
            causal=True,
            block_table=block_table,
            num_splits=1,
            fa_version=3,
        )
        ctx.save_for_backward(q, k, v)
        ctx.softmax_scale = softmax_scale
        return out

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        q, k, v = ctx.saved_tensors
        # Differentiate through PyTorch SDPA (GQA-aware) for exact backward gradients.
        with torch.enable_grad():
            q_req = q.detach().requires_grad_(True)
            k_req = k.detach().requires_grad_(True)
            v_req = v.detach().requires_grad_(True)
            # (T, H, D) -> (1, H, T, D)
            qh = q_req.transpose(0, 1).unsqueeze(0)
            kh = k_req.transpose(0, 1).unsqueeze(0)
            vh = v_req.transpose(0, 1).unsqueeze(0)
            sdpa_out = F.scaled_dot_product_attention(
                qh,
                kh,
                vh,
                is_causal=True,
                scale=ctx.softmax_scale,
                enable_gqa=(qh.shape[1] != kh.shape[1]),
            )
            sdpa_out = sdpa_out.squeeze(0).transpose(0, 1)
            dq, dk, dv = torch.autograd.grad(sdpa_out, (q_req, k_req, v_req), grad_output)
        return dq, dk, dv, None


class MergedLoRALinear(nn.Module):
    """Frozen base weight + trainable LoRA merged algebraically before F.linear."""

    def __init__(self, base_weight: torch.Tensor, rank: int, alpha: float) -> None:
        super().__init__()
        out_dim, in_dim = base_weight.shape
        self.register_buffer("base_weight", base_weight.detach().clone())
        self.rank = rank
        self.scale = float(alpha) / float(rank) if rank > 0 else 0.0
        if rank > 0:
            self.lora_A = nn.Parameter(
                torch.empty((rank, in_dim), dtype=torch.float32, device=base_weight.device)
            )
            self.lora_B = nn.Parameter(
                torch.zeros((out_dim, rank), dtype=torch.float32, device=base_weight.device)
            )
            nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))
        else:
            self.lora_A = None
            self.lora_B = None

    def effective_weight(self) -> torch.Tensor:
        if self.lora_A is None:
            return self.base_weight
        delta = (self.lora_B @ self.lora_A) * self.scale
        return (self.base_weight + delta).to(self.base_weight.dtype)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.linear(x, self.effective_weight())


class BitwiseQwen3Layer(nn.Module):
    def __init__(
        self,
        hf_layer: nn.Module,
        num_heads: int,
        num_kv_heads: int,
        head_dim: int,
        eps: float,
        lora_rank: int,
        lora_alpha: float,
    ) -> None:
        super().__init__()
        self.num_heads = num_heads
        self.num_kv_heads = num_kv_heads
        self.head_dim = head_dim
        self.q_size = num_heads * head_dim
        self.kv_size = num_kv_heads * head_dim
        self.eps = eps
        self.softmax_scale = head_dim**-0.5

        self.register_buffer("input_layernorm_w", hf_layer.input_layernorm.weight.detach().clone())
        self.register_buffer(
            "post_attention_layernorm_w", hf_layer.post_attention_layernorm.weight.detach().clone()
        )
        self.register_buffer("q_norm_w", hf_layer.self_attn.q_norm.weight.detach().clone())
        self.register_buffer("k_norm_w", hf_layer.self_attn.k_norm.weight.detach().clone())

        self.q_proj = MergedLoRALinear(hf_layer.self_attn.q_proj.weight, lora_rank, lora_alpha)
        self.k_proj = MergedLoRALinear(hf_layer.self_attn.k_proj.weight, lora_rank, lora_alpha)
        self.v_proj = MergedLoRALinear(hf_layer.self_attn.v_proj.weight, lora_rank, lora_alpha)
        self.o_proj = MergedLoRALinear(hf_layer.self_attn.o_proj.weight, lora_rank, lora_alpha)

        self.gate_proj = MergedLoRALinear(hf_layer.mlp.gate_proj.weight, lora_rank, lora_alpha)
        self.up_proj = MergedLoRALinear(hf_layer.mlp.up_proj.weight, lora_rank, lora_alpha)
        self.down_proj = MergedLoRALinear(hf_layer.mlp.down_proj.weight, lora_rank, lora_alpha)

    def forward(
        self,
        positions: torch.Tensor,
        hidden_states: torch.Tensor,
        residual: torch.Tensor | None,
        cos_sin_cache: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if residual is None:
            residual = hidden_states
            hidden_states = _BitwiseRMSNormFn.apply(hidden_states, self.input_layernorm_w, self.eps)
        else:
            hidden_states, residual = _BitwiseFusedAddRMSNormFn.apply(
                hidden_states, residual, self.input_layernorm_w, self.eps
            )

        # Fused QKV projection matching vLLM QKVParallelLinear
        w_qkv = torch.cat(
            [
                self.q_proj.effective_weight(),
                self.k_proj.effective_weight(),
                self.v_proj.effective_weight(),
            ],
            dim=0,
        )
        qkv = F.linear(hidden_states, w_qkv)
        q, k, v = qkv.split([self.q_size, self.kv_size, self.kv_size], dim=-1)

        q = _BitwiseRMSNormFn.apply(
            q.view(q.shape[0], self.num_heads, self.head_dim), self.q_norm_w, self.eps
        ).view(q.shape)
        k = _BitwiseRMSNormFn.apply(
            k.view(k.shape[0], self.num_kv_heads, self.head_dim), self.k_norm_w, self.eps
        ).view(k.shape)

        q, k = _BitwiseRoPEFn.apply(positions, q, k, self.head_dim, cos_sin_cache)

        q_h = q.view(q.shape[0], self.num_heads, self.head_dim)
        k_h = k.view(k.shape[0], self.num_kv_heads, self.head_dim)
        v_h = v.view(v.shape[0], self.num_kv_heads, self.head_dim)
        attn_out = _BitwiseFlashAttnFn.apply(q_h, k_h, v_h, self.softmax_scale)
        attn_out = attn_out.reshape(q.shape[0], self.q_size)
        hidden_states = self.o_proj(attn_out)

        hidden_states, residual = _BitwiseFusedAddRMSNormFn.apply(
            hidden_states, residual, self.post_attention_layernorm_w, self.eps
        )

        # Fused Gate+Up projection matching vLLM MergedColumnParallelLinear + SiluAndMul
        w_gate_up = torch.cat(
            [self.gate_proj.effective_weight(), self.up_proj.effective_weight()], dim=0
        )
        gate_up = F.linear(hidden_states, w_gate_up)
        act = _BitwiseSiluAndMulFn.apply(gate_up)
        hidden_states = self.down_proj(act)
        return hidden_states, residual


def _build_vllm_cos_sin_cache(
    max_position: int, head_dim: int, rope_theta: float, dtype: torch.dtype, device: torch.device
) -> torch.Tensor:
    inv_freq = 1.0 / (rope_theta ** (torch.arange(0, head_dim, 2, dtype=torch.float32, device=device) / head_dim))
    t = torch.arange(max_position, dtype=torch.float32, device=device)
    freqs = torch.einsum("i,j->ij", t, inv_freq)
    cache = torch.cat((freqs.cos(), freqs.sin()), dim=-1)
    return cache.to(dtype)


class BitwiseQwen3ForCausalLM(nn.Module):
    """Differentiable Qwen3 LoRA trainer whose forward pass matches vLLM bit-for-bit."""

    def __init__(
        self,
        hf_model: nn.Module,
        lora_rank: int = 32,
        lora_alpha: float = 64.0,
        max_position: int = 40960,
    ) -> None:
        super().__init__()
        cfg = hf_model.config
        self.eps = float(cfg.rms_norm_eps)
        num_heads = int(cfg.num_attention_heads)
        num_kv_heads = int(cfg.num_key_value_heads)
        head_dim = int(getattr(cfg, "head_dim", cfg.hidden_size // num_heads))
        rope_theta = float(getattr(cfg, "rope_theta", 1000000.0))

        emb_w = hf_model.model.embed_tokens.weight
        self.register_buffer("embed_weight", emb_w.detach().clone())
        self.register_buffer("final_norm_w", hf_model.model.norm.weight.detach().clone())
        self.register_buffer("lm_head_weight", hf_model.lm_head.weight.detach().clone())
        self.register_buffer(
            "cos_sin_cache",
            _build_vllm_cos_sin_cache(
                max_position, head_dim, rope_theta, emb_w.dtype, emb_w.device
            ),
        )

        self.grad_checkpointing = False
        self.layers = nn.ModuleList(
            [
                BitwiseQwen3Layer(
                    layer,
                    num_heads=num_heads,
                    num_kv_heads=num_kv_heads,
                    head_dim=head_dim,
                    eps=self.eps,
                    lora_rank=lora_rank,
                    lora_alpha=lora_alpha,
                )
                for layer in hf_model.model.layers
            ]
        )

    def gradient_checkpointing_enable(self) -> None:
        self.grad_checkpointing = True

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        """Accepts 1D (T,) or 2D (1, T) token IDs and returns (T, vocab) logits."""
        if input_ids.dim() == 2:
            assert input_ids.shape[0] == 1, "Pass single sequence (1, T) or (T,)."
            input_ids = input_ids[0]
        seq_len = input_ids.shape[0]
        positions = torch.arange(seq_len, dtype=torch.long, device=input_ids.device)
        hidden_states = F.embedding(input_ids, self.embed_weight)
        residual = None
        for layer in self.layers:
            if self.grad_checkpointing and self.training and torch.is_grad_enabled():
                hidden_states, residual = torch.utils.checkpoint.checkpoint(
                    layer,
                    positions,
                    hidden_states,
                    residual,
                    self.cos_sin_cache,
                    use_reentrant=False,
                )
            else:
                hidden_states, residual = layer(positions, hidden_states, residual, self.cos_sin_cache)
        hidden_states, _ = _BitwiseFusedAddRMSNormFn.apply(
            hidden_states, residual, self.final_norm_w, self.eps
        )
        return F.linear(hidden_states, self.lm_head_weight)

    def merged_hf_weights(self) -> list[tuple[str, torch.Tensor]]:
        """Yield HF-named merged BF16 weights ready for vLLM load_weights()."""
        out: list[tuple[str, torch.Tensor]] = [
            ("model.embed_tokens.weight", self.embed_weight),
            ("model.norm.weight", self.final_norm_w),
            ("lm_head.weight", self.lm_head_weight),
        ]
        for idx, layer in enumerate(self.layers):
            prefix = f"model.layers.{idx}"
            out.extend(
                [
                    (f"{prefix}.input_layernorm.weight", layer.input_layernorm_w),
                    (f"{prefix}.post_attention_layernorm.weight", layer.post_attention_layernorm_w),
                    (f"{prefix}.self_attn.q_norm.weight", layer.q_norm_w),
                    (f"{prefix}.self_attn.k_norm.weight", layer.k_norm_w),
                    (f"{prefix}.self_attn.q_proj.weight", layer.q_proj.effective_weight().detach()),
                    (f"{prefix}.self_attn.k_proj.weight", layer.k_proj.effective_weight().detach()),
                    (f"{prefix}.self_attn.v_proj.weight", layer.v_proj.effective_weight().detach()),
                    (f"{prefix}.self_attn.o_proj.weight", layer.o_proj.effective_weight().detach()),
                    (f"{prefix}.mlp.gate_proj.weight", layer.gate_proj.effective_weight().detach()),
                    (f"{prefix}.mlp.up_proj.weight", layer.up_proj.effective_weight().detach()),
                    (f"{prefix}.mlp.down_proj.weight", layer.down_proj.effective_weight().detach()),
                ]
            )
        return out

"""CPU reproduction of the PEFT rollout sync, without vLLM or downloaded weights."""
import pytest

torch = pytest.importorskip("torch")
peft = pytest.importorskip("peft")

from scripts.train_grpo_lora import extract_merged_hf_weights


def make_model():
    torch.manual_seed(42)
    base = torch.nn.Sequential(
        torch.nn.Linear(64, 64, bias=False, dtype=torch.bfloat16),
        torch.nn.Linear(64, 8, dtype=torch.bfloat16),
    )
    model = peft.get_peft_model(base, peft.LoraConfig(r=8, lora_alpha=16, target_modules=["0"]))
    with torch.no_grad():
        base[0].lora_B.default.weight.normal_(0, 0.0004)
    return model, base[0]


def test_export_preserves_base_and_matches_checkpoint_after_update():
    model, layer = make_model()
    frozen = layer.weight.detach().clone()
    for step in range(3):
        if step:
            with torch.no_grad():
                layer.lora_B.default.weight.add_(torch.randn_like(layer.lora_B.default.weight) * 2e-5)
        a = layer.lora_A.default.weight.detach().clone()
        b = layer.lora_B.default.weight.detach().clone()
        expected = (frozen + (b @ a) * 2).bfloat16()
        snapshot = {name: p.detach().clone() for name, p in model.named_parameters()}
        weights = dict(extract_merged_hf_weights(model))
        assert set(weights) == {"0.weight", "1.weight", "1.bias"}
        assert not layer.merged
        assert torch.equal(layer.weight, frozen)
        assert all(torch.equal(p, snapshot[name]) for name, p in model.named_parameters())
        assert torch.equal(weights["0.weight"], expected)
        assert weights["0.weight"].dtype == torch.bfloat16
        assert all(not w.requires_grad for w in weights.values())
        assert torch.equal(weights["1.weight"], model.get_base_model()[1].weight)
        weights["1.weight"].zero_()
        assert torch.equal(model.get_base_model()[1].weight, snapshot["base_model.model.1.weight"])


def test_export_rejects_disabled_adapters():
    model, _ = make_model()
    with model.disable_adapter(), pytest.raises(ValueError):
        extract_merged_hf_weights(model)


def test_qwen_export_matches_saved_adapter_layout(monkeypatch):
    from transformers import Qwen3Config, Qwen3ForCausalLM

    # The evaluation script sets these at import. Restore them after the test.
    for key in ("VLLM_BATCH_INVARIANT", "VLLM_ENABLE_V1_MULTIPROCESSING"):
        monkeypatch.setenv(key, "0")
    from scripts.eval_checkpoints_bf16 import parse_lora_pairs

    config = Qwen3Config(
        vocab_size=128, hidden_size=64, head_dim=16, intermediate_size=128,
        num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2,
        tie_word_embeddings=False,
    )
    base = Qwen3ForCausalLM(config).bfloat16()
    original = {k: v.detach().clone() for k, v in base.named_parameters()}
    projections = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]
    model = peft.get_peft_model(base, peft.LoraConfig(r=32, lora_alpha=64, target_modules=projections))
    with torch.no_grad():
        for name, param in model.named_parameters():
            if "lora_B" in name:
                param.normal_(0, 0.0004)
    pairs = parse_lora_pairs({k: v.detach() for k, v in model.named_parameters() if v.requires_grad})
    exported = dict(extract_merged_hf_weights(model))
    assert len(pairs) == 14
    assert exported.keys() == original.keys()
    for name, weight in original.items():
        if name in pairs:
            a, b = pairs[name]
            weight = (weight + (b @ a) * 2).bfloat16()
        assert torch.equal(exported[name], weight), name

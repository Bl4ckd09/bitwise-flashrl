import pytest

torch = pytest.importorskip("torch")

from scripts.eval_checkpoints_bf16 import validated_lora_pairs


KEY = "model.layers.0.self_attn.q_proj.weight"


def adapter(a, b):
    return {"layers.0.q_proj.lora_A": torch.ones(a), "layers.0.q_proj.lora_B": torch.ones(b)}


@pytest.mark.parametrize("a,b", [
    ((2, 4), (1, 2)),  # broadcasts a row
    ((2, 1), (4, 2)),  # broadcasts a column
    ((2, 4), (4, 3)),  # different ranks
    ((0, 4), (4, 0)),
    ((2, 4), (2,)),
    ((1, 2, 4), (4, 2)),
])
def test_reject_invalid_dimensions_before_merge(a, b):
    with pytest.raises(ValueError, match="q_proj"):
        validated_lora_pairs(adapter(a, b), {KEY: torch.zeros(4, 4)})


def test_validate_every_pair_and_allow_different_ranks():
    key = "model.layers.0.self_attn.k_proj.weight"
    base = {KEY: torch.zeros(4, 4), key: torch.zeros(3, 4)}
    sd = adapter((2, 4), (4, 2))
    prefix = "base_model.model.model.layers.0.self_attn.k_proj"
    sd[f"{prefix}.lora_A.default.weight"] = torch.ones(1, 4)
    b = f"{prefix}.lora_B.default.weight"
    sd[b] = torch.ones(3, 1)
    pairs = validated_lora_pairs(sd, base)
    assert set(pairs) == set(base)
    assert pairs[key][1] is sd[b]
    sd[b] = torch.ones(1, 1)
    with pytest.raises(ValueError, match="k_proj"):
        validated_lora_pairs(sd, base)


def test_reject_missing_partner_and_unknown_base():
    sd = adapter((2, 4), (4, 2))
    with pytest.raises(ValueError, match="incompatible"):
        validated_lora_pairs(sd, {})
    sd.pop("layers.0.q_proj.lora_B")
    with pytest.raises(ValueError, match="Incomplete"):
        validated_lora_pairs(sd, {KEY: torch.zeros(4, 4)})

import runpy
import sys
from pathlib import Path

import pytest

from bitwise_flashrl.grpo import grpo_tis_loss_torch


@pytest.mark.parametrize("clip,disabled,expected", [
    (None, True, [1., 1.]), (None, False, [.25, 4.]), (2., False, [.25, 2.]),
])
def test_applied_weights(clip, disabled, expected):
    torch = pytest.importorskip("torch")
    x = torch.tensor([-2., -2.], requires_grad=True)
    rollout = x.detach() - torch.tensor([.25, 4.]).log()
    loss, metrics = grpo_tis_loss_torch(x, rollout, torch.ones(2), torch.ones(2),
                                       tis_clip=clip, no_is=disabled)
    loss.backward()
    assert (-2 * x.grad).tolist() == pytest.approx(expected)
    assert metrics["mean_weight"] == pytest.approx(sum(expected) / 2)


def test_fp32_master_update():
    torch = pytest.importorskip("torch")
    from bitwise_flashrl.bitwise_qwen3 import MergedLoRALinear
    layer = MergedLoRALinear(torch.ones(2, 2, dtype=torch.bfloat16), 1, 1.)
    with torch.no_grad():
        layer.lora_A.fill_(1.)
        layer.lora_B.fill_(1.)
        layer.lora_A.add_(2e-5)
    assert layer.lora_A.dtype == layer.lora_B.dtype == torch.float32
    assert layer.lora_A.min().item() > 1
    assert layer.effective_weight().dtype == torch.bfloat16


def test_sampling_cli(monkeypatch):
    script = Path(__file__).parents[1] / "scripts/train_grpo_lora.py"
    parse = runpy.run_path(str(script))["parse_args"]
    monkeypatch.setattr(sys, "argv", ["train", "--no-is"])
    assert parse().no_is and parse().tis_clip == 0
    for args in [["--tis-clip", "2", "--no-is"], ["--tis-clip", "nan"], ["--tis-clip", "-1"]]:
        monkeypatch.setattr(sys, "argv", ["train", *args])
        with pytest.raises(SystemExit):
            parse()

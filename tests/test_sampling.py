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


def collect(groups):
    from types import SimpleNamespace as NS

    script = Path(__file__).parents[1] / "scripts/train_grpo_lora.py"
    collect_rollouts = runpy.run_path(str(script))["collect_rollouts"]
    outputs = []
    for i, answers in enumerate(groups):
        seqs = [
            NS(token_ids=[] if answer is None else [answer], text=rf"\boxed{{{answer}}}",
               logprobs=[{answer: NS(logprob=-0.5)}])
            for answer in answers
        ]
        outputs.append(NS(prompt_token_ids=[i], outputs=seqs))
    return collect_rollouts(outputs, ["1"] * len(groups), group_size=4, format_bonus=0.0)


def test_empty_rollouts_cannot_mix_prompts():
    # Dropping one per prompt leaves 12 rewards, still divisible by four.
    with pytest.raises(ValueError, match="empty completion"):
        collect([[1, 1, 1, None], [2, 2, 2, None]] * 2)


@pytest.mark.parametrize("sizes", [(3, 5), (5, 3), (0, 4)])
def test_reject_wrong_per_prompt_counts(sizes):
    with pytest.raises(ValueError, match="expected 4 completions"):
        collect([[1] * size for size in sizes])


def test_complete_rollouts_preserve_prompt_order_and_metrics():
    trajectories, rewards, advantages, correct, tokens = collect([[1] * 4, [2, 1, 2, 1]])
    assert [t["prompt_ids"] for t in trajectories] == [[0]] * 4 + [[1]] * 4
    assert rewards == [1] * 4 + [0, 1, 0, 1]
    assert advantages == pytest.approx([0] * 4 + [-1, 1, -1, 1])
    assert (correct, tokens) == (6, 8)

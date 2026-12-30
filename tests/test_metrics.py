import math
import pytest

from bitwise_flashrl.metrics import (
    compute_logprob_mismatch,
    grpo_tis_loss,
    merge_lora_delta,
)


def test_bitwise_exact_match_gives_zero_kl() -> None:
    lps = [-0.125, -1.5, -0.01, -3.25]
    stats = compute_logprob_mismatch(lps, list(lps))
    assert stats.num_tokens == 4
    assert stats.bitwise_exact_frac == 1.0
    assert stats.max_abs_diff == 0.0
    assert stats.mean_abs_diff == 0.0
    assert stats.kl_k1 == 0.0
    assert stats.kl_k3 == 0.0
    assert stats.min_is_ratio == 1.0
    assert stats.max_is_ratio == 1.0


def test_mask_excludes_prompt_tokens() -> None:
    rollout = [-10.0, -0.5, -1.0]
    train = [-0.1, -0.5, -1.0]
    mask = [0, 1, 1]
    stats = compute_logprob_mismatch(rollout, train, mask=mask)
    assert stats.num_tokens == 2
    assert stats.bitwise_exact_frac == 1.0
    assert stats.max_abs_diff == 0.0


def test_fp8_perturbation_and_tis_clipping() -> None:
    rollout = [-2.0, -1.0, -0.5]
    # Simulate large positive FP8 drift on token 0 (ratio = exp(1.5) ~ 4.48)
    train = [-0.5, -1.0, -0.55]
    stats = compute_logprob_mismatch(rollout, train)
    assert stats.bitwise_exact_frac == pytest.approx(1 / 3)
    assert stats.max_abs_diff == pytest.approx(1.5)
    assert stats.kl_k3 > 0.0
    assert stats.max_is_ratio == pytest.approx(math.exp(1.5))

    adv = [1.0, 1.0, 1.0]
    loss_clipped, clip_frac = grpo_tis_loss(train, rollout, adv, tis_clip=2.0)
    loss_unclipped, unclipped_frac = grpo_tis_loss(train, rollout, adv, tis_clip=None)
    assert clip_frac == pytest.approx(1 / 3)
    assert unclipped_frac == 0.0
    # Clipped magnitude must be strictly smaller than unclipped magnitude
    assert abs(loss_clipped) < abs(loss_unclipped)


def test_merge_lora_delta_matches_explicit_formula() -> None:
    base = [[1.0, 2.0], [3.0, 4.0]]
    lora_a = [[0.5, -1.0]]  # (r=1, in=2)
    lora_b = [[2.0], [4.0]]  # (out=2, r=1)
    # scale = 4 / 1 = 4; B @ A = [[1, -2], [2, -4]]; scaled = [[4, -8], [8, -16]]
    merged = merge_lora_delta(base, lora_a, lora_b, alpha=4.0, rank=1)
    assert merged == [[5.0, -6.0], [11.0, -12.0]]


def test_invalid_inputs_raise() -> None:
    with pytest.raises(ValueError):
        compute_logprob_mismatch([-1.0], [-1.0, -2.0])
    with pytest.raises(ValueError):
        compute_logprob_mismatch([-1.0], [-1.0], mask=[0])
    with pytest.raises(ValueError):
        grpo_tis_loss([-1.0], [-1.0], [1.0], tis_clip=0.0)


@pytest.mark.parametrize("clip,disabled", [(2., False), (None, False), (None, True)])
def test_reference_matches_trainer(clip, disabled):
    torch = pytest.importorskip("torch")
    from bitwise_flashrl.grpo import grpo_tis_loss_torch

    inputs = ([-2., -32., -3., -1.], [-32., -2., -3., -9.], [1., -2., 0.5, 8.], [1, 1, 1, 0])
    loss, metrics = grpo_tis_loss_torch(
        *(torch.tensor(v, dtype=torch.float64) for v in inputs), tis_clip=clip, no_is=disabled
    )
    actual = grpo_tis_loss(*inputs, tis_clip=clip, no_is=disabled)
    assert actual == pytest.approx((loss.item(), metrics["tis_clip_frac"]))


def test_reference_policy_gradient_and_bounds():
    assert grpo_tis_loss([-2.], [-2.], [1.]) == (2., 0.)
    assert grpo_tis_loss([-2.], [-2.], [1.], mask=[0]) == (0., 0.)
    for diff in (-30., 30.):
        loss, _ = grpo_tis_loss([-32.], [-32. - diff], [1.], tis_clip=None)
        assert loss == pytest.approx(32 * math.exp(math.copysign(20., diff)), abs=0)
    for clip in (float("nan"), float("inf"), -1.):
        with pytest.raises(ValueError):
            grpo_tis_loss([-2.], [-2.], [1.], tis_clip=clip)
    with pytest.raises(ValueError):
        grpo_tis_loss([-2.], [-2.], [1.], no_is=True)

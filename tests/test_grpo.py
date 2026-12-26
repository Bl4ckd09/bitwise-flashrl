import pytest

from bitwise_flashrl.grpo import (
    compute_group_advantages,
    extract_boxed,
    math_reward,
    normalize_answer,
)


def test_extract_boxed_nested_and_last() -> None:
    text = "First \\boxed{10}, wait actually \\boxed{\\frac{1}{9}}."
    assert extract_boxed(text) == "\\frac{1}{9}"
    assert normalize_answer(extract_boxed(text)) == "1/9"


def test_extract_gsm8k_fallback() -> None:
    text = "Step 1... Therefore\n#### 1,250"
    assert extract_boxed(text) == "1,250"
    assert normalize_answer(extract_boxed(text)) == "1250"


def test_math_reward_scoring() -> None:
    assert math_reward("Final: \\boxed{66.0}", "66") == 1.0
    assert math_reward("Final: \\boxed{65}", "66", format_bonus=0.1) == 0.1
    assert math_reward("No box here", "66", format_bonus=0.1) == 0.0


def test_group_advantages_zero_variance_safe() -> None:
    adv = compute_group_advantages([1.0, 1.0, 0.0, 1.0], group_size=2)
    assert adv[0] == 0.0
    assert adv[1] == 0.0
    assert adv[2] == pytest.approx(-1.0)
    assert adv[3] == pytest.approx(1.0)


def test_group_advantages_invalid_size() -> None:
    with pytest.raises(ValueError):
        compute_group_advantages([1.0, 0.0, 1.0], group_size=2)

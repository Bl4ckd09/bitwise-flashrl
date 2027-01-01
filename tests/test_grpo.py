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


@pytest.mark.parametrize(("answer", "other"), [
    ("(1,23)", "(12,3)"),
    ("(1,250)", "(1250)"),
    ("1, 2", "12"),
    ("1, 250", "1250"),
    ("1 2", "12"),
    ("1 1/2", "11/2"),
    ("12,34", "1234"),
    ("1,,250", "1250"),
    ("1, 250/2", "1250/2"),
    (r"\frac{1, 000}{3}", "1000/3"),
])
def test_distinct_answers_keep_separators(answer, other):
    for pred, gold in [(answer, other), (other, answer)]:
        # The dataset loaders normalize gold before the reward function sees it.
        target = normalize_answer(gold)
        assert normalize_answer(target) == target
        assert math_reward(rf"\boxed{{{pred}}}", target) == 0.0
        assert math_reward(f"#### {pred}", target, format_bonus=0.1) == 0.1


@pytest.mark.parametrize(("answer", "expected"), [
    ("$1,250.00", "1250"),
    ("-12,345,678.90", "-12345678.90"),
    (r"\text{1,250}", "1250"),
    ("(1, 250)", "(1,250)"),
    (r"\frac{1}{ 2 }", "1/2"),
    (r"\frac{1,000}{3}", "1000/3"),
    ("1,000/2,000", "1000/2000"),
    (r"1,000\pi", r"1000\pi"),
    ("1,250%", "1250%"),
    ("- 1 ,250", "-1, 250"),
    ("1,250, 300", "1250,300"),
])
def test_answer_formatting_equivalence(answer, expected):
    assert normalize_answer(answer) == expected
    assert normalize_answer(expected) == expected
    assert math_reward(rf"\boxed{{{answer}}}", expected) == 1.0


def test_group_advantages_zero_variance_safe() -> None:
    adv = compute_group_advantages([1.0, 1.0, 0.0, 1.0], group_size=2)
    assert adv[0] == 0.0
    assert adv[1] == 0.0
    assert adv[2] == pytest.approx(-1.0)
    assert adv[3] == pytest.approx(1.0)


def test_group_advantages_invalid_size() -> None:
    with pytest.raises(ValueError):
        compute_group_advantages([1.0, 0.0, 1.0], group_size=2)

"""Exercise both evaluation loops with synthetic completions and no vLLM."""
import sys
from types import SimpleNamespace

import pytest

from scripts.eval_checkpoints_bf16 import eval_vllm
from scripts.train_grpo_lora import evaluate_heldout


@pytest.mark.parametrize("evaluate", [evaluate_heldout, eval_vllm])
@pytest.mark.parametrize("texts,correct,boxed_frac", [
    (["#### 12"], 1, 0.0),
    (["\\boxed{12\n#### 12"], 1, 0.0),
    ([r"\boxed{12} then \boxed{9"], 0, 0.0),
    ([r"\boxed{}", r"\boxed{   }", "12"], 0, 0.0),
    ([r"\boxed{\frac{1}{2}}"], 0, 1.0),
    ([r"\boxed{9} then \boxed{12}", "#### 12", "12", r"\boxed{0}"], 2, 0.5),
])
def test_boxed_fraction_is_independent_of_correctness(
    monkeypatch, evaluate, texts, correct, boxed_frac
):
    monkeypatch.setitem(sys.modules, "vllm", SimpleNamespace(SamplingParams=SimpleNamespace))
    rows = [{"prompt": "6 + 6?", "answer": "12"} for _ in texts]
    outputs = [
        SimpleNamespace(outputs=[SimpleNamespace(text=text, token_ids=[1])])
        for text in texts
    ]
    llm = SimpleNamespace(generate=lambda prompts, sampling: outputs)
    result = evaluate(llm, rows, max_tokens=32, seed=42)
    assert result["correct"] == correct
    assert result["accuracy"] == correct / len(rows)
    assert result["boxed_frac"] == boxed_frac

"""The Inspect AI task runs end to end with a scripted mock model (no API key)."""

import pytest

inspect_ai = pytest.importorskip("inspect_ai")

from inspect_ai import eval as inspect_eval  # noqa: E402
from inspect_ai.model import ModelOutput, get_model  # noqa: E402

from searchrl.core import baseline  # noqa: E402
from searchrl.evals.inspect_task import searchrl  # noqa: E402


def test_scripted_episode_scores_the_submit_reward(tmp_path):
    seed = baseline.seed_program()
    outputs = [
        ModelOutput.for_tool_call("mockllm/model", "check", {"program": seed}),
        ModelOutput.for_tool_call("mockllm/model", "evaluate", {"program": seed}),
        ModelOutput.for_tool_call("mockllm/model", "submit", {"program": seed}),
    ]
    model = get_model("mockllm/model", custom_outputs=outputs)
    [log] = inspect_eval(searchrl(budget=2, max_turns=5), model=model,
                         log_dir=str(tmp_path), display="none")
    assert log.status == "success", log.error
    [sample] = log.samples
    [score] = sample.scores.values()
    assert -1.0 <= score.value <= 1.0 and score.value != -1.0
    assert score.answer == seed


def test_episode_without_submit_scores_minus_one(tmp_path):
    model = get_model("mockllm/model")  # never calls a tool
    [log] = inspect_eval(searchrl(budget=1, max_turns=2), model=model,
                         log_dir=str(tmp_path), display="none")
    [sample] = log.samples
    [score] = sample.scores.values()
    assert score.value == -1.0

"""The OpenEnv wrapper: tools, budgets, reward only at the end."""

import math

from openenv.core.env_server.mcp_types import CallToolAction, ListToolsAction

from searchrl.server.searchrl_environment import SearchRLEnvironment


def call(env, tool, program):
    obs = env.step(CallToolAction(tool_name=tool, arguments={"program": program}))
    assert obs.error is None, obs.error
    return obs, obs.result.data


def test_full_episode():
    env = SearchRLEnvironment()
    first = env.reset(budget=2, check_limit=2)
    assert not first.done and first.seed_program and "## Ops" in first.instructions
    assert {t.name for t in env.step(ListToolsAction()).tools} == {"check", "evaluate", "submit"}

    seed = first.seed_program
    obs, data = call(env, "check", seed)
    assert data["ok"] and obs.reward == 0.0 and not obs.done

    obs, data = call(env, "evaluate", seed)
    assert data["ok"] and data["charged"] and data["evaluations_left"] == 1
    assert set(data["by_family"]) == {"drift/class", "drift/reg", "recurring/class", "recurring/reg"}
    assert obs.reward == 0.0 and not obs.done

    # Same behaviour, different text: served from the cache, no charge.
    obs, data = call(env, "evaluate", seed.replace("LR = 0.03", "LR = 0.030"))
    assert data["cached"] and not data["charged"] and data["evaluations_left"] == 1

    # Invalid programs are free and say where they fail.
    obs, data = call(env, "evaluate", seed.replace("relu(S.W1 @ x)", "relu(S.W1 @ S.h)"))
    assert not data["ok"] and "line" in data["error"] and data["evaluations_left"] == 1

    obs, data = call(env, "evaluate", seed.replace("LR = 0.03", "LR = 0.05"))
    assert data["ok"] and data["evaluations_left"] == 0
    obs, data = call(env, "evaluate", seed.replace("LR = 0.03", "LR = 0.07"))
    assert not data["ok"] and "no evaluations left" in data["error"]

    obs, data = call(env, "submit", seed)
    assert data["ok"] and obs.done and math.isfinite(obs.reward) and -1 <= obs.reward <= 1
    assert obs.reward == data["reward"]

    # The reward is sent once; later calls are refused.
    obs, data = call(env, "evaluate", seed)
    assert not data["ok"] and obs.done and obs.reward == 0.0


def test_invalid_submit_does_not_end_the_episode():
    env = SearchRLEnvironment()
    env.reset()
    obs, data = call(env, "submit", "not a program (")
    assert not data["ok"] and not obs.done


def test_call_limit_ends_episode_with_floor_reward():
    env = SearchRLEnvironment()
    env.reset(budget=1, check_limit=1, max_calls=2)
    call(env, "check", "x")
    call(env, "check", "x")
    obs, data = call(env, "check", "x")
    assert obs.done and obs.reward == -1.0 and not data["ok"]


def test_tools_before_reset_report_an_error():
    env = SearchRLEnvironment()
    obs = env.step(CallToolAction(tool_name="evaluate", arguments={"program": "x"}))
    assert obs.error is not None and "reset" in obs.error.message

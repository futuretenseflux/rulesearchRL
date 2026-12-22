"""Submit the NN+GD seed unchanged: the reference point for every other searcher."""

from __future__ import annotations

from . import LocalEnv, Trace


def search(budget: int = 0, seed: int = 0, **reset_options) -> Trace:
    env = LocalEnv(budget=max(budget, 1), **reset_options)
    src = env.first.seed_program
    trace = Trace()
    trace.champions.append((0, env.first.seed_score["overall"]["diff"], src))
    res = env.call("submit", src)
    trace.reward, trace.submitted = res.get("reward"), src
    return trace

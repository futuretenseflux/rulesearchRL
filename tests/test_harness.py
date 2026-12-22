"""Sanity checks that the harness measures learning and nothing else."""

import numpy as np
import pytest

from searchrl.core import baseline, dsl, episode, interp, score, tasks

FROZEN = """
STATE = {"W": (d_out, d_in)}

def init(S):
    S.W = normal(d_out, d_in) / sqrt(d_in)

def step(S, x, f):
    return S.W @ x
"""

ECHO = """
STATE = {"unused": (1,)}

def init(S):
    pass

def step(S, x, f):
    return f + 0.0
"""


@pytest.fixture(scope="module")
def visible():
    return episode.visible_pool()


def test_seed_beats_a_program_that_never_learns(visible):
    seed = visible.score(dsl.parse(baseline.seed_program()))["overall"]["program"]
    frozen = visible.score(dsl.parse(FROZEN))["overall"]["program"]
    assert seed > frozen + 0.2


def test_feedback_is_delayed_by_exactly_one_step():
    """Returning f scores exactly like predicting the previous label: no leak."""
    spec = tasks.GroupSpec("drift", "class", 6, 3, T=300, B=4, seed=99, changes=2)
    g = tasks.generate(spec)
    r = interp.run(dsl.parse(ECHO), g.X, g.F, spec.stream_seeds())
    s, _ = score.stream_scores(g, r.Y, r.finite)
    prev = np.concatenate([np.zeros_like(g.labels[:, :1]), g.labels[:, :-1]], axis=1)
    expected = (prev == g.labels).mean(axis=1)
    np.testing.assert_allclose(s, expected)


def test_feedback_alignment_runs_and_scores_in_range(visible):
    fa = baseline.seed_program().replace(
        '"y_prev": (d_out,),', '"y_prev": (d_out,),\n    "Bfb": (N, d_out),'
    ).replace(
        "S.W2 = zeros(d_out, N)", "S.W2 = zeros(d_out, N)\n    S.Bfb = normal(N, d_out) / sqrt(N)"
    ).replace("(transpose(S.W2) @ e)", "(S.Bfb @ e)")
    assert "S.Bfb @ e" in fa
    seed = visible.score(dsl.parse(baseline.seed_program()))["overall"]["program"]
    got = visible.score(dsl.parse(fa))["overall"]["program"]
    assert abs(got - seed) < 0.15


def test_scores_are_deterministic(visible):
    prog = dsl.parse(baseline.seed_program())
    assert visible.score(prog) == visible.score(prog)


def test_diverging_program_gets_the_floor():
    src = FROZEN.replace("return S.W @ x", "S.W = S.W * 10.0\n    return S.W @ x")
    spec = tasks.GroupSpec("drift", "reg", 4, 2, T=400, B=2, seed=5)
    g = tasks.generate(spec)
    r = interp.run(dsl.parse(src), g.X, g.F, spec.stream_seeds())
    s, _ = score.stream_scores(g, r.Y, r.finite)
    assert (s == score.FLOOR["reg"]).all()


def test_tuned_baseline_is_at_least_as_good_as_the_seed(visible):
    """The seed's per-kind settings are in the sweep, so per kind it cannot win."""
    s = visible.score(dsl.parse(baseline.seed_program()))["by_family"]
    for kind in ("class", "reg"):
        diffs = [v["diff"] for k, v in s.items() if k.endswith("/" + kind)]
        assert np.mean(diffs) <= 1e-9


def test_baseline_has_no_hidden_information():
    """NN+GD with the configs chosen on the visible pool scores exactly 0 on the
    hidden pool: the baseline is not re-tuned on the streams it is scored on."""
    hidden = episode.hidden_pool(episode.DEFAULT_HIDDEN_SEED)
    assert set(hidden.configs) == {"class", "reg"}
    for kind, chosen in hidden.configs.items():
        prog = dsl.parse(baseline.baseline_program(**chosen["config"]))
        s = hidden.score(prog)["by_family"]
        for key, fam in s.items():
            if key.endswith("/" + kind):
                assert fam["diff"] == 0.0, (key, fam)


def test_pools_differ_and_hidden_has_unseen_family():
    vis = {s.family for s in tasks.visible_pool()}
    hid = {s.family for s in tasks.hidden_pool(episode.DEFAULT_HIDDEN_SEED)}
    assert "basis" in hid - vis
    assert tasks.hidden_pool(1) != tasks.hidden_pool(2)


def test_is_class_lets_one_program_pick_its_loss(visible):
    auto = visible.score(dsl.parse(baseline.seed_program()))["by_family"]
    mse = visible.score(dsl.parse(baseline.baseline_program(loss="mse")))["by_family"]
    assert auto["drift/reg"] == mse["drift/reg"]  # same program on reg streams
    assert auto["drift/class"]["program"] > mse["drift/class"]["program"]  # CE helps on class

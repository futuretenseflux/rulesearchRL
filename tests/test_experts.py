"""The expert programs: legal, numerically safe, and clearly better than the baseline."""

from pathlib import Path

import numpy as np
import pytest

from searchrl.core import dsl, episode, interp, score, tasks

EXPERTS = Path(__file__).resolve().parent.parent / "experts"
NAMES = ("general", "drift", "recurring", "basis")
# Every input/output size used by the visible, hidden and smoke pools, plus sizes between them.
DIMS = [(4, 1), (4, 2), (8, 1), (8, 3), (16, 2), (16, 4), (24, 2), (24, 3), (32, 3), (32, 5)]


def load(name):
    return dsl.parse((EXPERTS / f"{name}.txt").read_text())


@pytest.mark.parametrize("name", NAMES)
def test_fits_the_caps_at_every_size(name):
    episode.validate(load(name), DIMS)  # raises ProgramError if over


@pytest.mark.parametrize("name", NAMES)
@pytest.mark.parametrize("family", tasks.FAMILIES)
def test_outputs_stay_finite(name, family):
    """Two-class and single-output streams are the degenerate cases for the class/reg formulas."""
    prog = load(name)
    for kind, d_in, d_out in (("class", 4, 2), ("class", 8, 3), ("reg", 4, 1), ("reg", 8, 2)):
        spec = tasks.GroupSpec(family, kind, d_in, d_out, T=600, B=4, seed=31, changes=5)
        g = tasks.generate(spec)
        r = interp.run(prog, g.X, g.F, spec.stream_seeds(), is_class=kind == "class")
        assert r.finite.all(), (name, spec.key, d_in, d_out)


@pytest.mark.parametrize("name", NAMES)
def test_extreme_inputs_stay_finite(name):
    """Zero, repeated and very large inputs must not produce NaN or infinity."""
    prog, rng = load(name), np.random.default_rng(0)
    X = rng.standard_normal((3, 300, 8))
    X[0] = 0.0
    X[1] = X[1, :1]
    X[2] *= 30.0
    labels = rng.integers(0, 2, (3, 300))
    for F, is_class in ((np.eye(2)[labels], True), (rng.standard_normal((3, 300, 2)), False)):
        assert interp.run(prog, X, F, [0, 1, 2], is_class=is_class).finite.all()


@pytest.mark.parametrize("name", NAMES)
def test_beats_the_tuned_baseline_on_its_own_family(name):
    pool = episode.hidden_pool(episode.DEFAULT_HIDDEN_SEED)
    prog = load(name)
    for kind in tasks.KINDS:
        diffs = []
        for spec, base in zip(pool.specs, pool.base_scores):
            # The two smaller sizes of each family keep this quick.
            if spec.kind == kind and spec.d_in <= 24 and name in ("general", spec.family):
                s, _, _ = episode.run_on_group(prog, spec)
                diffs.append(s - base)
        lo, _ = score.bootstrap_ci(diffs)
        assert lo > 0.03, (name, kind, lo)

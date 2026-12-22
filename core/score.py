"""Prequential and paired scoring.

A stream's score is the average quality of the predictions made *before* each
target was revealed, i.e. the area under the online learning curve.

* class: accuracy of ``argmax(y)``. Floor 0.
* reg:   R^2 = 1 - SSE / SST, clipped to [-1, 1]. Floor -1.

A stream whose program produced any non-finite output gets the floor.

A program is compared with the baseline on the same streams, so the reward is
the mean per-stream difference. Groups are weighted equally.
"""

from __future__ import annotations

import numpy as np

from .tasks import Group

FLOOR = {"class": 0.0, "reg": -1.0}
CURVE_BINS = 4


def per_step(group: Group, Y: np.ndarray) -> np.ndarray:
    """[B, T] per-step quality."""
    if group.spec.kind == "class":
        return (Y.argmax(axis=2) == group.labels).astype(np.float64)
    with np.errstate(all="ignore"):  # diverging programs overflow; they get the floor
        err = ((Y - group.F) ** 2).sum(axis=2)
        sst = ((group.F - group.F.mean(axis=1, keepdims=True)) ** 2).sum(axis=2).mean(axis=1)
        return 1.0 - err / (sst[:, None] + 1e-12)


def stream_scores(group: Group, Y: np.ndarray, finite: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Per-stream score [B] and learning curve [B, CURVE_BINS]."""
    q = per_step(group, Y)
    B, T = q.shape
    lo, hi = FLOOR[group.spec.kind], 1.0
    # An overflowing step must still pull the stream to the floor.
    q = np.nan_to_num(q, nan=-1e12, posinf=hi, neginf=-1e12)
    score = np.clip(np.nan_to_num(q.mean(axis=1), nan=lo), lo, hi)
    curve = np.stack(
        [np.clip(np.nan_to_num(c.mean(axis=1), nan=lo), lo, hi)
         for c in np.array_split(q, CURVE_BINS, axis=1)],
        axis=1,
    )
    score = np.where(finite, score, lo)
    curve = np.where(finite[:, None], curve, lo)
    return score, curve


def bootstrap_ci(diffs_by_group: list[np.ndarray], n: int = 1000, seed: int = 0):
    """95% interval for the mean of group means, resampling streams within groups."""
    rng = np.random.default_rng(seed)
    means = np.zeros(n)
    for d in diffs_by_group:
        idx = rng.integers(0, len(d), size=(n, len(d)))
        means += d[idx].mean(axis=1)
    means /= len(diffs_by_group)
    lo, hi = np.percentile(means, [2.5, 97.5])
    return float(lo), float(hi)


def summarize(results: list[dict]) -> dict:
    """Combine per-group results into overall and per-family summaries.

    Each result has: key, program [B], baseline [B], curve_program [B, k],
    curve_baseline [B, k], failed (int).
    """
    out: dict = {"by_family": {}}
    keys = sorted({r["key"] for r in results})
    for key in keys:
        rs = [r for r in results if r["key"] == key]
        diffs = [r["program"] - r["baseline"] for r in rs]
        ci = bootstrap_ci(diffs)
        out["by_family"][key] = {
            "program": _r(np.mean([r["program"].mean() for r in rs])),
            "baseline": _r(np.mean([r["baseline"].mean() for r in rs])),
            "diff": _r(np.mean([d.mean() for d in diffs])),
            "ci95": [_r(ci[0]), _r(ci[1])],
            "curve_program": [_r(v) for v in np.mean([r["curve_program"].mean(0) for r in rs], 0)],
            "curve_baseline": [_r(v) for v in np.mean([r["curve_baseline"].mean(0) for r in rs], 0)],
            "failed_streams": int(sum(r["failed"] for r in rs)),
            "streams": int(sum(len(r["program"]) for r in rs)),
        }
    diffs = [r["program"] - r["baseline"] for r in results]
    ci = bootstrap_ci(diffs)
    out["overall"] = {
        "diff": _r(np.mean([d.mean() for d in diffs])),
        "ci95": [_r(ci[0]), _r(ci[1])],
        "program": _r(np.mean([r["program"].mean() for r in results])),
        "baseline": _r(np.mean([r["baseline"].mean() for r in results])),
    }
    return out


def _r(v) -> float:
    return round(float(v), 4)

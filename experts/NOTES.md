# Experts (finished 2026-12-22)

One program with four sets of constants, written by `dev/build.py` from `dev/variants/B2.txt`:
`general.txt` (not told the family), `drift.txt`, `recurring.txt`, `basis.txt`.
It is an online Bayesian linear learner that detects changes by comparing the current rule, a
fresh rule and up to five stored rules. All four fit the caps at every pool size.

## Final score

Held-out seeds 505,606,707,808, scored once through `episode.score_hidden` (`dev/final.json`).
Difference from tuned NN+GD, no failed streams:

| program | drift class | drift reg | recurring class | recurring reg | basis class | basis reg | overall |
|---|---|---|---|---|---|---|---|
| general | +0.086 | +0.274 | +0.144 | +0.336 | +0.113 | +0.257 | **+0.2016** |
| drift | +0.088 | +0.279 | +0.072 | +0.269 | +0.112 | +0.258 | +0.1795 |
| recurring | +0.074 | +0.240 | +0.147 | +0.339 | +0.113 | +0.257 | +0.1948 |
| basis | +0.079 | +0.246 | +0.074 | +0.272 | +0.116 | +0.261 | +0.1744 |
| Fable 5.2 best | +0.065 | +0.203 | +0.097 | +0.264 | +0.089 | +0.190 | +0.1514 |

Each family expert is best on its own family, but only by 0.002 to 0.004 over general.

## Seeds

- Tuning: 9001-9004. Checking the choice: 9005-9008 (general beat the draft by 0.0035, 70 of 72 groups).
- Comparing source programs: 4242,101,202,303,404.
- 505,606,707,808 are now used. Do not tune against them; pick new seeds for the next final score.

## Files

- `general_draft.txt`: the untuned draft (same as `dev/variants/B2.txt`), kept for reference.
- `sources/`: best program per episode of the Opus 5.6 max run, unmodified. Over the compute cap at 32->5.
- `dev/sweep.py` (cached runner), `round1.py`, `round2.py`, `build.py`, `confirm.py`, `final.py`: the tuning, in order.
- `dev/oat.py`, `var.py`, `varb.py`, `fit.py`, `fresh.py`, `diag.py`: earlier scripts, kept as a record.
  Some expect files from a deleted scratch folder and will not run as they are.
- Tests: `tests/test_experts.py`.

Tried, no gain: a learned switching rhythm (B3, B4). Separate class and reg constants were not built:
in the sweeps, the same values suited both kinds.

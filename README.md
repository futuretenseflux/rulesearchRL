---
title: RuleSearchRL
emoji: 🧬
colorFrom: indigo
colorTo: green
sdk: docker
pinned: false
app_port: 8000
base_path: /web
tags:
  - openenv
  - program-search
  - meta-learning
---

# RuleSearchRL: search for learning rules that keep up when the task changes

**[See how it works](https://futuretenseflux.github.io/rulesearchRL/)**, with diagrams and instructions.

The Python package is named `searchrl`.

An [OpenEnv](https://github.com/meta-pytorch/OpenEnv) environment in which an
agent writes **learners**: single programs that contain a model, the rule that
trains it, and any memory it uses. Each learner runs online on non-stationary
streams and is scored against a **tuned two-layer network trained by SGD**
(NN+GD) under the same state and compute budget. The reward is the
improvement on hidden tasks.

It is meant both as a benchmark (how much does a model help the search?) and
as an RL environment for training models to do this kind of research.

## The learner interface

A learner is restricted Python, parsed into a safe interpreter and never
executed as Python:

```python
N = 32
LR = 0.03

STATE = {"W1": (N, d_in), "W2": (d_out, N), "h": (N,), "x_prev": (d_in,), "y_prev": (d_out,)}

def init(S):
    S.W1 = normal(N, d_in) / sqrt(d_in)

def step(S, x, f):          # x: current input; f: target for the previous step
    e = f - where(is_class, softmax(S.y_prev), S.y_prev)
    dh = (transpose(S.W2) @ e) * (S.h > 0)
    S.W2 += LR * outer(e, S.h)
    S.W1 += LR * outer(dh, S.x_prev)
    S.h = relu(S.W1 @ x)
    S.y_prev = S.W2 @ S.h
    S.x_prev = x
    return S.y_prev         # prediction for the current input
```

That is the seed: NN+GD with backprop written out by hand. There is no
gradient op, so any learning rule must be written out. The interpreter has
about 40 ops: elementwise maths, matrix products, reductions, and memory ops
(`push` for a FIFO buffer, `attend` for reading by content).

Rules that keep the comparison honest:

- **Delayed feedback.** The target arrives one step after the prediction, and
  a test checks there is no leak.
- **Equal budget.** State size and per-step compute are capped at NN+GD with
  width 64. `check` reports both.
- **Tuned baseline.** NN+GD is tuned per task family and kind (width, learning
  rate, squared error or cross-entropy) on the pool being scored.
- **Paired scoring.** The program and the baseline run on the same streams;
  the reward is the mean per-stream difference.
- **Hidden tasks.** The visible pool has the `drift` and `recurring` families.
  The hidden pool, used only by `submit`, has fresh seeds, other input sizes,
  and a `basis` family the agent never sees.

## Tasks

Streams come from random teacher networks whose rule changes over time:

| family | what changes |
|---|---|
| `drift` | the teacher's weights drift continuously and jump at change points |
| `recurring` | several teachers take turns in blocks and come back |
| `basis` (hidden only) | the input is seen through a rotation redrawn at change points |

Each family has classification streams (scored by accuracy) and regression
streams (scored by R²). A stream's score averages every step, so learning fast
and recovering after a change both count.

## Episode

| call | what it does | cost |
|---|---|---|
| `reset(budget=20, check_limit=50, max_calls=...)` | task text, op reference, seed program, baseline configs | |
| `check(program)` | parse errors with line numbers, caps, NaN smoke test | one check |
| `evaluate(program)` | visible-pool score vs NN+GD per family, 95% CI, learning curves | one evaluation; invalid or repeated programs are free |
| `submit(program)` | hidden-pool score; ends the episode | |

Reward is 0.0 on every step except the one that ends the episode, which
carries the submitted program's improvement over NN+GD, clipped to [-1, 1].
An episode that hits `max_calls` without a submit ends with -1.

## Quick start

```bash
pip install -e ".[dev]"
python -m searchrl.server.app --port 8000      # or: uv run --project . server
```

```python
from searchrl import SearchRLEnv, CallToolAction

with SearchRLEnv(base_url="http://localhost:8000").sync() as env:
    first = env.reset(budget=20).observation
    print(first.instructions)                       # task and op reference
    seed = first.seed_program
    print(env.call_tool("evaluate", program=seed)["overall"])
    result = env.step(CallToolAction(tool_name="submit", arguments={"program": seed}))
    print(result.reward, result.done)
```

In-process, without a server:

```python
from searchrl.server.searchrl_environment import SearchRLEnvironment
env = SearchRLEnvironment()
first = env.reset(budget=20)
obs = env.step(CallToolAction(tool_name="evaluate", arguments={"program": first.seed_program}))
print(obs.result.data["overall"])
```

The first reset tunes the baseline on the visible pool (a few seconds on a
multi-core machine) and the first submit tunes it on the hidden pool. Both are
cached on disk in `~/.cache/searchrl` (`SEARCHRL_CACHE_DIR`).

## Benchmarking a model

With [Inspect AI](https://inspect.aisi.org.uk/):

```bash
pip install -e ".[eval]"
inspect eval evals/inspect_task.py --model anthropic/claude-opus-5-5 -T budget=20 --epochs 5
```

The score is the mean episode reward. Compare it with the reference searchers
at the same budget:

```bash
python -m searchrl.run --searcher seed                  # submit the seed unchanged
python -m searchrl.run --searcher random --budget 100   # regularized evolution, random edits
python -m searchrl.run --searcher random --budget 150 --islands 16
```

## Training

The environment follows OpenEnv's `reset` / `step` / `state` contract with MCP
tools, so OpenEnv-compatible trainers (TRL, SkyRL, Unsloth and others) can use
it directly. Episodes are long and expensive compared with typical RL
environments: one `evaluate` takes about a second, one `submit` a few seconds.

## Configuration

| variable | default | meaning |
|---|---|---|
| `SEARCHRL_HIDDEN_SEED` | 4242 | seed of the hidden pool. Keep the default for reproducible numbers; set a private value for a leaderboard |
| `SEARCHRL_CACHE_DIR` | `~/.cache/searchrl` | where tuned baseline scores are cached |
| `SEARCHRL_WORKERS` | CPU count | processes used to tune the baseline |

The code is public, so the default hidden pool is hidden from the agent, not
from people.

## Layout

```
core/        plain library, no OpenEnv imports: dsl, ops, interp, tasks,
             baseline, score, episode
server/      OpenEnv environment (MCPEnvironment) and FastAPI app
searchers/   seed_only, random_mutation (reference searchers)
evals/       Inspect AI task
run.py       budget curves for reference searchers
tests/       pytest suite
```

## Results (v0.1, default hidden seed)

Random-mutation search (regularized evolution), 16 independent islands of
budget 150 each, 2400 evaluations in about 5 minutes on 16 cores. The best
visible program at each budget is scored once on the hidden pool. Scores are
the paired difference against the tuned NN+GD baseline (0 = equal).

| budget | visible | hidden | hidden 95% CI |
|---|---|---|---|
| seed | | -0.0016 | [-0.0031, -0.0000] |
| 10 | 0.0084 | -0.0106 | [-0.0250, -0.0018] |
| 50 | 0.0213 | +0.0117 | [+0.0026, +0.0269] |
| 150 | 0.0256 | +0.0270 | [+0.0182, +0.0424] |

At budget 150 the champion beats the baseline on all six hidden task kinds,
including the input-basis-change family, which the search never sees. At
budget 10 the visible gain does not transfer, so the visible/hidden split
does catch overfitting.

Hand-made sanity checks on the hidden pool:

| program | hidden | 95% CI |
|---|---|---|
| tuned baseline itself | 0.0000 | [0.0, 0.0] |
| + weight decay on W2 (1e-3) | +0.0040 | [+0.0030, +0.0049] |
| + output bias | +0.0041 | [+0.0014, +0.0074] |

The scoring is exactly fair to the baseline and resolves gains of about 0.004.

### Model benchmark (2026-12-21)

Each row is 5 episodes of the Inspect task (`evals/inspect_task.py`), budget
20 evaluations, default hidden seed. The reward is the submitted program's
paired improvement over tuned NN+GD on the hidden pool. Token counts include
cache reads, which were about 85% of the total in every run.

| model | effort | reward mean ± sd | range | evaluations used | tokens (5 episodes) | wall time |
|---|---|---|---|---|---|---|
| Sonnet 5.5 | medium | +0.021 ± 0.005 | +0.014 to +0.028 | 1–6 | 0.2M | 3 min |
| Opus 5.5 | medium | +0.093 ± 0.016 | +0.067 to +0.110 | 17–18 | 2.4M | 9 min |
| Opus 5.6 | medium | +0.113 ± 0.022 | +0.084 to +0.143 | 19–20 | 2.3M | 13 min |
| Sonnet 5.6 | high | +0.122 ± 0.048 | +0.067 to +0.160 | 20 | 5.1M | 15 min |
| Opus 5.6 | high | +0.126 ± 0.007 | +0.119 to +0.135 | 20 | 3.1M | 15 min |
| Fable 5.2 | high | +0.145 ± 0.017 | +0.125 to +0.163 | 20 | 16.8M | 78 min |

Runs at high effort used `--max-tokens 64000`; runs from Opus 5.6 medium
onward used a 5M-token cap per episode (none reached it). No episode ended in
a refusal or an error.

What the strongest programs did:

- Sonnet 5.5 stopped at the first gain, usually a linear input-to-output path
  trained with normalized LMS.
- Opus 5.5 kept the network and added a change detector (short- versus
  long-term error ratio scaling the learning rate), input-normalized step
  sizes, a linear path and biases.
- Fable 5.2 replaced the network with three linear learners at different
  speeds, mixed by recent error, plus a four-slot memory of snapshots that it
  restores when an old regime returns. This scored up to +0.30 on recurring
  regression; the cheap linear models leave room for the memory under the
  state cap.
- Sonnet 5.6 was bimodal: three episodes near +0.155 and two near +0.07,
  separated mainly by the recurring families.

A hand-written memory expert (fixed random features with four competing
readout slots) scored +0.19 on visible recurring regression but about 0 on
the hidden pool: inside the state cap the feature layer is too narrow, the
hidden pool has up to five recurring teachers, and fixed features cannot
follow the basis changes. Fable's linear design is the better use of the cap.

The general expert in `experts/general.txt`, tuned offline on other seeds, scores
+0.212 here (95% CI +0.201 to +0.227) and +0.202 on four held-out seeds, where the
best Fable 5.2 program scores +0.151. See `experts/NOTES.md`.

Every episode of every model beat the baseline, and the top three
configurations lie within +0.12 to +0.15, so this version does not yet
separate frontier models well or produce failures.

## Status

Version 0.1. Known limits:

- OpenEnv's semantic validation level expects a known optimal solution that
  reaches the maximum reward. This environment is open-ended, so
  `semantic.oracle_max` cannot pass by design. `openenv validate --level static` passes.
- Programs are fixed-depth: there is no scan over layers yet.
- Only supervised streams; RL control tasks are not included yet.

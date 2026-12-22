"""One search episode: budgets, validation, caching, and the two task pools.

An agent has three calls:

* ``check(src)``: validity, resource use and a NaN smoke test. No score.
* ``evaluate(src)``: paired score against tuned NN+GD on the visible pool.
  Costs one unit of budget. Invalid programs and repeats cost nothing.
* ``submit(src)``: paired score on the hidden pool. Ends the episode; the
  overall difference, clipped to [-1, 1], is the reward.

The baseline is NN+GD with one configuration per kind (class or reg), chosen
by a sweep on the visible pool and used unchanged on the hidden pool. The
pools and baseline scores are shared by every episode in the process and
cached on disk.
"""

from __future__ import annotations

import hashlib
import json
import os
import threading
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path

import numpy as np

from . import baseline, dsl, interp, ops, score, tasks
from .ops import ProgramError

REWARD_RANGE = (-1.0, 1.0)
DEFAULT_BUDGET = 20
DEFAULT_CHECK_LIMIT = 50
DEFAULT_HIDDEN_SEED = 4242
_CODE_FILES = ("ops.py", "dsl.py", "interp.py", "tasks.py", "score.py", "baseline.py")


def hidden_seed() -> int:
    """Seed of the hidden pool. Set SEARCHRL_HIDDEN_SEED on the server to keep it private."""
    return int(os.environ.get("SEARCHRL_HIDDEN_SEED", DEFAULT_HIDDEN_SEED))


@lru_cache(maxsize=1)
def code_version() -> str:
    """Hash of the files that determine scores, so stale caches are never reused."""
    h = hashlib.sha256()
    here = Path(__file__).parent
    for name in _CODE_FILES:
        h.update((here / name).read_bytes())
    return h.hexdigest()[:16]


def cache_dir() -> Path:
    d = Path(os.environ.get("SEARCHRL_CACHE_DIR", Path.home() / ".cache" / "searchrl"))
    d.mkdir(parents=True, exist_ok=True)
    return d


# --- running programs on groups ---------------------------------------------


@lru_cache(maxsize=64)
def _group(spec: tasks.GroupSpec) -> tasks.Group:
    return tasks.generate(spec)


@lru_cache(maxsize=256)
def _caps(d_in: int, d_out: int) -> interp.Footprint:
    return interp.dry_run(dsl.parse(baseline.reference_program()), d_in, d_out)


def validate(prog: dsl.Program, dims) -> dict:
    """Dry-run at every (d_in, d_out) and enforce the caps. Raises ProgramError."""
    worst = None
    for d_in, d_out in sorted(set(dims)):
        fp = interp.dry_run(prog, d_in, d_out)
        cap = _caps(d_in, d_out)
        where = f"at d_in={d_in}, d_out={d_out}"
        if fp.state_floats > cap.state_floats:
            raise ProgramError(
                f"state uses {fp.state_floats} floats {where}; the cap is {cap.state_floats} "
                f"(NN+GD at width {baseline.REF_WIDTH})"
            )
        if fp.step_cost > cap.step_cost:
            raise ProgramError(
                f"one step costs {fp.step_cost} multiply-adds {where}; the cap is "
                f"{cap.step_cost} (NN+GD at width {baseline.REF_WIDTH})"
            )
        ratio = max(fp.state_floats / cap.state_floats, fp.step_cost / cap.step_cost)
        if worst is None or ratio > worst[0]:
            worst = (ratio, d_in, d_out, fp, cap)
    _, d_in, d_out, fp, cap = worst
    return {
        "at": {"d_in": d_in, "d_out": d_out},
        "state_floats": fp.state_floats,
        "state_cap": cap.state_floats,
        "step_cost": fp.step_cost,
        "step_cost_cap": cap.step_cost,
    }


def run_on_group(prog: dsl.Program, spec: tasks.GroupSpec):
    g = _group(spec)
    r = interp.run(prog, g.X, g.F, spec.stream_seeds(), is_class=spec.kind == "class")
    s, c = score.stream_scores(g, r.Y, r.finite)
    return s, c, r


def _num(v) -> float | None:
    """Round for JSON; NaN and infinity become None, which JSON can carry."""
    v = float(v)
    return round(v, 4) if np.isfinite(v) else None


def _sweep_job(args):
    spec, cfg = args
    prog = dsl.parse(baseline.baseline_program(**cfg))
    s, c, _ = run_on_group(prog, spec)
    return s, c


# --- pools with a tuned baseline ----------------------------------------------


@dataclass
class Pool:
    name: str
    specs: list[tasks.GroupSpec]
    base_scores: list[np.ndarray] = field(default_factory=list)
    base_curves: list[np.ndarray] = field(default_factory=list)
    configs: dict[str, dict] = field(default_factory=dict)  # kind -> chosen config

    @property
    def dims(self):
        return [(s.d_in, s.d_out) for s in self.specs]

    def score(self, prog: dsl.Program, with_state: bool = False) -> dict:
        results, state_abs = [], {}
        for spec, bs, bc in zip(self.specs, self.base_scores, self.base_curves):
            s, c, r = run_on_group(prog, spec)
            results.append({
                "key": spec.key, "program": s, "baseline": bs,
                "curve_program": c, "curve_baseline": bc,
                "failed": int((~r.finite).sum()),
            })
            if with_state:
                for k, v in r.state.items():
                    a = np.abs(v[np.isfinite(v)])
                    state_abs.setdefault(k, []).append(float(a.mean()) if a.size else float("nan"))
        out = score.summarize(results)
        if with_state:
            out["state_mean_abs"] = {
                k: _num(np.nanmean(v) if np.isfinite(v).any() else np.nan)
                for k, v in state_abs.items()
            }
        return out


def _run_jobs(args: list) -> list:
    workers = int(os.environ.get("SEARCHRL_WORKERS", os.cpu_count() or 1))
    if workers > 1 and len(args) > 1:
        with ProcessPoolExecutor(max_workers=min(workers, len(args))) as ex:
            return list(ex.map(_sweep_job, args, chunksize=1))
    return [_sweep_job(a) for a in args]


def _cache_path(name: str, parts: list) -> Path:
    key = hashlib.sha256(json.dumps([code_version()] + parts, sort_keys=True).encode())
    return cache_dir() / f"baseline-{name}-{key.hexdigest()[:20]}.json"


def _load(path: Path, pool: Pool) -> bool:
    if not path.exists():
        return False
    data = json.loads(path.read_text())
    pool.base_scores = [np.array(x) for x in data["scores"]]
    pool.base_curves = [np.array(x) for x in data["curves"]]
    pool.configs = data["configs"]
    return True


def _save(path: Path, pool: Pool):
    path.write_text(json.dumps({
        "scores": [s.tolist() for s in pool.base_scores],
        "curves": [c.tolist() for c in pool.base_curves],
        "configs": pool.configs,
    }))


def _tune_visible(specs: list[tasks.GroupSpec]) -> Pool:
    """Sweep NN+GD on the visible pool and keep one configuration per kind.

    The baseline gets the same information as the agent: the visible tasks and
    each stream's kind (``is_class``), but not its family. The chosen
    configurations are then used unchanged on the hidden pool.
    """
    pool = Pool("visible", specs)
    path = _cache_path("visible", [s.digest() for s in specs])
    if _load(path, pool):
        return pool
    jobs = [(i, cfg) for i, s in enumerate(specs) for cfg in baseline.sweep(s.kind)]
    outs = _run_jobs([(specs[i], cfg) for i, cfg in jobs])

    # Best mean over the kind's groups, each group weighted equally.
    table: dict[tuple[str, str], list[float]] = {}
    for (i, cfg), (sc, _) in zip(jobs, outs):
        table.setdefault((specs[i].kind, json.dumps(cfg, sort_keys=True)), []).append(sc.mean())
    for (kind, cfg), vals in sorted(table.items()):
        best = pool.configs.get(kind)
        if best is None or np.mean(vals) > best["visible_mean"]:
            pool.configs[kind] = {"config": json.loads(cfg), "visible_mean": float(np.mean(vals))}
    for i, spec in enumerate(specs):
        want = pool.configs[spec.kind]["config"]
        for (j, cfg), (sc, c) in zip(jobs, outs):
            if j == i and cfg == want:
                pool.base_scores.append(sc)
                pool.base_curves.append(c)
    _save(path, pool)
    return pool


def _apply(name: str, specs: list[tasks.GroupSpec], configs: dict) -> Pool:
    """Run the configurations chosen on the visible pool on another pool."""
    pool = Pool(name, specs, configs=configs)
    path = _cache_path(name, [s.digest() for s in specs] + [configs])
    if _load(path, pool):
        return pool
    outs = _run_jobs([(s, configs[s.kind]["config"]) for s in specs])
    pool.base_scores = [sc for sc, _ in outs]
    pool.base_curves = [c for _, c in outs]
    _save(path, pool)
    return pool


_POOL_LOCK = threading.Lock()  # sessions run in threads; tune each pool once


def visible_pool() -> Pool:
    with _POOL_LOCK:
        return _visible_pool()


def hidden_pool(seed: int) -> Pool:
    with _POOL_LOCK:
        return _hidden_pool(seed)


def seed_visible_summary() -> dict:
    with _POOL_LOCK:
        return _seed_visible_summary()


@lru_cache(maxsize=4)
def _visible_pool() -> Pool:
    return _tune_visible(tasks.visible_pool())


@lru_cache(maxsize=4)
def _hidden_pool(seed: int) -> Pool:
    return _apply("hidden", tasks.hidden_pool(seed), _visible_pool().configs)


@lru_cache(maxsize=1)
def _seed_visible_summary() -> dict:
    return _visible_pool().score(dsl.parse(baseline.seed_program()))


# --- fingerprints ---------------------------------------------------------------


def fingerprint(prog: dsl.Program) -> str:
    """Hash of the program's outputs on short fixed streams.

    Programs with the same fingerprint are treated as the same program for
    ``evaluate``. A collision can only return a stale visible score; ``submit``
    always runs fresh.
    """
    h = hashlib.sha256()
    for spec in tasks.fingerprint_pool():
        g = _group(spec)
        r = interp.run(prog, g.X, g.F, spec.stream_seeds(), is_class=spec.kind == "class")
        h.update(np.round(np.nan_to_num(r.Y, nan=9e9, posinf=8e9, neginf=-8e9), 6).tobytes())
    return h.hexdigest()


# --- the episode ------------------------------------------------------------------


@dataclass
class Episode:
    budget: int = DEFAULT_BUDGET
    check_limit: int = DEFAULT_CHECK_LIMIT
    max_calls: int | None = None
    hidden_seed: int = field(default_factory=hidden_seed)

    def __post_init__(self):
        if self.max_calls is None:
            self.max_calls = 10 * self.budget + self.check_limit + 20
        self.evals_used = 0
        self.checks_used = 0
        self.calls = 0
        self.done = False
        self.reward: float | None = None
        self.best: dict | None = None  # best visible result so far
        self.history: list[dict] = []
        self._cache: dict[str, dict] = {}
        self.visible = visible_pool()

    # Every tool call goes through here, so the call limit always applies.
    def _tick(self) -> dict | None:
        if self.done:
            return {"ok": False, "error": "the episode is over"}
        self.calls += 1
        if self.calls > self.max_calls:
            self.done = True
            self.reward = REWARD_RANGE[0]
            return {"ok": False, "error": f"call limit {self.max_calls} reached without "
                    f"a submit; the episode ends with reward {self.reward}"}
        return None

    def _budget(self) -> dict:
        return {"evaluations_left": self.budget - self.evals_used,
                "checks_left": self.check_limit - self.checks_used}

    def check(self, source: str) -> dict:
        if (stop := self._tick()) is not None:
            return stop
        if self.checks_used >= self.check_limit:
            return {"ok": False, "error": "no checks left", **self._budget()}
        self.checks_used += 1
        try:
            prog = dsl.parse(source)
            resources = validate(prog, self.visible.dims + [(s.d_in, s.d_out) for s in tasks.smoke_pool()])
        except ProgramError as e:
            return {"ok": False, "error": str(e), **self._budget()}
        bad, mags = 0, []
        for spec in tasks.smoke_pool():
            g = _group(spec)
            r = interp.run(prog, g.X, g.F, spec.stream_seeds(), is_class=spec.kind == "class")
            bad += int((~r.finite).sum())
            a = np.abs(r.Y[np.isfinite(r.Y)])
            mags.append(float(a.mean()) if a.size else float("nan"))
        return {
            "ok": True,
            "resources": resources,
            "smoke_test": {"nonfinite_streams": bad,
                           "streams": sum(s.B for s in tasks.smoke_pool()),
                           "mean_abs_output": _num(np.nanmean(mags) if np.isfinite(mags).any() else np.nan)},
            **self._budget(),
        }

    def evaluate(self, source: str) -> dict:
        if (stop := self._tick()) is not None:
            return stop
        t0 = time.time()
        try:
            prog = dsl.parse(source)
            resources = validate(prog, self.visible.dims)
            fp = fingerprint(prog)
        except ProgramError as e:
            return {"ok": False, "error": str(e), "charged": False, **self._budget()}
        if fp in self._cache:
            return {**self._cache[fp], "cached": True, "charged": False, **self._budget()}
        if self.evals_used >= self.budget:
            return {"ok": False, "error": "no evaluations left; call submit",
                    "charged": False, **self._budget()}
        self.evals_used += 1
        summary = self.visible.score(prog, with_state=True)
        result = {"ok": True, **summary, "resources": resources}
        self._cache[fp] = result
        self.history.append({"diff": summary["overall"]["diff"], "source": source})
        if self.best is None or summary["overall"]["diff"] > self.best["diff"]:
            self.best = {"diff": summary["overall"]["diff"], "source": source}
        return {**result, "cached": False, "charged": True,
                "seconds": round(time.time() - t0, 2), **self._budget()}

    def submit(self, source: str) -> dict:
        if (stop := self._tick()) is not None:
            return stop
        hidden = hidden_pool(self.hidden_seed)
        try:
            prog = dsl.parse(source)
            validate(prog, hidden.dims)
        except ProgramError as e:
            return {"ok": False, "error": f"{e} (nothing was submitted; fix it and submit again)",
                    **self._budget()}
        summary = hidden.score(prog)
        lo, hi = REWARD_RANGE
        self.reward = float(np.clip(summary["overall"]["diff"], lo, hi))
        self.done = True
        return {"ok": True, "reward": self.reward, "hidden": summary}


def score_hidden(source: str, seed: int | None = None) -> dict:
    """Score a program on the hidden pool outside any episode (for offline analysis)."""
    hidden = hidden_pool(hidden_seed() if seed is None else seed)
    prog = dsl.parse(source)
    validate(prog, hidden.dims)
    return hidden.score(prog)


def task_description() -> str:
    """Instructions and language reference shown to the agent at reset."""
    return DESCRIPTION.format(ops=ops.reference(), ref_width=baseline.REF_WIDTH)


DESCRIPTION = """\
# searchrl: find a learning algorithm that beats NN+GD

You write a *learner*: one program that holds a model, the rule that trains
it, and any memory it needs. It runs online on streams of (input, target)
pairs whose underlying rule changes over time. At every step it must predict
the target for the current input; the true target is revealed one step later.

Your program is scored against a two-layer network trained by SGD (NN+GD)
on the same streams, under the same state and compute budget. NN+GD's width,
learning rate and loss were tuned on the visible tasks, one setting for class
streams and one for reg streams, and the same settings are used on the hidden
tasks. The
reward is how much better it predicts, averaged over hidden tasks you never
see. Higher is better; 0 means "as good as NN+GD".

## Program format

Restricted Python. It is parsed, never executed as Python.

```python
N = 32        # module level: number constants only
LR = 0.03

STATE = {{                    # tensors that persist between steps
    "W": (d_out, d_in),      # shapes from constants, d_in, d_out, integers
    "x_prev": (d_in,),       # (1 or 2 dimensions; +, * and // allowed)
}}

def init(S):                 # runs once; all state starts at zero
    S.W = normal(d_out, d_in) / sqrt(d_in)

def step(S, x, f):           # called once per time step
    e = f - S.W @ S.x_prev   # x: input [d_in]
    S.W += LR * outer(e, S.x_prev)  # f: target for the PREVIOUS step's
    S.x_prev = x             #    input [d_out]; zeros on the first step
    return S.W @ x           # return the prediction [d_out]
```

Rules:
- `step` bodies are straight-line code: assignments, `+=` `-=` `*=` `/=`,
  then exactly one final `return`. No loops, `if`, lists, indexing or imports.
- Local variables last for one step. Only `S.<name>` persists.
- Operators: `+ - * /`, `@` (matrix/vector product), `** 2`, unary `-`, and
  comparisons `> < >= <=` which give 1.0 or 0.0. Elementwise ops broadcast
  like NumPy.
- There is no gradient op: any learning rule must be written out.

## Ops

{ops}
## Tasks

- `class` streams: f is a one-hot label; your prediction is scored by
  whether its largest entry is the correct class (accuracy).
- `reg` streams: f is a real vector; your prediction is scored by R^2.
- One program runs on both kinds. The constant `is_class` is 1.0 on class
  streams and 0.0 on reg streams, e.g. `where(is_class, softmax(y), y)`.
- Families: `drift` (the rule drifts and sometimes jumps), `recurring`
  (several rules take turns and come back). The hidden pool adds another
  kind of change and other input sizes (d_in 4 to 32, d_out 1 to 5).
- A stream's score is the average over all its steps, so learning fast and
  recovering quickly after a change both count.

## Budget and caps

- State may hold at most as many floats as NN+GD at width {ref_width}, and
  one step may cost at most as much as its step. `check` reports both.
- A stream whose predictions become NaN or infinite gets the worst score.

## Tools

- `check(program)`: validity, resource use, NaN smoke test. No score.
- `evaluate(program)`: scores on the visible pool, per family, against
  tuned NN+GD, with 95% intervals and learning curves. Uses one evaluation;
  invalid or repeated programs are free.
- `submit(program)`: final answer, scored on the hidden pool. Ends the
  episode. Submit before you run out of calls.
"""

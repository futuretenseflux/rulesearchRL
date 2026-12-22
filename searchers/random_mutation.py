"""Regularized evolution (Real et al. 2019) with random AST edits, no model.

Each iteration samples a tournament from the population, mutates its best
member, evaluates the child and retires the oldest member. The champion is the
best program by visible score, and it is what gets submitted.

Mutations act on the program's Python AST:

* const:  scale a number by exp(N(0, 0.5)), or by 10 or 1/10 (30% of the
          time); integer sizes double or halve
* op:     swap a function for another of the same kind, or swap + - * /
* delete: drop a statement from ``step`` (never the return)
* insert: add a statement that transforms an existing value, with a
          constant drawn log-uniformly from [1e-4, 1]
* arg:    replace one operand with another value the function has computed

Most mutants are invalid or behave like their parent; ``evaluate`` charges
nothing for either, so the budget counts only genuinely new programs.
"""

from __future__ import annotations

import ast
import collections
import copy

import numpy as np

from . import LocalEnv, Trace

UNARY = ["relu", "tanh", "sigmoid", "abs", "sign", "square", "neg", "softmax", "normalize"]
BINARY = ["add", "sub", "mul", "div", "minimum", "maximum"]
BINOPS = [ast.Add, ast.Sub, ast.Mult, ast.Div]
INSERTS = [
    "{v} = {v} * {c}",
    "{v} = {v} + {c} * {w}",
    "{v} = {v} * {w}",
    "{v} = tanh({v})",
    "{v} = clip({v}, -{c}, {c})",
    "{v} = normalize({v})",
    "{v} = {v} - {c} * {v}",
]


def _funcs(tree):
    return {n.name: n for n in tree.body if isinstance(n, ast.FunctionDef)}


def _values(fn) -> list[str]:
    """Names of values a function assigns: locals and S.<state>."""
    out = []
    for s in fn.body:
        if isinstance(s, (ast.Assign, ast.AugAssign)):
            t = s.targets[0] if isinstance(s, ast.Assign) else s.target
            out.append(ast.unparse(t))
    return sorted(set(out)) or ["x"]


def _const(tree, rng):
    nums = [n for n in ast.walk(tree)
            if isinstance(n, ast.Constant) and type(n.value) in (int, float) and n.value != 0]
    if not nums:
        return False
    n = nums[rng.integers(len(nums))]
    if type(n.value) is int:
        n.value = max(1, int(n.value * 2) if rng.random() < 0.5 else int(n.value // 2))
    elif rng.random() < 0.3:
        n.value = float(f"{n.value * (10.0 if rng.random() < 0.5 else 0.1):.4g}")
    else:
        n.value = float(f"{n.value * float(np.exp(rng.normal(0, 0.5))):.4g}")
    return True


def _op(tree, rng):
    sites = [n for n in ast.walk(tree)
             if (isinstance(n, ast.Call) and isinstance(n.func, ast.Name)
                 and n.func.id in UNARY + BINARY) or isinstance(n, ast.BinOp)
             and type(n.op) in BINOPS]
    if not sites:
        return False
    n = sites[rng.integers(len(sites))]
    if isinstance(n, ast.BinOp):
        n.op = BINOPS[rng.integers(len(BINOPS))]()
    else:
        pool = UNARY if n.func.id in UNARY else BINARY
        n.func.id = pool[rng.integers(len(pool))]
    return True


def _delete(tree, rng):
    step = _funcs(tree)["step"]
    idx = [i for i, s in enumerate(step.body) if not isinstance(s, ast.Return)]
    if len(idx) < 2:
        return False
    del step.body[idx[rng.integers(len(idx))]]
    return True


def _insert(tree, rng):
    step = _funcs(tree)["step"]
    vals = _values(step)
    v, w = vals[rng.integers(len(vals))], vals[rng.integers(len(vals))]
    c = f"{10 ** rng.uniform(-4, 0):.3g}"  # log-uniform: no favoured scale
    stmt = ast.parse(INSERTS[rng.integers(len(INSERTS))].format(v=v, w=w, c=c)).body[0]
    pos = int(rng.integers(len(step.body)))  # before the return
    step.body.insert(pos, stmt)
    return True


def _arg(tree, rng):
    step = _funcs(tree)["step"]
    vals = _values(step) + ["x", "f"]
    sites = []
    for s in step.body:
        for n in ast.walk(s.value if hasattr(s, "value") else s):
            if isinstance(n, ast.Call):
                sites += [(n, i) for i, a in enumerate(n.args)
                          if isinstance(a, (ast.Name, ast.Attribute))]
    if not sites:
        return False
    call, i = sites[rng.integers(len(sites))]
    call.args[i] = ast.parse(vals[rng.integers(len(vals))], mode="eval").body
    return True


MUTATIONS = [_const, _const, _op, _delete, _insert, _insert, _arg]


def mutate(src: str, rng: np.random.Generator, tries: int = 10) -> str:
    tree = ast.parse(src)
    for _ in range(tries):
        t = copy.deepcopy(tree)
        if MUTATIONS[rng.integers(len(MUTATIONS))](t, rng):
            out = ast.unparse(ast.fix_missing_locations(t))
            if out != ast.unparse(tree):
                return out
    return src


def search(budget: int = 100, seed: int = 0, population: int = 12, tournament: int = 4,
           **reset_options) -> Trace:
    rng = np.random.default_rng(seed)
    reset_options.setdefault("max_calls", 60 * budget + 100)
    env = LocalEnv(budget=budget, **reset_options)
    trace = Trace()
    seed_src = env.first.seed_program
    pop: collections.deque[tuple[float, str]] = collections.deque()
    best = (-np.inf, seed_src)

    def evaluate(src: str):
        nonlocal best
        res = env.call("evaluate", src)
        if not res.get("ok"):
            trace.invalid += 1
            return None
        if res.get("cached"):
            trace.cached += 1
            return None
        trace.evaluations += 1
        diff = res["overall"]["diff"]
        if diff > best[0]:
            best = (diff, src)
            trace.champions.append((trace.evaluations, diff, src))
        return diff

    d = evaluate(seed_src)
    if d is not None:
        pop.append((d, seed_src))
    while trace.evaluations < budget and not env.done:
        if len(pop) < population:
            parent = seed_src if not pop else pop[rng.integers(len(pop))][1]
        else:
            idx = rng.choice(len(pop), size=min(tournament, len(pop)), replace=False)
            parent = max((pop[i] for i in idx), key=lambda p: p[0])[1]
        child = mutate(parent, rng)
        d = evaluate(child)
        if d is None:
            continue
        pop.append((d, child))
        if len(pop) > population:
            pop.popleft()

    if not env.done:
        res = env.call("submit", best[1])
        trace.reward, trace.submitted = res.get("reward"), best[1]
    else:
        trace.reward = env.reward
    return trace

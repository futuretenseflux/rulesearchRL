"""Procedural non-stationary streams.

Every stream is produced by a *teacher*: a random one-hidden-layer tanh
network. Inputs are i.i.d. N(0, I) within a regime, so the previous label says
nothing about the next one beyond what the current regime implies.

Families:

* ``drift``: the teacher's weights rotate continuously towards a fresh random
  teacher, and at a few change points jump to a new one.
* ``recurring``: a few fixed teachers take turns in blocks, and each returns
  later, so remembering an old regime pays off.
* ``basis``: one fixed teacher, but the learner sees the input through a random
  rotation that is redrawn at change points.

Kinds:

* ``class``: the target is a one-hot label, the argmax of the teacher's output
  (centred so classes are roughly balanced). Scored by accuracy.
* ``reg``: the target is the teacher's output standardised to unit variance,
  plus N(0, 0.1^2) noise. Scored by R^2.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass

import numpy as np

HIDDEN = 16
FAMILIES = ("drift", "recurring", "basis")
KINDS = ("class", "reg")


@dataclass(frozen=True)
class GroupSpec:
    """A batch of streams sharing family, kind, dimensions and length."""

    family: str
    kind: str
    d_in: int
    d_out: int
    T: int
    B: int
    seed: int
    changes: int = 3  # change points (drift, basis) or teachers (recurring)

    @property
    def key(self) -> str:
        return f"{self.family}/{self.kind}"

    def stream_seeds(self) -> list[int]:
        """Seeds for the program's own random ops, one per stream."""
        return [_mix(self.seed, "prog", b) for b in range(self.B)]

    def digest(self) -> str:
        return hashlib.sha256(json.dumps(asdict(self), sort_keys=True).encode()).hexdigest()


@dataclass
class Group:
    spec: GroupSpec
    X: np.ndarray  # [B, T, d_in]
    F: np.ndarray  # [B, T, d_out] targets (one-hot for class)
    labels: np.ndarray | None  # [B, T] class indices, or None for reg
    change_points: list[list[int]]  # per stream


def _mix(*parts) -> int:
    h = hashlib.sha256(repr(parts).encode()).digest()
    return int.from_bytes(h[:8], "little")


class _Teacher:
    def __init__(self, rng, d_in, d_out):
        self.A = rng.standard_normal((HIDDEN, d_in)) / np.sqrt(d_in)
        self.b = 0.5 * rng.standard_normal(HIDDEN)
        self.C = rng.standard_normal((d_out, HIDDEN)) / np.sqrt(HIDDEN)


def _forward(A, b, C, X):
    """X [T, d_in]; A, b, C either fixed or per-step ([T, ...])."""
    if A.ndim == 3:
        H = np.tanh(np.einsum("thd,td->th", A, X) + b)
        return np.einsum("toh,th->to", C, H)
    return np.tanh(X @ A.T + b) @ C.T


def _blend(t0: _Teacher, t1: _Teacher, theta):
    """Rotate parameters from t0 towards t1; theta [T] in radians keeps the scale."""
    c, s = np.cos(theta), np.sin(theta)
    A = c[:, None, None] * t0.A + s[:, None, None] * t1.A
    b = c[:, None] * t0.b + s[:, None] * t1.b
    C = c[:, None, None] * t0.C + s[:, None, None] * t1.C
    return A, b, C


def _segments(rng, T, k):
    """k change points, spaced at least T / (2(k+1)) apart, as sorted indices."""
    if k == 0:
        return []
    gap = T // (2 * (k + 1))
    free = T - gap * (k + 1)
    cuts = np.sort(rng.choice(free, size=k, replace=False))
    return [int(c + gap * (i + 1)) for i, c in enumerate(cuts)]


def _stream(spec: GroupSpec, b: int):
    rng = np.random.default_rng(_mix(spec.seed, "stream", b))
    T, d_in, d_out = spec.T, spec.d_in, spec.d_out
    X = rng.standard_normal((T, d_in))
    bounds = []

    if spec.family == "drift":
        bounds = _segments(rng, T, spec.changes)
        edges = [0] + bounds + [T]
        out = np.empty((T, d_out))
        for s, e in zip(edges[:-1], edges[1:]):
            t0, t1 = _Teacher(rng, d_in, d_out), _Teacher(rng, d_in, d_out)
            theta = np.linspace(0.0, np.pi / 4, e - s, endpoint=False)
            A, bb, C = _blend(t0, t1, theta)
            out[s:e] = _forward(A, bb, C, X[s:e])
        ref = [_Teacher(rng, d_in, d_out)]  # for centring only
    elif spec.family == "recurring":
        k = max(2, spec.changes)
        teachers = [_Teacher(rng, d_in, d_out) for _ in range(k)]
        n_blocks = 3 * k
        order = []
        while len(order) < n_blocks:
            perm = list(rng.permutation(k))
            if order and perm[0] == order[-1]:
                perm.reverse()
            order += perm
        order = order[:n_blocks]
        edges = np.linspace(0, T, n_blocks + 1).astype(int)
        bounds = [int(e) for e in edges[1:-1]]
        out = np.empty((T, d_out))
        for i, (s, e) in enumerate(zip(edges[:-1], edges[1:])):
            t = teachers[order[i]]
            out[s:e] = _forward(t.A, t.b, t.C, X[s:e])
        ref = teachers
    elif spec.family == "basis":
        bounds = _segments(rng, T, spec.changes)
        edges = [0] + bounds + [T]
        t = _Teacher(rng, d_in, d_out)
        out = np.empty((T, d_out))
        for s, e in zip(edges[:-1], edges[1:]):
            Q, _ = np.linalg.qr(rng.standard_normal((d_in, d_in)))
            out[s:e] = _forward(t.A, t.b, t.C, X[s:e] @ Q.T)
        ref = [t]
    else:
        raise ValueError(f"unknown family {spec.family!r}")

    # Centre (class) or standardise (reg) using the teachers' output statistics
    # on fresh inputs, so the targets carry no stream-specific bias.
    probe = rng.standard_normal((2000, d_in))
    stats = np.concatenate([_forward(r.A, r.b, r.C, probe) for r in ref])
    if spec.kind == "class":
        logits = out - stats.mean(0)
        labels = logits.argmax(1)
        F = np.eye(d_out)[labels]
    else:
        F = (out - stats.mean(0)) / (stats.std(0) + 1e-8)
        F = F + 0.1 * rng.standard_normal(F.shape)
        labels = None
    return X, F, labels, bounds


def generate(spec: GroupSpec) -> Group:
    parts = [_stream(spec, b) for b in range(spec.B)]
    X = np.stack([p[0] for p in parts])
    F = np.stack([p[1] for p in parts])
    labels = np.stack([p[2] for p in parts]) if spec.kind == "class" else None
    return Group(spec, X, F, labels, [p[3] for p in parts])


# --- pools -------------------------------------------------------------------

VISIBLE_SEED = 20261221


def visible_pool(seed: int = VISIBLE_SEED) -> list[GroupSpec]:
    """Shown to the agent through ``evaluate``. Families drift and recurring only."""
    rng = np.random.default_rng(seed)
    specs = []
    for family in ("drift", "recurring"):
        for kind, dims in (("class", [(8, 3), (16, 4)]), ("reg", [(8, 1), (16, 2)])):
            for d_in, d_out in dims:
                specs.append(
                    GroupSpec(family, kind, d_in, d_out, T=800, B=16,
                              seed=int(rng.integers(2**62)), changes=3)
                )
    return specs


def hidden_pool(seed: int) -> list[GroupSpec]:
    """Used only by ``submit``. Fresh seeds, wider dimensions and change rates,
    and the ``basis`` family, which the agent never sees."""
    rng = np.random.default_rng(seed)
    specs = []
    for family in FAMILIES:
        for kind, dims in (("class", [(4, 2), (24, 3), (32, 5)]),
                           ("reg", [(4, 1), (24, 2), (32, 3)])):
            for d_in, d_out in dims:
                specs.append(
                    GroupSpec(family, kind, d_in, d_out,
                              T=int(rng.choice([1000, 1500])), B=12,
                              seed=int(rng.integers(2**62)),
                              changes=int(rng.integers(2, 6)))
                )
    return specs


def fingerprint_pool() -> list[GroupSpec]:
    """Short streams used only to detect programs that behave identically."""
    return [
        GroupSpec("drift", "class", 6, 3, T=64, B=2, seed=7, changes=1),
        GroupSpec("recurring", "reg", 5, 2, T=64, B=2, seed=11, changes=2),
    ]


def smoke_pool() -> list[GroupSpec]:
    """Tiny streams for ``check``: catches NaNs and crashes, gives no score."""
    return [
        GroupSpec("drift", "class", 8, 3, T=100, B=2, seed=3, changes=1),
        GroupSpec("recurring", "reg", 8, 1, T=100, B=2, seed=5, changes=2),
    ]

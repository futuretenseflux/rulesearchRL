"""The NN+GD baseline, written in the program language.

The seed shown to agents is ``seed_program()``. The baseline that agents are
scored against is the best of the sweep for each task kind (class, reg),
chosen on the visible pool and used unchanged on the hidden pool, so the
baseline has the same information as the agent.
"""

from __future__ import annotations

from itertools import product

# Hidden width used for the state and compute caps. Every swept width is at or
# below it, so the tuned baseline always fits inside the caps.
REF_WIDTH = 64

TEMPLATE = '''"""Seed: a two-layer network trained online by SGD, backprop written out by hand."""

N = {n}        # hidden width
LR = {lr}     # learning rate

STATE = {{
    "W1": (N, d_in),
    "W2": (d_out, N),
    "h": (N,),
    "x_prev": (d_in,),
    "y_prev": (d_out,),
}}


def init(S):
    S.W1 = normal(N, d_in) / sqrt(d_in)
    S.W2 = zeros(d_out, N)


def step(S, x, f):
    # 1. learn: f is the target for the prediction made on the previous step
    e = f - {out}
    dh = (transpose(S.W2) @ e) * (S.h > 0)
    S.W2 += LR * outer(e, S.h)
    S.W1 += LR * outer(dh, S.x_prev)
    # 2. predict
    S.h = relu(S.W1 @ x)
    y = S.W2 @ S.h
    S.x_prev = x
    S.y_prev = y
    return y
'''

LOSSES = {
    "mse": "S.y_prev",  # squared-error gradient
    "ce": "softmax(S.y_prev)",  # cross-entropy gradient through a softmax
    # The seed: cross-entropy on class streams, squared error on reg streams.
    "auto": "where(is_class, softmax(S.y_prev), S.y_prev)",
}

SWEEP_WIDTHS = (16, 32, 64)
SWEEP_LRS = (0.01, 0.03, 0.1)


def baseline_program(n: int = 32, lr: float = 0.03, loss: str = "auto") -> str:
    return TEMPLATE.format(n=n, lr=lr, out=LOSSES[loss])


def seed_program() -> str:
    return baseline_program()


def reference_program() -> str:
    """The program whose footprint sets the state and compute caps."""
    return baseline_program(n=REF_WIDTH, loss="auto")  # the costliest variant


def sweep(kind: str) -> list[dict]:
    """Baseline configurations tried for a task kind."""
    losses = ("mse", "ce") if kind == "class" else ("mse",)
    return [
        {"n": n, "lr": lr, "loss": loss}
        for n, lr, loss in product(SWEEP_WIDTHS, SWEEP_LRS, losses)
    ]

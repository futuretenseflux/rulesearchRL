import numpy as np
import pytest

from searchrl.core import baseline, dsl, interp
from searchrl.core.episode import validate
from searchrl.core.ops import ProgramError

MINIMAL = """
STATE = {"w": (d_out, d_in)}

def init(S):
    pass

def step(S, x, f):
    return S.w @ x
"""


def test_seed_parses_and_dry_runs():
    prog = dsl.parse(baseline.seed_program())
    fp = interp.dry_run(prog, 8, 3)
    assert fp.state_floats == 32 * 8 + 3 * 32 + 32 + 8 + 3
    assert fp.step_cost > 0


@pytest.mark.parametrize(
    "bad, message",
    [
        ("import os\n" + MINIMAL, "module level"),
        (MINIMAL.replace("return S.w @ x", "for i in x:\n        pass\n    return S.w @ x"), "For"),
        (MINIMAL.replace("return S.w @ x", "if x:\n        pass\n    return S.w @ x"), "If"),
        (MINIMAL.replace("return S.w @ x", "return S.w.__class__"), "not allowed"),
        (MINIMAL.replace("return S.w @ x", "return x[0]"), "Subscript"),
        (MINIMAL.replace("return S.w @ x", "return eval('1')"), "unknown function"),
        (MINIMAL.replace("return S.w @ x", "return open('/etc/passwd')"), "unknown function"),
        (MINIMAL.replace("return S.w @ x", "return (lambda: x)()"), "unknown function"),
        (MINIMAL.replace("return S.w @ x", "return softmax(a=x)"), "keyword"),
        (MINIMAL.replace("return S.w @ x", "return [x]"), "List"),
        (MINIMAL.replace("return S.w @ x", "return x ** 3"), r"\*\* 2"),
        (MINIMAL.replace("return S.w @ x", "return y"), "unknown name"),
        (MINIMAL.replace("return S.w @ x", "S.v = x\n    return S.w @ x"), "not declared"),
        (MINIMAL.replace("return S.w @ x", "__x = x\n    return S.w @ x"), "underscore"),
        (MINIMAL.replace("return S.w @ x", "x = x\n    return S.w @ x"), "cannot assign"),
        (MINIMAL.replace("def step(S, x, f):", "def step(S, x):"), "exactly"),
        (MINIMAL.replace("    return S.w @ x", "    y = 1"), "must end with"),
        ("N = len('a')\n" + MINIMAL, "number literal"),
        (MINIMAL.replace('"w": (d_out, d_in)', '"w": (d_out, M)'), "unknown dimension"),
    ],
)
def test_forbidden_constructs_rejected(bad, message):
    with pytest.raises(ProgramError, match=message):
        dsl.parse(bad)


def test_shape_errors_name_the_line():
    src = MINIMAL.replace("return S.w @ x", "return x @ S.w")
    prog = dsl.parse(src)
    with pytest.raises(ProgramError, match=r"line 8: vecmat"):
        interp.dry_run(prog, 4, 2)


def test_return_shape_checked():
    prog = dsl.parse(MINIMAL.replace("return S.w @ x", "return x"))
    with pytest.raises(ProgramError, match="shape \\(2,\\)"):
        interp.dry_run(prog, 4, 2)


def test_oversized_intermediate_rejected_before_allocation():
    src = MINIMAL.replace("return S.w @ x", "big = outer(ones(60000), ones(60000))\n    return S.w @ x")
    prog = dsl.parse(src)
    with pytest.raises(ProgramError, match="more than"):
        interp.dry_run(prog, 4, 2)


def test_caps_enforced():
    over = baseline.baseline_program(n=baseline.REF_WIDTH + 1)
    with pytest.raises(ProgramError, match="state uses"):
        validate(dsl.parse(over), [(8, 3)])
    at_cap = baseline.reference_program()
    validate(dsl.parse(at_cap), [(8, 3), (32, 5)])
    costly = MINIMAL.replace(
        "return S.w @ x",
        "z = outer(x, x)\n" + "    z = z * z\n" * 400 + "    return S.w @ x",
    )
    with pytest.raises(ProgramError):
        validate(dsl.parse(costly), [(8, 3)])


def test_batched_run_matches_streams_run_one_at_a_time():
    src = baseline.seed_program().replace(
        "y = S.W2 @ S.h", "y = S.W2 @ S.h + 0.01 * normal(d_out)"
    )
    prog = dsl.parse(src)
    rng = np.random.default_rng(1)
    B, T, d_in, d_out = 4, 60, 5, 3
    X = rng.standard_normal((B, T, d_in))
    F = rng.standard_normal((B, T, d_out))
    seeds = [11, 12, 13, 14]
    full = interp.run(prog, X, F, seeds)
    for b in range(B):
        one = interp.run(prog, X[b : b + 1], F[b : b + 1], seeds[b : b + 1])
        np.testing.assert_allclose(full.Y[b], one.Y[0], rtol=1e-10, atol=1e-12)


def test_augassign_and_matmul_operator_match_ops():
    a = MINIMAL.replace(
        "return S.w @ x", "S.w += 0.1 * outer(f, x)\n    return S.w @ x"
    )
    b = MINIMAL.replace(
        "return S.w @ x", "S.w = add(S.w, mul(0.1, outer(f, x)))\n    return matvec(S.w, x)"
    )
    rng = np.random.default_rng(0)
    X, F = rng.standard_normal((2, 30, 4)), rng.standard_normal((2, 30, 2))
    ya = interp.run(dsl.parse(a), X, F, [0, 1]).Y
    yb = interp.run(dsl.parse(b), X, F, [0, 1]).Y
    np.testing.assert_array_equal(ya, yb)


def test_memory_ops():
    src = """
K = 4
STATE = {"keys": (K, d_in), "vals": (K, d_out), "x_prev": (d_in,)}

def init(S):
    pass

def step(S, x, f):
    S.keys = push(S.keys, S.x_prev)
    S.vals = push(S.vals, f)
    S.x_prev = x
    return attend(S.keys, S.vals, 10.0 * x)
"""
    prog = dsl.parse(src)
    interp.dry_run(prog, 3, 2)
    X = np.tile(np.eye(3)[None], (1, 4, 1))[:, :6]  # inputs repeat with period 3
    F = np.tile(np.eye(2)[[0, 1, 0]][None], (1, 2, 1))
    y = interp.run(prog, X, F, [0]).Y[0]
    # At t = 3 the input equals the one at t = 0 whose target is now in memory.
    assert np.argmax(y[3]) == np.argmax(F[0, 0])

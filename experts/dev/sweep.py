"""sweep.py: per-kind, per-family scores (diff vs baseline) of constant settings, cached on disk.

Class and reg streams never mix, so one run of a setting tunes both kinds.
Results go to sweep_cache.json keyed by program hash and seed; reruns are free.
"""
import hashlib, json, os, re, sys, time
os.environ.setdefault("OMP_NUM_THREADS", "1"); os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
D = Path(__file__).resolve().parent
sys.path.insert(0, str(D))
from bench import job
CACHE = D / "sweep_cache.json"
WORKERS = int(os.environ.get("SEARCHRL_WORKERS", 8))
FAM = ("drift", "recurring", "basis")


def setc(s, **kw):
    for k, v in kw.items():
        s, n = re.subn(rf"(?m)^{k} = .*$", f"{k} = {v}", s)
        assert n == 1, k
    return s


def key(src, seed):
    return hashlib.sha256(src.encode()).hexdigest()[:16] + f":{seed}"


def run(srcs, seeds, groups=range(18)):
    """{name: src} -> {name: array [seed, group]} and total failed streams."""
    from searchrl.core import episode as ep
    for s in seeds:
        ep.hidden_pool(s)
    cache = json.loads(CACHE.read_text()) if CACHE.exists() else {}
    todo = list({(key(x, s), g): (x, s, g) for x in srcs.values() for s in seeds for g in groups
                 if str(g) not in cache.get(key(x, s), {})}.items())
    with ProcessPoolExecutor(WORKERS) as ex:
        for ((k, g), _), r in zip(todo, ex.map(job, [a for _, a in todo])):
            cache.setdefault(k, {})[str(g)] = r
    CACHE.write_text(json.dumps(cache))
    return {n: np.array([[cache[key(x, s)][str(g)] if g in groups else (np.nan, 0)
                          for g in range(18)] for s in seeds]) for n, x in srcs.items()}


def cells(a):
    """[seed, group, 2] -> 3x2 table family x kind (groups are family, kind, dims in order)."""
    return a[..., 0].reshape(a.shape[0], 3, 2, 3).mean(axis=(0, 3))


def show(res, ref=None):
    print(" " * 26, *(f"{f[:5]}/{k:5s}" for k in ("class", "reg") for f in FAM), " class   reg    all")
    for n, a in res.items():
        c = cells(a) - (cells(res[ref]) if ref and n != ref else 0)
        print(f"{n:26s}", *(f"{v:+.4f}    " for v in c.T.ravel()), *(f"{v:+.4f}" for v in (*c.mean(0), c.mean())),
              f"fail {int(a[..., 1].sum())}" if a[..., 1].any() else "", flush=True)

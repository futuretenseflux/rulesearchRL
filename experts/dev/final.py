"""One-time final score on the held-out seeds through episode.score_hidden (caps enforced)."""
import os
os.environ.setdefault("OMP_NUM_THREADS", "1"); os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
import hashlib, json, sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
D = Path(__file__).resolve().parent
SEEDS = [505, 606, 707, 808]
FILES = {"general": D.parent / "general.txt", "drift": D.parent / "drift.txt", "recurring": D.parent / "recurring.txt",
         "basis": D.parent / "basis.txt", "fable best": D / "variants/fable.txt"}


def job(a):
    from searchrl.core import episode
    return episode.score_hidden(FILES[a[0]].read_text(), a[1])


if __name__ == "__main__":
    out = D / "final.json"
    if out.exists():
        sys.exit("final.json exists: the held-out seeds have already been used")
    from searchrl.core import episode
    for s in SEEDS:
        episode.hidden_pool(s)
    jobs = [(n, s) for n in FILES for s in SEEDS]
    with ProcessPoolExecutor(10) as ex:
        R = dict(zip(jobs, ex.map(job, jobs)))
    out.write_text(json.dumps({"sha256": {n: hashlib.sha256(p.read_bytes()).hexdigest() for n, p in FILES.items()},
                               "results": [{"program": n, "seed": s, **r} for (n, s), r in R.items()]}, indent=1))
    keys = sorted(R[jobs[0]]["by_family"])
    print(f"{'':11s}", *(f"{k:>15s}" for k in keys), "   overall  by seed", )
    for n in FILES:
        r = [R[n, s] for s in SEEDS]; o = [x["overall"]["diff"] for x in r]
        print(f"{n:11s}", *(f"{np.mean([x['by_family'][k]['diff'] for x in r]):+15.4f}" for k in keys),
              f"   {np.mean(o):+.4f}  {o}", "failed", sum(f["failed_streams"] for x in r for f in x["by_family"].values()))

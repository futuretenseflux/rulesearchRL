"""Run a reference searcher and print its budget curve on the hidden pool.

    python -m searchrl.run --searcher random --budget 100
    python -m searchrl.run --searcher random --budget 250 --islands 8 --out run.json

For each checkpoint budget, the champion found by then (best visible score) is
scored on the hidden pool, next to the unchanged seed. With --islands, that
many independent searches run in parallel processes and the champion is the
best across islands by visible score.
"""

from __future__ import annotations

import argparse
import json
import time
from concurrent.futures import ProcessPoolExecutor

try:
    from .core import episode
    from .searchers import random_mutation, seed_only
except ImportError:  # pragma: no cover
    from searchrl.core import episode
    from searchrl.searchers import random_mutation, seed_only

SEARCHERS = {"seed": seed_only.search, "random": random_mutation.search}


def _island(args):
    name, budget, seed = args
    t = SEARCHERS[name](budget=budget, seed=seed)
    return {"seed": seed, "champions": t.champions, "evaluations": t.evaluations,
            "invalid": t.invalid, "cached": t.cached, "reward": t.reward}


def champion_at(islands, budget):
    """Best (visible diff, source) found by each island within ``budget`` evaluations."""
    best = None
    for isl in islands:
        for used, diff, src in isl["champions"]:
            if used <= budget and (best is None or diff > best[0]):
                best = (diff, src)
    return best


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--searcher", choices=sorted(SEARCHERS), default="random")
    p.add_argument("--budget", type=int, default=100, help="evaluations per island")
    p.add_argument("--checkpoints", default="5,20,100", help="comma-separated budgets to report")
    p.add_argument("--islands", type=int, default=1)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", help="write the full log and champion source as JSON")
    p.add_argument("--warm", action="store_true",
                   help="only tune the baseline on both pools and fill the disk cache")
    a = p.parse_args(argv)

    if a.warm:
        t0 = time.time()
        episode.visible_pool()
        episode.hidden_pool(episode.hidden_seed())
        episode.seed_visible_summary()
        print(f"baseline cache ready in {episode.cache_dir()} ({time.time() - t0:.0f}s)")
        return

    t0 = time.time()
    jobs = [(a.searcher, a.budget, a.seed + i) for i in range(a.islands)]
    if a.islands > 1:
        with ProcessPoolExecutor(max_workers=a.islands) as ex:
            islands = list(ex.map(_island, jobs))
    else:
        islands = [_island(jobs[0])]
    search_s = time.time() - t0

    seed_src = episode.baseline.seed_program()
    seed_hidden = episode.score_hidden(seed_src)["overall"]
    checkpoints = sorted({min(int(c), a.budget) for c in a.checkpoints.split(",")})
    rows = []
    for b in checkpoints:
        best = champion_at(islands, b)
        if best is None:
            continue
        hidden = episode.score_hidden(best[1])
        rows.append({"budget": b, "visible_diff": best[0], "hidden": hidden["overall"],
                     "hidden_by_family": {k: v["diff"] for k, v in hidden["by_family"].items()},
                     "source": best[1]})

    evals = sum(i["evaluations"] for i in islands)
    print(f"searcher={a.searcher} islands={a.islands} evaluations={evals} "
          f"invalid={sum(i['invalid'] for i in islands)} cached={sum(i['cached'] for i in islands)} "
          f"search_time={search_s:.0f}s")
    print(f"{'budget':>8} {'visible':>9} {'hidden':>9}  hidden 95% CI        vs seed")
    print(f"{'seed':>8} {'':>9} {seed_hidden['diff']:>9.4f}  "
          f"[{seed_hidden['ci95'][0]:.4f}, {seed_hidden['ci95'][1]:.4f}]")
    for r in rows:
        h = r["hidden"]
        print(f"{r['budget']:>8} {r['visible_diff']:>9.4f} {h['diff']:>9.4f}  "
              f"[{h['ci95'][0]:.4f}, {h['ci95'][1]:.4f}]  {h['diff'] - seed_hidden['diff']:+.4f}")
    if rows:
        print("hidden diff by family at the last checkpoint:",
              json.dumps(rows[-1]["hidden_by_family"]))
    if a.out:
        with open(a.out, "w") as f:
            json.dump({"args": vars(a), "seed_hidden": seed_hidden, "checkpoints": rows,
                       "islands": [{k: v for k, v in i.items() if k != "champions"} for i in islands]},
                      f, indent=2)
        print(f"wrote {a.out}")


if __name__ == "__main__":
    main()

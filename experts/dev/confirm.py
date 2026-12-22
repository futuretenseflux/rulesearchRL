"""Check the built experts on development seeds that played no part in tuning."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import sweep
SEEDS = [9005, 9006, 9007, 9008]
if __name__ == "__main__":
    E = sweep.D.parent
    src = {"draft B2": (sweep.D / "variants/B2.txt").read_text(), "general": (E / "general.txt").read_text()}
    res = sweep.run(src, SEEDS)
    for i, n in enumerate(("drift", "recurring", "basis")):
        res.update(sweep.run({n: (E / f"{n}.txt").read_text()}, SEEDS, range(6 * i, 6 * i + 6)))
    sweep.show(res, "draft B2")
    d = (res["general"] - res["draft B2"])[..., 0]
    print("general - draft by seed", d.mean(1).round(4), "groups better", int((d > 0).sum()), "/", d.size)

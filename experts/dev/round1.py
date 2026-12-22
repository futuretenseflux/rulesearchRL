"""Round 1: one-at-a-time sweep around B2 on 9001-9004, for the general and the family experts."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import sweep
SEEDS = [9001, 9002, 9003, 9004]
B2 = (sweep.D / "variants/B2.txt").read_text()
FROZEN = dict(LF0=-9.0, LFLO=-9.0, LFHI=-8.9)
GEN = {"base": {}, "SAF=0": dict(SAF=0.0), "SAF=.25": dict(SAF=.25), "SAF=1": dict(SAF=1.0),
       "KP=.2": dict(KPR=.2, KPC=.2), "KP=.45": dict(KPR=.45, KPC=.45),
       "HS=.001": dict(HS=.001), "HS=.002": dict(HS=.002), "TH=6": dict(TH=6.0), "TH=12": dict(TH=12.0),
       "HF=.002": dict(HF=.002), "LF0=-6.6": dict(LF0=-6.6), "LFHI=-4.2": dict(LFHI=-4.2),
       "ETA=.05": dict(ETA=.05), "CL=4": dict(CL=4.0)}
N = dict(HS=0.0)
NOMEM = {"nomem": N, "nm HF=.002": dict(N, HF=.002), "nm HF=.012": dict(N, HF=.012), "nm TH=8": dict(N, TH=8.0),
         "nm frozen": dict(N, **FROZEN), "nm LF0=-5": dict(N, LF0=-5.0), "nm LFHI=-4.2": dict(N, LFHI=-4.2),
         "nm ETA=.03": dict(N, ETA=.03), "nm SAF=0": dict(N, SAF=0.0), "nm SAF=1": dict(N, SAF=1.0)}
REC = {"base": {}, "rec frozen": FROZEN, "rec HS=.006": dict(HS=.006), "rec HS=.012": dict(HS=.012),
       "rec HF=.0015": dict(HF=.0015), "rec frz HS.006 HF.002": dict(FROZEN, HS=.006, HF=.002),
       "rec frz SAF=0": dict(FROZEN, SAF=0.0)}
if __name__ == "__main__":
    for title, tab, groups in (("GENERAL", GEN, range(18)), ("NO MEMORY (drift, basis)", NOMEM, [*range(6), *range(12, 18)]),
                               ("RECURRING", REC, range(6, 12))):
        res, names = {}, list(tab)
        for i in range(0, len(names), 4):
            res.update(sweep.run({n: sweep.setc(B2, **tab[n]) for n in names[i:i + 4]}, SEEDS, groups))
            print("..", len(res), "/", len(names), flush=True)
        print(title, "(differences from first row)"); sweep.show(res, names[0])

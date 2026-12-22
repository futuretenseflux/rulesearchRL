"""Round 2: combinations of the round 1 settings that helped, on 9001-9004."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import sweep
from round1 import B2, SEEDS, FROZEN
G = dict(SAF=.25, KPR=.25, KPC=.25, TH=6.0, LF0=-6.6, LFHI=-4.2)
GEN = {"base": {}, "G": G, "G HS.002": dict(G, HS=.002), "G HF.002": dict(G, HF=.002),
       "G HF.003 HS.002": dict(G, HF=.003, HS=.002), "G TH=4": dict(G, TH=4.0)}
D = dict(HS=0.0, SAF=.25, KPR=.25, KPC=.25, TH=6.0, LFHI=-4.2, HF=.002)
DRIFT = {"nomem": dict(HS=0.0), "D": D, "D ETA.03": dict(D, ETA=.03), "D HF.001 ETA.05": dict(D, HF=.001, ETA=.05),
         "D ETA.05 CL4": dict(D, ETA=.05, CL=4.0), "D ETA.05": dict(D, ETA=.05)}
B = dict(FROZEN, HS=0.0, SAF=0.0, KPR=.25, KPC=.25, TH=8.0, HF=.002)
BASIS = {"nomem": dict(HS=0.0), "B": B, "B HF.001": dict(B, HF=.001), "B HF.004": dict(B, HF=.004),
         "B TH20": dict(B, TH=20.0), "B TH4": dict(B, TH=4.0)}
R = dict(FROZEN, SAF=0.0, KPR=.25, KPC=.25)
REC = {"base": {}, "R": R, "R TH6": dict(R, TH=6.0), "R HF.002": dict(R, HF=.002), "R R0=10": dict(R, R0=10),
       "R HF.0005": dict(R, HF=.0005), "R CL12": dict(R, CL=12.0)}
if __name__ == "__main__":
    for title, tab, groups in (("DRIFT", DRIFT, range(6)), ("BASIS", BASIS, range(12, 18)),
                               ("RECURRING", REC, range(6, 12)), ("GENERAL", GEN, range(18))):
        res = sweep.run({n: sweep.setc(B2, **k) for n, k in tab.items()}, SEEDS, groups)
        print(title, "(differences from first row)"); sweep.show(res, list(tab)[0])

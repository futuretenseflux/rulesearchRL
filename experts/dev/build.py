"""Write the four experts: one program (variants/B2.txt) with four sets of constants."""
from sweep import D, setc
from round2 import B, D as DRIFT, G, R
SETS = {
    "general": (dict(G, HF=.003, HS=.002), "All families. Not told which family a stream comes from."),
    "drift": (dict(DRIFT, ETA=.05), "Tuned on drift only: slot memory off (HS = 0), adaptive forgetting on."),
    "recurring": (dict(R, HF=.002, TH=6.0), "Tuned on recurring only: slot memory on, forgetting off (rules do not drift)."),
    "basis": (B, "Tuned on basis only: slot memory and forgetting off; it detects changes and restarts."),
}
HEAD = '''"""Expert ({name}). {note}

Online Bayesian linear learner. At each step it compares how well the current
rule, a fresh rule and up to five stored rules explain the target, and switches
when the evidence passes TH. Written by experts/dev/build.py; edit it there.
"""

'''
if __name__ == "__main__":
    src = (D / "variants/B2.txt").read_text()
    for name, (consts, note) in SETS.items():
        (D.parent / f"{name}.txt").write_text(HEAD.format(name=name, note=note) + setc(src, **consts))
        print("wrote", name)

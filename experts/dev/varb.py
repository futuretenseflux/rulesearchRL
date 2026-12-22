C=str(__import__('pathlib').Path(__file__).resolve().parent)+'/variants/'
def rep(s,a,b,n=1):
    assert s.count(a)==n,(a,s.count(a)); return s.replace(a,b)
b=open(C+'B_r32c32.txt').read()
# five slots
s=rep(b,'K = 4\n','K = 5\n')
s=rep(s,'"W4": (d_out, d_in),\n','"W4": (d_out, d_in), "W5": (d_out, d_in),\n')
s=rep(s,'    j4 = r - j3\n','    r = r - j3\n    j4 = onehot_argmax(r)\n    j5 = r - j4\n')
s=rep(s,'    W = where(dot(rs, j4), S.W4, W)\n','    W = where(dot(rs, j4), S.W4, W)\n    W = where(dot(rs, j5), S.W5, W)\n')
s=rep(s,'    S.W4 = where(dot(wr, j4), S.W, S.W4)\n','    S.W4 = where(dot(wr, j4), S.W, S.W4)\n    S.W5 = where(dot(wr, j5), S.W, S.W5)\n')
s=rep(s,'outer(j4, S.W4 @ xs)','outer(j4, S.W4 @ xs) + outer(j5, S.W5 @ xs)')
open(C+'B1.txt','w').write(s)
def adapt(s):
    s=rep(s,'AL = 0.997\nSA = 0.9985\n','LF0 = -5.8\nLFLO = -9.0\nLFHI = -3.5\nETA = 0.1\nGL = 0.1\nSAF = 0.5\n')
    s=rep(s,'    "sc": (6,),\n','    "sc": (6,),\n    "WL": (d_out, d_in), "bL": (d_out,), "dy": (d_out,), "hv": (1,), "lf": (1,),\n')
    s=rep(s,'def init(S):\n','def init(S):\n    S.lf = LF0 * ones(1)\n')
    s=rep(s,'    # Bayesian update\n','    # forgetting rate: rises while errors correlate with recent weight movement\n    hc = dot(where(is_class, f - pA, e1), S.dy) * valid * keep\n    S.hv += 0.05 * (hc * hc - S.hv)\n    S.lf = clip(S.lf + ETA * clip(hc / sqrt(S.hv + 1e-20), -2, 2), LFLO, LFHI)\n    AL = 1 - exp(S.lf)\n    SA = 1 - SAF * exp(S.lf)\n    # Bayesian update\n')
    s=rep(s,'    S.b = SA * (b + (g * cb) * e)\n','    S.b = SA * (b + (g * cb) * e)\n    gl = where(sw, 1, GL)\n    S.WL += gl * (S.W - S.WL)\n    S.bL += gl * (S.b - S.bL)\n')
    s=rep(s,'    yA = S.W @ xs + S.b\n','    yA = S.W @ xs + S.b\n    S.dy = yA - S.WL @ xs - S.bL\n')
    return s
def dwell(s):
    s=rep(s,'TH = 3.0\n','TH = 3.0\nBPR = 0.3\nBPC = 0.05\nBW = 2.0\nTOL = 5.0\n')
    s=rep(s,'    "sc": (6,),\n','    "sc": (6,), "Pd": (1,), "kd": (1,),\n')
    s=rep(s,'    of = (of + HF) *','    # hazard rises when the learned dwell time is up\n    bump = (S.kd > 0) * where(is_class, BPC, BPR) * exp(-square((run - S.Pd) / BW))\n    of = (of + HF) *')
    s=rep(s,'(S.os + HS) *','(S.os + HS + bump) *')
    s=rep(s,'    keep = 1 - sw\n','    keep = 1 - sw\n    hit = abs(run - S.Pd) < TOL\n    kd = where(hit, S.kd + 1, 0)\n    S.Pd = where(sw, where(hit, S.Pd + (run - S.Pd) / (kd + 1), run), S.Pd)\n    S.kd = where(sw, kd, S.kd)\n')
    return s
open(C+'B2.txt','w').write(adapt(s)); open(C+'B3.txt','w').write(dwell(s)); open(C+'B4.txt','w').write(dwell(adapt(s)))

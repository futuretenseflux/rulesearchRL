import re
D=str(__import__('pathlib').Path(__file__).resolve().parent); src=D+'/../sources/opus56_max_ep%d.txt'; out=D+'/variants/'
def rep(s,a,b,n=1):
    assert s.count(a)==n,(a,s.count(a)); return s.replace(a,b)
# --- ep3: store M = I - P (same maths, one d*d op fewer); drop diagnostics
s=open(src%3).read()
s=rep(s,'"P": (d_in, d_in), "p"','"M": (d_in, d_in), "p"')
s=rep(s,'    S.P = eye(d_in)\n','')
s=rep(s,'S.P = where(same, S.P, eye(d_in)) - outer(rP, rP)','S.M = same * S.M + outer(rP, rP)')
s=rep(s,'rho * (S.P @ x + S.p)','rho * (x - S.M @ x + S.p)')
s=rep(s,'    "kR": (1,), "kC": (1,), "fiR": (1,), "fiC": (1,),\n','')
s=re.sub(r'    S\.(kR|kC|fiR|fiC) = .*\n','',s)
open(out+'ep3fit.txt','w').write(s)
# --- ep4: drop filter B and diagnostics, cap the gain
s=open(src%4).read()
s=rep(s,'    "MB": (d_in, d_in), "cB": (d_in,), "WB": (d_out, d_in), "bB": (d_out,), "yB": (d_out,),\n','')
s=rep(s,'    "sc": (11,), "sf": (d_out,),\n','    "sc": (6,),\n')
s=re.sub(r'    "rB".*\n','',s)
a=s.index('    # B: same filter without memory'); b=s.index('    # predict\n'); 
s=s[:a]+'    S.sc = v * i0 + sig * i1 + of * i2 + run * i3 + ph * i4 + p0 * i5\n\n'+s[b:]
s=rep(s,'    S.yB = S.WB @ x + S.bB\n','')
a=s.index('    # diagnostics: where is'); b=s.index('    # likelihood of staying'); s=s[:a]+s[b:]
a=s.index('    stale = zz'); b=s.index('    # switch\n'); s=s[:a]+s[b:]
for k in range(6,11): s=re.sub(r'    \w+ = dot\(S\.sc, i%d\)\n'%k,'',s)
s=s.replace('ones(11)','ones(6)')
s=re.sub(r'    i(6|7|8|9) = onehot_argmax\(r\)\n','',s); s=rep(s,'    i10 = r - i9\n','')
s=re.sub(r'    r = r - i(5|6|7|8)\n','',s)
s=rep(s,' + B0 * i6\n','\n'); s=rep(s,'    ff = dot(fc, fc)\n','    ff = dot(fc, fc)\n'); s=rep(s,'    sigA = sig\n','')
s=rep(s,'h = where(is_class, kap * kap * (1 - dot(p, p)) / dof, g)','cu = (1 - dot(p, p)) / maximum(dof, 1)\n    h = where(is_class, minimum(kap * kap * cu, cu / (1 + cu * q)), g)')
open(out+'ep4fit.txt','w').write(s)

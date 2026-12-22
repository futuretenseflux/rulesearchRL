import json,re
C=str(__import__('pathlib').Path(__file__).resolve().parent)+'/variants/'
def rep(s,a,b,n=1):
    assert s.count(a)==n,(a,s.count(a)); return s.replace(a,b)
a=open(C+'ep3fit.txt').read()
a=rep(a,'vx = dot(S.x_prev, Px) + Pb','vx = maximum(dot(S.x_prev, Px) + Pb, 0)')
a=rep(a,'dot(x, S.Px) + rho * (dot(S.p, x) + q), x2 * S.pi)','maximum(dot(x, S.Px) + rho * (dot(S.p, x) + q), 0), x2 * S.pi)')
open(C+'A0.txt','w').write(a)
def after(s):
    i=s.index('dot(x, x) / d_in)\n')+len('dot(x, x) / d_in)\n')
    return s[:i]+re.sub(r'\bx\b','xs',s[i:])
def sat3(s,kr,kc):
    s=rep(s,'ETA = 0.1\n',f'ETA = 0.1\nKPR = {kr}\nKPC = {kc}\n')
    return after(rep(s,'    # predict\n','    # predict (saturating input: tanh teachers respond less than linearly to large x)\n    kp = where(is_class, KPC, KPR)\n    xs = x / (1 - kp + kp * dot(x, x) / d_in)\n'))
open(C+'A_r32.txt','w').write(sat3(a,.32,0.)); open(C+'A_r32c32.txt','w').write(sat3(a,.32,.32)); open(C+'A_r20c10.txt','w').write(sat3(a,.2,.1))
b=open(C+'ep4fit.txt').read()
def sat4(s,kr,kc):
    s=rep(s,'BG = 3.0\n',f'BG = 3.0\nKPR = {kr}\nKPC = {kc}\n')
    return after(rep(s,'    # predict\n','    # predict\n    kp = where(is_class, KPC, KPR)\n    xs = x / (1 - kp + kp * dot(x, x) / d_in)\n'))
open(C+'B_r32.txt','w').write(sat4(b,.32,0.)); open(C+'B_r32c32.txt','w').write(sat4(b,.32,.32))
open(C+'fable.txt','w').write(json.load(open(C+'../subs.json'))[0]['program'])

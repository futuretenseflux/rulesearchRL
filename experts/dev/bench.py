"""bench.py SEEDS(comma) file... : validated scores (diff vs baseline) by family/kind; OVER flags cap violations"""
import sys,time,os
from concurrent.futures import ProcessPoolExecutor
import numpy as np
DIMS=[(4,1),(4,2),(8,1),(8,3),(16,2),(16,4),(24,2),(24,3),(32,3),(32,5)]
def job(a):
    src,seed,g=a
    from searchrl.core import episode as ep,dsl
    P=ep.hidden_pool(seed); s,_,r=ep.run_on_group(dsl.parse(src),P.specs[g])
    return float(np.mean(s-P.base_scores[g])),int((~r.finite).sum())
def capcheck(src):
    from searchrl.core import episode as ep,dsl
    p=dsl.parse(src); o=[]
    for d in DIMS:
        a,c=ep.interp.dry_run(p,*d),ep._caps(*d)
        if a.state_floats>c.state_floats or a.step_cost>c.step_cost: o.append((d,a.state_floats-c.state_floats,a.step_cost-c.step_cost))
    return o
def bench(srcs,seeds,ex):
    from searchrl.core import episode as ep
    sp={s:ep.hidden_pool(s).specs for s in seeds}
    jobs=[(k,x,s,g) for k,x in srcs.items() for s in seeds for g in range(len(sp[s]))]
    res=list(ex.map(job,[j[1:] for j in jobs])); R={}
    for (k,_,s,g),(d,f) in zip(jobs,res):
        q=sp[s][g]; R.setdefault(k,[]).append((q.family,q.kind,q.d_in,d,f))
    return R
def show(k,r,over):
    c={f'{f[:2]}/{t[0]}':np.mean([x[3] for x in r if x[0]==f and x[1]==t]) for f in('drift','recurring','basis') for t in('class','reg')}
    dd={d:np.mean([x[3] for x in r if x[2]==d]) for d in(4,24,32)}
    print(f"{k:14s} {np.mean([x[3] for x in r]):+.4f}",' '.join(f'{a}{v:+.3f}' for a,v in c.items()),'|',' '.join(f'd{a}{v:+.3f}' for a,v in dd.items()),'fail',sum(x[4] for x in r),'OVER' if over else 'fits',over or '',flush=True)
if __name__=='__main__':
    t=time.time(); seeds=[int(s) for s in sys.argv[1].split(',')]; srcs={os.path.basename(f)[:-4]:open(f).read() for f in sys.argv[2:]}
    with ProcessPoolExecutor(12) as ex: R=bench(srcs,seeds,ex)
    for k in srcs: show(k,R[k],capcheck(srcs[k]))
    print(round(time.time()-t),'s')

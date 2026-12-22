"""Per-group absolute scores of ep3/ep4/ep5 vs linear oracles that know the change points."""
import sys,time
from concurrent.futures import ProcessPoolExecutor
import numpy as np
SEEDS=[9001,9002]
def oracle(g,recur):
    # Bayesian linear regression (one-hot regression for class), reset at true change points;
    # with recur=True each true teacher keeps its own model across returns.
    sp=g.spec; Y=np.zeros_like(g.F)
    for b in range(sp.B):
        X=np.c_[g.X[b],np.ones(sp.T)]; F=g.F[b]; d=X.shape[1]
        ed=[0]+list(g.change_points[b])+[sp.T]
        ids=list(range(len(ed)-1))
        if recur and sp.family=='recurring':
            rng=np.random.default_rng(__import__('searchrl.core.tasks',fromlist=['x'])._mix(sp.seed,'stream',b)); 
            from searchrl.core import tasks as T
            rng.standard_normal((sp.T,sp.d_in)); k=max(2,sp.changes); [T._Teacher(rng,sp.d_in,sp.d_out) for _ in range(k)]
            o=[]
            while len(o)<3*k:
                p=list(rng.permutation(k))
                if o and p[0]==o[-1]: p.reverse()
                o+=p
            ids=o[:3*k]
        mem={}
        mu0=1/sp.d_out if sp.kind=='class' else 0.
        for i,(s,e) in zip(ids,zip(ed[:-1],ed[1:])):
            P,W=mem.get(i,(np.eye(d)*(3./d if sp.kind=='class' else 9./d),np.zeros((sp.d_out,d))))
            nv=1.0 if sp.kind=='class' else 0.15
            for t in range(s,e):
                x=X[t]; Y[b,t]=W@x+mu0
                k_=P@x/(nv+x@P@x); W=W+np.outer(F[t]-Y[b,t],k_); P=P-np.outer(k_,P@x)
            mem[i]=(P,W)
    return Y
def job(a):
    seed,gi,what=a
    from searchrl.core import episode as ep,dsl,score,tasks
    sp=tasks.hidden_pool(seed)[gi]
    if what in('ep3','ep4','ep5'):
        s,_,r=ep.run_on_group(dsl.parse(open(__import__('pathlib').Path(__file__).resolve().parent.parent/f'sources/opus56_max_{what}.txt').read()),sp); fl=int((~r.finite).sum())
    else:
        g=ep._group(sp); s,_=score.stream_scores(g,oracle(g,what=='orac_mem'),np.ones(sp.B,bool)); fl=0
    return seed,gi,what,float(s.mean()),fl
if __name__=='__main__':
    from searchrl.core import tasks
    t=time.time(); W=['ep3','ep4','ep5','orac_reset','orac_mem']
    jobs=[(s,g,w) for s in SEEDS for g in range(18) for w in W]
    with ProcessPoolExecutor(12) as ex: R={(a,b,c):(d,e) for a,b,c,d,e in ex.map(job,jobs)}
    print('%-28s'%'group',*['%10s'%w for w in W],'failed(ep3,4,5)')
    for s in SEEDS:
        for g,sp in enumerate(tasks.hidden_pool(s)):
            print('%-28s'%f'{sp.key} {sp.d_in}>{sp.d_out} T{sp.T} k{sp.changes}',*['%10.3f'%R[s,g,w][0] for w in W],[R[s,g,w][1] for w in W[:3]])
    print('mean',*['%10.4f'%np.mean([R[s,g,w][0] for s in SEEDS for g in range(18)]) for w in W]); print(round(time.time()-t),'s')

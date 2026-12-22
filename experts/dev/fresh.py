"""Score programs on fresh hidden seeds, split by task group.
usage: fresh.py subs.json out.json TOPN [workers]"""
import json,sys,time
from concurrent.futures import ProcessPoolExecutor
import numpy as np
SEEDS=[4242,101,202,303,404]
def job(a):
    i,src,seed,g=a
    from searchrl.core import episode as ep, dsl
    P=ep.hidden_pool(seed); s,_,r=ep.run_on_group(dsl.parse(src),P.specs[g])
    return i,seed,P.specs[g].family,P.specs[g].kind,float(np.mean(s-P.base_scores[g]))
if __name__=='__main__':
    from searchrl.core import episode as ep
    t=time.time(); n={s:len(ep.hidden_pool(s).specs) for s in SEEDS}
    subs=json.load(open(sys.argv[1]))[:int(sys.argv[3])]
    jobs=[(i,r['program'],s,g) for i,r in enumerate(subs) for s in SEEDS for g in range(n[s])]
    with ProcessPoolExecutor(int(sys.argv[4]) if len(sys.argv)>4 else 10) as ex: res=list(ex.map(job,jobs))
    for i,r in enumerate(subs):
        m=[x for x in res if x[0]==i]
        r['by_seed']={s:float(np.mean([x[4] for x in m if x[1]==s])) for s in SEEDS}
        r["fresh_mean"]=float(np.mean([v for s,v in r["by_seed"].items() if s!=4242]))
        r['fresh_kind']={f'{f}/{k}':round(float(np.mean([x[4] for x in m if x[2:4]==(f,k)])),3) for f,k in sorted({x[2:4] for x in m})}
    subs.sort(key=lambda r:-r['fresh_mean']); json.dump(subs,open(sys.argv[2],'w'),indent=1)
    for r in subs: print(f"fresh {r['fresh_mean']:+.4f} logged {r['reward']:+.4f} {r['model'].split('/')[1]} {r['effort']} ep{r['epoch']}",[round(v,3) for v in r['by_seed'].values()],r['fresh_kind'])
    print(round(time.time()-t),'s')

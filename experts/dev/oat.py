"""One-at-a-time constant sweep of B2 on dev seeds; saves per-cell scores after every candidate."""
import json,re,sys,time
sys.path.insert(0,str(__import__('pathlib').Path(__file__).resolve().parent))
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from bench import bench
SP=str(__import__('pathlib').Path(__file__).resolve().parent)+'/'
base=open(SP+'cand/B2.txt').read()
def setc(s,**kw):
    for k,v in kw.items():
        s,n=re.subn(rf'(?m)^{k} = .*$',f'{k} = {v}',s); assert n==1,k
    return s
V={'base':{}}
for k,vs in dict(HF=[.002,.015],HS=[0.0,.001,.01],TH=[1.5,6.0],CL=[4.0,12.0],R0=[8,30],SR=[.7,1.6],BR=[.15,.8],LG=[7.0,20.0],BG=[1.5,6.0],
    LF0=[-6.6,-5.0],LFLO=[-7.5],LFHI=[-4.2,-2.8],ETA=[.05,.2],SAF=[0.0,.25,1.0]).items():
    for v in vs: V[f'{k}={v}']={k:v}
V['KP=.2']=dict(KPR=.2,KPC=.2); V['KP=.45']=dict(KPR=.45,KPC=.45)
if __name__=='__main__':
    t=time.time(); out={}
    names=list(V)
    with ProcessPoolExecutor(14) as ex:
        for i in range(0,len(names),4):
            R=bench({n:setc(base,**V[n]) for n in names[i:i+4]},[9001,9002],ex)
            for n,r in R.items():
                out[n]={f'{f}/{k}':float(np.mean([x[3] for x in r if x[0]==f and x[1]==k])) for f in('drift','recurring','basis') for k in('class','reg')}
                out[n]['fail']=sum(x[4] for x in r)
            json.dump(out,open(SP+'oat.json','w')); print(names[i:i+4],round(time.time()-t),flush=True)

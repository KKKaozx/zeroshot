"""Power of the placebo-default test: is the default performed more often in its 'kept noun' sentences than the other tasks of the scene are in theirs? Exact over all combinations of placebo defaults. Assumed effects only."""
import sys, io, contextlib, itertools, numpy as np
from pathlib import Path
src=(Path(__file__).parent/'minivla_rule_design_20261226.py').read_text(encoding='utf-8').split("rng=np.random")[0]
with contextlib.redirect_stdout(io.StringIO()): exec(src)
C={s:[D for D in T if T[D][0]==s and any('in' in (cls(t,k,D)) for t in SRC if T[t][0]==s and t!=D for k in ('object','place'))] for s in scenes}
print('candidate defaults per scene',{s:len(c) for s,c in C.items()})
rng=np.random.default_rng(1)
def pval(obs,cand):          # obs[s] = vector of rates for candidates, index 0 = the default
    sums=np.zeros(1)
    for v in cand: sums=(sums[:,None]+v[None]).ravel()
    return float((sums>=obs-1e-9).mean())
for label,f in (('default takes 80% of the wrong tasks',.8),('60%',.6),('40%',.4),('nothing special',None)):
    for S in (['L2','L3','K4','K5','K9'],['L2','L3','K5'],['L2','L3'],['K4','K5','K9']):
        win=0;N=1500
        for _ in range(N):
            vec=[]
            for s in S:
                n=len(C[s]); w=rng.dirichlet(np.full(n,.6))
                if f is not None: w=np.r_[f,(1-f)*rng.dirichlet(np.full(n-1,.6))]
                r=rng.uniform(.15,.4); vec.append(rng.binomial(100,np.clip(r*w,0,1))/100)
            win+=pval(sum(v[0] for v in vec),vec)<.05
        print('%-38s %-22s %.0f%%'%(label,'+'.join(S),100*win/N))

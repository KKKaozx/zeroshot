"""Which non-bowl task should be drawn four times as often in the conditional second stage of the bowl arm? Existing ten models without augmentation (known results), demonstrations only otherwise."""
import json, collections, tarfile, io, sys
import numpy as np
from pathlib import Path
R=Path(__file__).resolve().parents[1]; Q=R/'reports/ten_seed_default_20261223'; z=np.load(R/'reports/bowl_demos_20261225/demos.npz'); L=np.array([z['length'][z['task']==t].sum() for t in range(10)],float)
roots=sorted({p.parent.parent for p in Q.glob('cluster_*/**/libero_goal_none_s*/task_0.json') if 'nonsense' not in str(p)}); print(roots)
E=np.zeros((10,10),int); ST=np.zeros((10,10)); P=np.stack([z['path'][z['task']==t].mean(0) for t in range(10)])
for i,s in enumerate(range(42,52)):
    f=[r/f'libero_goal_none_s{s}' for r in roots if (r/f'libero_goal_none_s{s}/task_9.json').exists()][0]; e=[x for t in range(10) for x in json.loads((f/f'task_{t}.json').read_text(encoding='utf-8'))['episodes']]
    if i==0: print({k:(v if not isinstance(v,(list,dict)) else type(v).__name__) for k,v in e[0].items()}, collections.Counter(str(x.get('kind')) for x in e))
    for x in e:
        if x.get('kind') not in ('empty',None): continue
        g=min(((v,int(k)) for k,v in x['first_tick'].items() if v>0),default=(0,-1))[1]
        if g>=0: E[i,g]+=1
print('empty instruction, completions per seed (rows) and task (columns)\n',E,'\nsum',E.sum(0),'share pooled',(E.sum(0)/E.sum()).round(3)); sh=E/np.maximum(E.sum(1,keepdims=True),1); print('mean over seeds of the share',sh.mean(0).round(3),'sd',sh.std(0,ddof=1).round(2))
for t in (0,2,6,7,8,9): w=L.copy(); w[t]*=4; w/=w.sum(); print('task %d drawn 4x: its share of the samples %.1f%% -> %.1f%%; bowl tasks %.1f%%'%(t,100*L[t]/L.sum(),100*w[t],100*w[[1,3,4,5]].sum()))
D=np.sqrt(((P[:,None,1:49]-P[None,:,1:49])**2).sum(-1).mean(-1))*100
print('first 48 steps, distance (cm) of each non-bowl task to its nearest other task',{t:(int(np.argsort(D[t])[1]),round(float(np.sort(D[t])[1]),1)) for t in (0,2,6,7,8,9)})
with tarfile.open(Q/'ten_seeds_goal_20261225.tar.gz') as tf:
    n=[m for m in tf.getnames() if 'none' in m]; print(len(n),n[:4])
    ok=np.full((10,10),np.nan)
    for i,s in enumerate(range(42,52)):
        m=[x for x in n if f'none_s{s}/' in x and x.endswith('summary.json')]
        if m:
            d=json.loads(tf.extractfile(m[0]).read())
            if i==0: print(str(d)[:900])

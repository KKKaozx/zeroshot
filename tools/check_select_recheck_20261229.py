# separate recomputation of S1, S3, S4, the areas and the thresholds; only the raw files and S2 of the main program are used
import sys,json,itertools,numpy as np
sys.path.insert(0,str(__import__('pathlib').Path(__file__).resolve().parent/'check_before_acting_20261227')); import data as d, analyse as a, core as c
Q,refs,image,saved=d.vla(); RW={r['text']:r['rewrites'] for r in d.rows('qwen_rewrite_vla.jsonl')}; REF=np.load(d.R/'reports/para_prediction_20261222/reference_frames.npz')['E']; Z=np.load(d.R/'reports/preexec_look_20261225.npz'); Y,T=Z['Y'],Z['task']; W=Y==c.WRONG
S={k:np.zeros(image.shape) for k in ('S1','S2','S3','S4')}; fl=lambda x:x.reshape(-1).astype(float)
for f in np.unique(image):
    z=np.load(d.O/'chunks_vla'/('image_%03d.npz'%f)); at={t:i for i,t in enumerate(z['text'].tolist())}; G=REF[f].reshape(10,-1).astype(float); m=G.mean(0); n=lambda x:(x-m)/np.linalg.norm(x-m); H=np.stack([n(g) for g in G]); D=lambda x:np.linalg.norm(H-n(fl(x)),axis=1)
    for i,s in zip(*np.nonzero(image==f)):
        x=Q[i][2]; s2,near=c.text_signals(x,refs); own=D(saved[i,s]); R=[z['E'][at[y]] for y in RW[d.clean(x)]]; pts=[int(own.argmin())]+[int(D(e).argmin()) for e in R]; top=max(pts.count(k) for k in set(pts))
        far=np.mean([np.linalg.norm(n(fl(e))-n(fl(saved[i,s]))) for e in R]); S['S1'][i,s]=1-top/6+.001*far; S['S2'][i,s]=s2; S['S3'][i,s]=own.min(); S['S4'][i,s]=own[near]-own.min()
TAB=np.load(d.O/'tables.npz'); print('largest difference from the program',{k:float(np.abs(np.sort(S[k].ravel())-TAB[k]).max()) for k in S})
from scipy.stats import rankdata
P={k:(rankdata(v.ravel(),'average')/v.size).reshape(v.shape) for k,v in S.items()}
def area(x):
    o=[]
    for t in range(10):
        s,w=x[T==t].ravel(),W[T==t].ravel().astype(float); k=np.argsort(s,kind='stable'); s,w=s[k],w[k]; u,ix=np.unique(s,return_inverse=True); w=(np.bincount(ix,w)/np.bincount(ix))[ix]; o.append((np.cumsum(w)/np.arange(1,len(w)+1)).mean())
    return np.mean(o)
A={q:area(np.mean([P[k] for k in q],0)) for r in range(1,5) for q in itertools.combinations(S,r)}; print({'+'.join(k):round(float(v),4) for k,v in sorted(A.items(),key=lambda q:q[1])[:5]},'S1 %.4f'%A[('S1',)])
sel=json.loads((d.O/'selection.json').read_text()); x=np.mean([c.percentile(S[k],TAB[k]) for k in sel['chosen']],0); t=sel['thresholds']['chosen']['0.05']; n=len(x); g=lambda q:((x<=q)&W).mean(1).sum()/(n+1)+1/(n+1); u=np.unique(x); j=np.searchsorted(u,t); print('risk at the threshold with the correction %.4f, at the next value %.4f'%(g(t),g(u[min(j+1,len(u)-1)])))

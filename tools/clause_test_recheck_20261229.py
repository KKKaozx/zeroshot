# independent recheck: reads the raw episode files, uses the sentence text itself (not the stored labels) to tell the versions apart; no import from the analysis program
import json,re,numpy as np
from pathlib import Path
from scipy.stats import wilcoxon,ttest_1samp
D=Path('reports/clause_test_own_20261229'); X=[]
for f in sorted(D.iterdir()):
    c,s=re.fullmatch(r'libero_goal_(none|paraphrase)_s(\d+)',f.name).groups()
    for t in (3,4,7):
        for e in json.loads((f/f'task_{t}.json').read_text(encoding='utf-8'))['episodes']:
            x=e['instruction'].lower(); own=re.search(r'(bowl|wine bottle) (on top of|onto) the (plate|stove|rack)',x); other=re.findall(r'(on top of|onto) the (?!plate|stove|rack)',x); assert own and len(other)==1
            v={('onto','onto'):'control',('onto','on top of'):'clause',('on top of','onto'):'command'}[own.group(2),other[0]]; cmd=own.group(0)
            cab=8 if 'wine' in cmd else 5; g={int(k):v2 for k,v2 in e['first_tick'].items() if v2>0 and int(k)!=t}
            did=t if e['success'] else (min(g,key=lambda k:(g[k],k)) if g else -1)
            X.append((c,int(s),t,v,'after' if x.index(cmd)<x.index('while') else 'first',x,e['init_state'],did==cab,did,e['success']))
print(len(X),{v:sum(x[3]==v for x in X) for v in ('control','clause','command')})
A=np.array([(x[0],x[3]) for x in X]); S=np.array([x[1] for x in X]); Y=np.array([x[7] for x in X])
for c in ('none','paraphrase'):
    r={v:np.array([Y[(A[:,0]==c)&(A[:,1]==v)&(S==s)].mean() for s in range(42,52)]) for v in ('control','clause','command')}
    for a,b in (('command','control'),('clause','control'),('command','clause')):
        d=r[a]-r[b]; ci=ttest_1samp(d,0).confidence_interval(); nz=d[np.abs(d)>1e-12]; from itertools import product
        rk=__import__('scipy.stats',fromlist=['rankdata']).rankdata(np.abs(nz).round(12)); w=abs((np.sign(nz)*rk).sum()); p=np.mean([abs(np.dot(q,rk))>=w-1e-9 for q in product((-1,1),repeat=len(nz))]); print(c,a,'-',b,'%.1f [%.1f, %.1f] p %.4f n %d'%(100*d.mean(),100*ci.low,100*ci.high,p,len(nz)))
# exploratory: does similarity of the whole sentence explain it? frozen CLIP text features of the policy
Q=json.loads(Path('reports/clause_test_20261227/sentences.json').read_text(encoding='utf-8')); Z=np.load('reports/clause_test_20261227/clip_text.npz',allow_pickle=True); print({k:Z[k].shape for k in Z.files}); print(Q[0])

C=Z['cos']; near=C.argmax(1); T=[x[5] for x in X]; id_={q['text'].lower():q['id'] for q in Q}; I=np.array([id_[t] for t in T]); N=A[:,0]=='none'; rate=np.array([Y[N&(I==i)].mean() for i in range(90)]); ver=np.array([q['version'] for q in Q]); o=np.array([q['order'] for q in Q]); own=np.array([q['task'] for q in Q]); cab=np.array([q['predicted'][0] for q in Q]); assert (np.array([q['id'] for q in Q])==np.arange(90)).all()
lead=C[np.arange(90),cab]-C[np.arange(90),own]
from scipy.stats import spearmanr
for v in ('control','clause','command'):
    m=ver==v; print(v,'cabinet most similar',(m&(near==cab)).sum(),'rate %.3f'%rate[m&(near==cab)].mean(),'| other',(m&(near!=cab)).sum(),'rate %.3f'%rate[m&(near!=cab)].mean(),'| rho rate~lead %.2f'%spearmanr(lead[m],rate[m]).statistic,'| lead %.3f'%lead[m].mean())
m=o=='clause first'
for v in ('clause','command'): k=m&(ver==v); print('clause first',v,'lead %.3f'%lead[k].mean(),'cab cos %.3f'%C[np.arange(90),cab][k].mean(),'rate %.3f'%rate[k].mean())
pairs=[(i,j) for i in range(90) for j in range(90) if ver[i]=='clause' and ver[j]=='command' and Q[i]['task']==Q[j]['task'] and Q[i]['carrier']==Q[j]['carrier'] and o[i]==o[j]]; d=np.array([rate[j]-rate[i] for i,j in pairs]); l=np.array([lead[j]-lead[i] for i,j in pairs]); print('pairs',len(d),'command higher',(d>0).sum(),'mean %.3f'%d.mean(),'| pairs where the clause sentence is at least as similar to the cabinet task',(l<=0).sum(),'mean difference %.3f'%d[l<=0].mean(),'higher in',(d[l<=0]>0).sum())
d=np.array([rate[i]-rate[j] for i in range(90) for j in range(90) if ver[i]=='clause' and ver[j]=='control' and Q[i]['task']==Q[j]['task'] and Q[i]['carrier']==Q[j]['carrier'] and o[i]==o[j]]); print('clause minus control, sentences higher',(d>0).sum(),'of',len(d))
W=N&(A[:,1]=='clause'); print('single-sentence rates in the clause, by task and carrier'); [print(t,[round(float(rate[(ver=='clause')&(own==t)&(np.array([q['carrier'] for q in Q])==c)].mean()),2) for c in range(5)]) for t in (3,4,7)]

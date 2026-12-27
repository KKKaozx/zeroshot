"""Design of the kept-noun test on MiniVLA. Uses only task definitions, gate success with the ORIGINAL instructions, and assumed effects. No paraphrase has been run."""
import itertools, collections, numpy as np
# task: (scene, object, region, word class of the region)
T={6:('K4',None,'bottom drawer','cabinet'),7:('K4','black bowl','bottom drawer','cabinet'),8:('K4','black bowl','cabinet top','cabinet'),9:('K4','wine bottle','bottom drawer','cabinet'),10:('K4','wine bottle','rack','rack'),
11:('K5',None,'top drawer','cabinet'),12:('K5','black bowl','top drawer','cabinet'),13:('K5','black bowl','plate','plate'),14:('K5','black bowl','cabinet top','cabinet'),15:('K5','ketchup','top drawer','cabinet'),
16:('K9','frying pan','shelf','cabinet'),17:('K9','frying pan','cabinet top','cabinet'),18:('K9','frying pan','under shelf','cabinet'),19:('K9','white bowl','cabinet top','cabinet'),20:('K9',None,'stove','stove')}
for i,o in enumerate(('alphabet soup','butter','milk','orange juice','tomato sauce')): T[21+i]=('L2',o,'basket','basket')
for i,o in enumerate(('alphabet soup','butter','cream cheese','ketchup','tomato sauce')): T[26+i]=('L3',o,'tray','tray')
SRC=[t for t in T if T[t][1] and t!=15]          # two nouns, original success >= 40%
def cls(t,keep,D):
    if keep=='object': return 'in' if T[t][1]==T[D][1] else 'out'
    return 'in' if T[t][2]==T[D][2] else 'part' if T[t][3]==T[D][3] else 'out'
scenes=['K4','K5','K9','L2','L3']; tab={}
for D in T:
    r=collections.Counter()
    for t in SRC:
        if T[t][0]!=T[D][0] or t==D: continue
        a=(cls(t,'object',D),cls(t,'place',D)); r[a]+=1
    tab[D]=r; inf=r['in','out']+r['out','in']; print(D,T[D][:3],dict(r),'informative',inf)
info=lambda D: tab[D]['in','out']+tab[D]['out','in']
opt=[[D for D in T if T[D][0]==s] for s in scenes]; n=[sum(info(D) for D in c) for c in itertools.product(*opt)]
print('source tasks',len(SRC),'| informative tasks over all combinations of defaults: min %d median %d max %d; share with >= 6: %.0f%%'%(min(n),np.median(n),max(n),100*np.mean(np.array(n)>=6)))
print('only four scenes have a default: share with >=6: %.0f%%'%(100*np.mean([sum(info(D) for D in c)>=6 for k in range(5) for c in itertools.product(*[o for i,o in enumerate(opt) if i!=k])])))
rng=np.random.default_rng(0)
def flip(d):
    d=np.array(d); d=d[np.abs(d)>1e-12]; m=len(d)
    if m==0: return 1.
    s=np.array(list(itertools.product([-1,1],repeat=m)))@d; return float((np.abs(s)>=abs(d.sum())-1e-9).mean())
goal=np.array([.68,.48,.20,.44])
for name,k in (('as on LIBERO-Goal',1.),('half as strong',.5),('a quarter',.25),('none',0.)):
    for m in (5,6,8,10,12):
        win=0
        for _ in range(1500):
            p=np.clip(rng.choice(goal,m)*k+rng.normal(0,.05,m)*(k>0),0,1)+.03; q=np.full(m,.03)
            a=np.array([rng.beta(max(x,.01)*4,max(1-x,.01)*4,10) for x in p]); b=np.array([rng.beta(x*4,(1-x)*4,10) for x in q])  # sentences differ
            d=rng.binomial(5,a).mean(1)/5-rng.binomial(5,b).mean(1)/5
            win+=d.mean()>=.1-1e-9 and flip(d)<.05
        print('%-20s tasks %2d  P(supported) %.0f%%'%(name,m,win/15))

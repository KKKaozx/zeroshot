"""Second stage of the bowl arm (stove task drawn 4x): chance to support the main test, if a fraction g of the seeds moves towards the new task and the others stay near the present 0-2%."""
import itertools, numpy as np
SG={n:np.array(list(itertools.product([-1,1],repeat=n))) for n in range(1,11)}
def p(d):
    d=d[np.abs(d)>1e-12]; n=len(d)
    if n==0: return 1.
    a=np.abs(d); r=np.array([(a<x).sum()+((a==x).sum()+1)/2 for x in a]); return (np.abs(SG[n]@r)>=abs(np.sign(d)@r)-1e-9).mean()
rng=np.random.default_rng(0); base=np.array([0,.1,0,0,0,0,1/71,0,0,0]); N=np.array([10,10,111,20,7,9,71,23,19,260])
for hi in (.4,.8):
    for g in (0,.3,.5,.7,.9):
        c=[]
        for _ in range(1500):
            q=np.where(rng.random(10)<g,rng.uniform(.05,hi,10),base); d=rng.binomial(N,q)/N-base; c.append(p(d)<.05 and d.mean()>=.1)
        print('rise up to %.0f points, %.0f%% of the seeds respond: %.2f'%(100*hi,100*g,np.mean(c)))
L=np.array([11.0,16.0,12.0,7.3,8.0,8.0,8.4,13.8,8.5,7.0]); w=L.copy(); w[[1,3,4,5]]/=4; print('stage 1 shares',(100*w/w.sum()).round(1)); w=L.copy(); w[9]*=4; print('stage 2 shares',(100*w/w.sum()).round(1))

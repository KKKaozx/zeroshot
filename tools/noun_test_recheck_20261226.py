"""Independent recheck of the noun test from the raw rows (does not import the frozen analysis)."""
import json,itertools,collections
S={q['id']:q for q in json.load(open('reports/noun_test_20261226/sentences.json',encoding='utf-8'))}; C=collections.defaultdict(collections.Counter); seen=set()
for l in open('reports/formal_vla_noun_20261226/episodes.jsonl',encoding='utf-8'):
    e=json.loads(l); assert e['key'] not in seen; seen.add(e['key']); d=sorted((t,int(g)) for g,t in e['goal_first_tick'].items() if t); q=S[e['id']]
    if q['part'] in ('neutral','control'): C[q['noun'],q['carrier']][d[0][1] if d else None]+=1
r=lambda n,c,t: C[n,c][t]/10; oth=['plate','stove','wine bottle','cream cheese','rack','drawer']
a=[(r('bowl',c,5)+r('cabinet',c,5))/2-sum(r(n,c,5) for n in oth)/6 for c in range(12)]; b=[sum(r(n,c,x)-r(n,c,y) for n,x,y in (('plate',3,2),('stove',4,9),('wine bottle',8,7)))/3 for c in range(12)]
def p(v): T=abs(sum(v)); return sum(abs(sum(s*x for s,x in zip(z,v)))>=T-1e-9 for z in itertools.product((1,-1),repeat=12))/4096
print(len(seen),'test 1 %.3f p %.4f | test 2 %.3f p %.4f'%(sum(a)/12,p(a),sum(b)/12,p(b)))
for n in ('bowl','cabinet'): v=[r(n,c,5)-r('object',c,5) for c in range(12)]; w=[r(n,c,5)-r('blicket',c,5) for c in range(12)]; print('exploratory: default rate',n,'minus "object" %.3f (p %.3f), minus "blicket" %.3f (p %.3f)'%(sum(v)/12,p(v),sum(w)/12,p(w)))

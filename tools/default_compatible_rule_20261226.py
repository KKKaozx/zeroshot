"""EXPLORATORY, rule formed after seeing the results of the phrase test. Rule: the default (bowl on top of cabinet) is expected when the one noun that was KEPT also belongs to the default instruction (bowl or cabinet)."""
import json, glob
from collections import defaultdict
S={q['id']:q for q in json.load(open('reports/phrase_test_20261225/sentences_v2.json',encoding='utf-8'))}
KEEP={(3,'place'),(4,'place'),(6,'object'),(8,'object')}   # which noun is replaced -> the kept noun is bowl, bowl, bowl, cabinet
g=defaultdict(list)
for f in glob.glob('reports/formal_vla_phrase_v2_20261225/*.jsonl'):
    for l in open(f,encoding='utf-8'):
        e=json.loads(l); q=S[int(e['ids'][0][1:])]
        if q['part'][0]!='D' or q['task']==5: continue
        o=sorted((t,int(k)) for k,t in e['goal_first_tick'].items() if t and t>0 and int(k)!=q['task'])
        g[(q['task'],q['version']) in KEEP].append((q['id'],(not e['success']) and bool(o) and o[0][1]==5,e['success']))
for k,v in g.items():
    s=defaultdict(list); [s[i].append(d) for i,d,_ in v]
    print('kept noun belongs to default instruction' if k else 'kept noun points elsewhere','| default %d/%d | success %d | sentences with any default %d/%d'%(sum(d for _,d,_ in v),len(v),sum(o for *_,o in v),sum(any(x) for x in s.values()),len(s)))
yes=[(29,36),(2,9),(16,69),(19,79)]; no=[(0,23),(0,28),(0,20),(4,69),(0,71),(2,33)]
for n,x in (('LIBERO-Para, one noun replaced, compatible',yes),('LIBERO-Para, elsewhere',no)): a,b=map(sum,zip(*x)); print(n,a,b,'%.1f%%'%(100*a/b))

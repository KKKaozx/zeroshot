"""Third version of the MiniVLA sentences: the five food names that the food form did not confirm are replaced in all sentences. Versions 1 and 2 stay unchanged."""
import json,re,collections
from pathlib import Path
R=Path(__file__).resolve().parents[1]; O=R/'reports/minivla_sentences_20261226'; S=json.loads((O/'sentences_v2.json').read_text(encoding='utf-8')); W=json.loads((O/'words_v2.json').read_text(encoding='utf-8'))
CH=[('cream cheese','bagel topping','ricotta'),('cream cheese','bagel spread','fresh curd block'),('ketchup','hot dog topping','burger condiment'),('tomato sauce','pizza base','canned puree'),('tomato sauce','marinara','pasta topping')]
V=set(); TR=collections.defaultdict(set)
for f in (R/'training_cache/libero_author_8f1084e/libero/libero/bddl_files/libero_90').glob('*.bddl'): m=re.match(r'((?:KITCHEN|LIVING_ROOM|STUDY)_SCENE\d+)_(.*)',f.stem); V|=set(m[2].split('_')); TR[m[1]].add(m[2].replace('_',' '))
old={w for d in W.values() for v in d.values() for w in v}
for _,a,b in CH: assert a in old and b not in old and set(b.split())&V==set(),(b,set(b.split())&V)
def word(s,t):
    for n,a,b in CH:
        if t and a in W[s].get(n,[]): t=re.sub(r'\b%s\b'%re.escape(a),b,t)
    return t
N=[]
for q in S:
    r=dict(q); r['text']=word(q['scene'],q['text'])
    for k in ('object_noun','place_noun'):
        if k in r: r[k]=word(q['scene'],r[k])
    N.append(r)
W3={s:{n:[word(s,w) for w in v] if n in {c[0] for c in CH} else v for n,v in d.items()} for s,d in W.items()}
seen=collections.Counter((q['scene'],q['text'].lower().rstrip('?')) for q in N); assert max(seen.values())==1; assert not [q for q in N if q['text'].lower() in TR[q['scene']]]; assert not [q for q in N for _,a,_ in CH if re.search(r'\b%s\b'%a,q['text'])]
X=json.loads((R/'reports/minivla_requests_20261226/requests.json').read_text(encoding='utf-8')); assert not {(q['scene'],q['text'].lower()) for q in X}&set(seen); assert len(N)==2675 and [q['id'] for q in N]==[q['id'] for q in S]
for f,x in (('sentences_v3.json',N),('words_v3.json',W3)): (O/f).write_text(json.dumps(x,indent=0),encoding='utf-8')
print('changed',sum(a['text']!=b['text'] for a,b in zip(N,S)))
for _,a,b in CH: q=[x for x in N if re.search(r'\b%s\b'%b,x['text'])]; print('  %-16s -> %-18s %3d | %s'%(a,b,len(q),q[-1]['text']))

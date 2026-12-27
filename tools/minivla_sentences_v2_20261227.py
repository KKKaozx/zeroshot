"""Second version of the MiniVLA sentences: words and patterns replaced after the 200 labels and the reading of the word list. The first version stays unchanged."""
import json,re,collections
from pathlib import Path
R=Path(__file__).resolve().parents[1]; O=R/'reports/minivla_sentences_20261226'; S=json.loads((O/'sentences.json').read_text(encoding='utf-8')); W=json.loads((O/'words.json').read_text(encoding='utf-8'))
CH=[('white bowl','small basin','porridge dish'),('black bowl','basin','porridge dish'),('wine rack','holder','inclined stand'),('wine rack','wooden frame','sloping frame'),('plate','dinner dish','flat piece of tableware'),
 ('alphabet soup','canned broth','letter pasta'),('alphabet soup','pasta broth','ABC pasta'),('alphabet soup','noodle stew','noodle can'),('cream cheese','Philadelphia spread','cheesecake filling')]
PAT=[(r'^(.*) would be better off (.*)$',r'I think \1 should go \2'),(r'^(.*) has been in the wrong spot, its home is (.*)$',r'\1 should have been \2 by now')]
V=set(); TR=collections.defaultdict(set)
for f in (R/'training_cache/libero_author_8f1084e/libero/libero/bddl_files/libero_90').glob('*.bddl'): m=re.match(r'((?:KITCHEN|LIVING_ROOM|STUDY)_SCENE\d+)_(.*)',f.stem); V|=set(m[2].split('_')); TR[m[1]].add(m[2].replace('_',' '))
V-={'of'}      # function word, already used in 'piece of cookware'
old={w for d in W.values() for v in d.values() for w in v}
for _,a,b in CH: assert a in old and b not in old and not set(b.lower().split())&V,(a,b,set(b.lower().split())&V)
def word(s,t):
    for n,a,b in CH:
        if t and a in W[s].get(n,[]): t=re.sub(r'\b%s\b'%re.escape(a),b,t)
    return t
N=[]; c=collections.Counter()
for q in S:
    r=dict(q); r['text']=word(q['scene'],q['text']); c['word']+=r['text']!=q['text']
    for a,b in PAT:
        x=re.sub(a,b,r['text']); c['pattern']+=x!=r['text']; r['text']=x
    for k in ('object_noun','place_noun'):
        if k in r: r[k]=word(q['scene'],r[k])
    c['changed']+=r['text']!=q['text']; N.append(r)
W2={s:{n:[word(s,w) if any(a==w and n==m for m,a,_ in CH) else w for w in v] for n,v in d.items()} for s,d in W.items()}
# checks
for s,d in W2.items():
    v=[w for n,l in d.items() if 'drawer' not in n and 'shelf' not in n for w in l]; assert len(v)==len(set(v)),(s,[w for w in v if v.count(w)>1])
gone=[a for _,a,_ in CH]+['better off','its home is']; left=[(q['scene'],q['text']) for q in N if any(re.search(r'\b%s\b'%re.escape(a),q['text']) for a in gone)]; print('sentences that still contain an old word (other meaning only):',len(left),sorted({(s,a) for s,t in left for a in gone if re.search(r'\b%s\b'%re.escape(a),t)}))
seen=collections.Counter((q['scene'],q['text'].lower().rstrip('?')) for q in N); assert max(seen.values())==1; assert not [q for q in N if q['text'].lower() in TR[q['scene']]]
X=json.loads((R/'reports/minivla_requests_20261226/requests.json').read_text(encoding='utf-8')); assert not {(q['scene'],q['text'].lower()) for q in X}&set(seen)
assert [q['id'] for q in N]==[q['id'] for q in S] and collections.Counter(q['part'] for q in N)=={'A':650,'B':165,'C':1860}
for f,x in (('sentences_v2.json',N),('words_v2.json',W2)): (O/f).write_text(json.dumps(x,indent=0),encoding='utf-8')
print(len(N),dict(c)); 
for _,a,b in CH: print('  %-20s -> %-24s %3d sentences | %s'%(a,b,sum(b in q['text'] for q in N),next(q['text'] for q in N if b in q['text'] and q['part']=='C')))
[print('  ',q['text']) for q in N if q['text'].startswith('I think the') or q['text'].endswith('by now')][:0]; print([q['text'] for q in N if q['text'].startswith('I think ')][:4],[q['text'] for q in N if q['text'].endswith(' by now')][:4])

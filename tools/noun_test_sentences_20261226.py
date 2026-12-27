"""Noun test (teacher email 19): sentences in which only ONE noun of the LIBERO-Goal scene is recognisable, with the predicted task of each rule. Text only, no policy is run.
Rule R (ours): 1) the noun is in the default instruction -> the default task; 2) otherwise the training task that contains the noun; if several, the one sharing most nouns with the default instruction.
Rule O (competitor): the training task that ACTS ON the noun (plate: push the plate; stove: turn on the stove; cabinet: open its drawer); nouns that are never acted on, or are acted on in several tasks, follow R.
Rule S (baseline): the training instruction most similar to the sentence (TF-IDF, cosine).
-> reports/noun_test_20261226/sentences.json"""
import json, math, re, collections
from pathlib import Path
R = Path(__file__).resolve().parents[1]; O = R/'reports/noun_test_20261226'
TR = [x['text'].lower() for x in sorted((r for r in json.load(open(R/'deployment/vla_adapter_eval_v1/eval_texts.json', encoding='utf-8'))['tasks'] if r['suite'] == 'libero_goal'), key=lambda r: r['task_id']) for x in [dict(text=x['texts'][0])]]
NOUNS = ['bowl', 'cabinet', 'plate', 'stove', 'wine bottle', 'cream cheese', 'rack', 'drawer']; DEFAULT = 5; CONTROL = ['object', 'blicket']
has = lambda t, n: re.search(r'\b%s\b' % n, t) is not None
T = {n: [i for i, t in enumerate(TR) if has(t, n)] for n in NOUNS}; NT = [{n for n in NOUNS if has(t, n)} for t in TR]
NEUTRAL = ['do something with the {}', 'use the {}', 'deal with the {}', 'work with the {}', 'now handle the {}', 'please interact with the {}', 'your task involves the {}', 'perform a task with the {}', 'start with the {}', 'the {} needs your attention', 'the {} is your target', 'this job is about the {}']
OBJ = ['put the {} somewhere else', 'put the {} away', 'please put the {} elsewhere', 'put the {} where it belongs', 'now put the {} down somewhere']
PLC = ['put something {} the {}', 'please put an item {} the {}', 'put an object {} the {}', 'put one thing {} the {}', 'now put something else {} the {}']
w = lambda t: re.findall(r'[a-z]+', t.lower())
df = collections.Counter(x for t in TR for x in set(w(t))); idf = {x: math.log(11/(1+c))+1 for x, c in df.items()}
def vec(t):
    c = collections.Counter(x for x in w(t) if x in idf); v = {x: k*idf[x] for x, k in c.items()}; n = math.sqrt(sum(a*a for a in v.values())) or 1; return {x: a/n for x, a in v.items()}
V = [vec(t) for t in TR]
def ruleS(t):
    s = [sum(vec(t).get(x, 0)*a for x, a in v.items()) for v in V]; m = max(s); return [i for i, x in enumerate(s) if x > m-1e-9], [round(x, 3) for x in s]
def ruleR(n):
    if n not in T: return []
    if DEFAULT in T[n]: return [DEFAULT]
    k = {i: len(NT[i] & NT[DEFAULT]) for i in T[n]}; return [i for i in T[n] if k[i] == max(k.values())]
ACT = {'plate': [2], 'stove': [9], 'cabinet': [0]}
S = []
def add(part, carrier, noun, text):
    s, sc = ruleS(text); S.append(dict(id=len(S), part=part, carrier=carrier, noun=noun, text=text, tasks_with_noun=T.get(noun, []), rule_R=ruleR(noun), rule_O=ACT.get(noun, ruleR(noun)), rule_S=s if noun in T else []))
for c, f in enumerate(NEUTRAL):
    for n in NOUNS+CONTROL: add('neutral' if n in T else 'control', c, n, f.format(n))
for c, f in enumerate(OBJ):
    for n in ('bowl', 'plate', 'wine bottle', 'cream cheese'): add('object role', c, n, f.format(n))
for c, f in enumerate(PLC):
    for n in ('bowl', 'plate', 'stove', 'cabinet', 'rack'): add('place role', c, n, f.format('in' if n == 'bowl' else 'on', n))
if __name__ == '__main__':
    tw = {x for t in TR for x in w(t)}-{'the'}
    for q in S:
        rest = set(w(q['text']))-set(w(q['noun']))
        assert not (rest & tw) if q['part'] in ('neutral', 'control') else (rest & tw) <= {'put', 'on', 'in'}, q
        assert [n for n in NOUNS if has(q['text'], n)] == ([q['noun']] if q['noun'] in T else [])
    old = {' '.join(w(p['text'])) for f in ('deployment/vla_adapter_para_v1/para_texts.json', 'deployment/vla_adapter_phrase_v2/para_texts.json') for k in ('originals', 'paraphrases') for p in json.load(open(R/f, encoding='utf-8'))[k]}
    X = [' '.join(w(q['text'])) for q in S]; assert len(set(X)) == len(X) and not set(X) & old
    O.mkdir(exist_ok=True); json.dump(S, open(O/'sentences.json', 'w', encoding='utf-8'), indent=1)
    print(TR); print(len(S), collections.Counter(q['part'] for q in S))
    for p in ('neutral', 'object role', 'place role'):
        for n in NOUNS:
            x = [q for q in S if q['part'] == p and q['noun'] == n]
            if x: print('%-12s %-13s in tasks %-16s R %-7s O %-7s S %s' % (p, n, T[n], x[0]['rule_R'], x[0]['rule_O'], collections.Counter(str(q['rule_S']) for q in x)))

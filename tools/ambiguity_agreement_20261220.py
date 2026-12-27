"""Agreement between the two ambiguity labellers on the distinct sentences. Uses no rollout and no margin."""
import collections, json
from pathlib import Path
P = Path(__file__).resolve().parents[1] / 'deployment/vla_adapter_para_v1'
D = json.load(open(P/'para_texts.json', encoding='utf-8'))['paraphrases']; F = json.load(open(P/'ambiguous_list.json', encoding='utf-8'))['flags']
L = {(r['task_id'], r['text']): r['tasks'] for r in json.load(open(P/'ambiguous_llm.json', encoding='utf-8'))['labels']}
rule = {}
for p in D: rule[p['task_id'], ' '.join(p['text'].lower().split())] = p['id'] in F
assert set(rule) == set(L); n = len(rule)
llm = {k: len(v) != 1 for k, v in L.items()}
c = collections.Counter((rule[k], llm[k]) for k in rule); a, b, d, e = c[True, True], c[True, False], c[False, True], c[False, False]
po = (a+e)/n; pe = ((a+b)*(a+d)+(d+e)*(b+e))/n**2; kappa = (po-pe)/(1-pe)
print('n', n, '| both', a, '| rules only', b, '| model only', d, '| neither', e, '| agreement %.3f kappa %.3f' % (po, kappa))
print('either', a+b+d, '| model: more than one', sum(len(v) > 1 for v in L.values()), 'none', sum(not v for v in L.values()), 'single but another task', sum(len(v) == 1 and v[0] != k[0] for k, v in L.items()))
print('per task  (rules, model, n):', {t: (sum(rule[k] for k in rule if k[0] == t), sum(llm[k] for k in rule if k[0] == t), sum(k[0] == t for k in rule)) for t in range(10)})
import random; random.seed(0)
for name, want in (('model only', (False, True)), ('rules only', (True, False))):
    ks = [k for k in rule if (rule[k], llm[k]) == want]
    for k in random.sample(ks, min(14, len(ks))): print(name, k, L[k])
(P/'ambiguity_agreement.json').write_text(json.dumps({'n': n, 'both': a, 'rules_only': b, 'model_only': d, 'neither': e, 'agreement': po, 'kappa': kappa, 'either': a+b+d}, indent=1), encoding='utf-8')

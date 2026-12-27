"""Second version of the phrase-test sentences (teacher email 18): the 445 sentences of version 1 unchanged, with the same ids, plus the 260 sentences of part C with the clause BEFORE the command.
Text only. Also writes, for every pair of part D, what the two explanations predict. -> reports/phrase_test_20261225/sentences_v2.json, part_D_predictions.json"""
import json, collections, hashlib, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent)); import phrase_test_sentences_20261225 as v1
O = v1.O; raw = (O/'sentences.json').read_bytes(); assert hashlib.sha256(raw).hexdigest() in (O/'frozen_before_run.txt').read_text(encoding='utf-8')
S = json.loads(raw); PART = 'C2 clause first'
for q in [q for q in S if q['part'] == 'C action phrase']:
    c = v1.core(q['task'], q['carrier']); clause = q['text'][len(c)+1:]; assert q['text'] == c+' '+clause and clause.startswith('while I ')
    S.append(dict(q, part=PART, text=clause[0].upper()+clause[1:]+', '+c, id=len(S), clause_after_id=q['id']))
T = [v1.n(q['text']) for q in S]; assert len(S) == 705 and len(set(T)) == 705 and [q['id'] for q in S] == list(range(705)) and not (set(v1.ORIG) | {x for a in v1.TRAIN+v1.TEST for x in a}) & set(T)
for q in S[445:]: assert sorted(T[q['id']].split()) == sorted(T[q['clause_after_id']].split())      # the same words, only the order differs
(O/'sentences_v2.json').write_text(json.dumps(S, indent=1, ensure_ascii=False), encoding='utf-8')
# part D, for every pair. P: the default task is caused by an unfamiliar place noun. W: it is caused by the word "bowl" together with an unrecognised rest.
D = collections.defaultdict(dict)
for q in S:
    if q['part'] == 'D new noun': D[q['task'], q['carrier']][q['version']] = q
out = []
for (t, c), v in sorted(D.items()):
    if t == 5: continue      # the default task itself: left out, as before
    b = {k: 'bowl' in v1.n(v[k]['text']).split() for k in ('place', 'object')}; w = 'place' if b['place'] and not b['object'] else 'object' if b['object'] and not b['place'] else 'equal'; assert not (b['place'] and b['object'])
    out.append(dict(task=t, carrier=c, new_place=v['place']['text'], new_object=v['object']['text'], new_place_id=v['place']['id'], new_object_id=v['object']['id'], bowl_in_new_place=b['place'], bowl_in_new_object=b['object'],
                    place_noun_explanation='place', bowl_word_explanation=w, agree=w == 'place', vague=v['place']['vague'] or v['object']['vague']))
(O/'part_D_predictions.json').write_text(json.dumps(out, indent=1, ensure_ascii=False), encoding='utf-8')
print(len(S), collections.Counter(q['part'] for q in S)); print(collections.Counter((p['task'], p['bowl_word_explanation']) for p in out)); [print(q['text']) for q in S[445::47]]; [print(p['new_place'], '|', p['new_object'], '|', p['bowl_word_explanation']) for p in out[::5]]

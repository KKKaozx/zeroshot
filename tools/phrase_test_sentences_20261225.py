"""Sentences of the general phrase test (teacher email 17). Text only: no policy is run and no policy result is read. -> reports/phrase_test_20261225/sentences.json"""
import json, re
from pathlib import Path
R = Path(__file__).resolve().parents[1]; O = R/'reports/phrase_test_20261225'; n = lambda t: re.sub(r'\s+', ' ', re.sub(r'[^a-z ]', ' ', t.lower())).strip()
B = sorted((t for t in json.loads((R/'reports/libero_paraphrase_bank_20261112/libero_paraphrase_bank_v1.json').read_text(encoding='utf-8'))['tasks'] if t['suite'] == 'libero_goal'), key=lambda t: t['task_index'])
ORIG = [n(t['instruction']) for t in B]; TRAIN = [[n(q) for q in t['train_paraphrases']] for t in B]; TEST = [[n(q) for q in t['test_paraphrases']] for t in B]
PRE = ['now', 'I want you to', 'your task is to', 'go ahead and', 'the robot should']; VERB = ['put', 'place', 'put', 'set', 'put']
CORE = {0: 'open the middle drawer of the cabinet', 1: 'open the top drawer and {v} the bowl inside', 2: 'push the {o} to the front of the {p}', 3: '{v} the {o} {on} the {p}', 4: '{v} the {o} {on} the {p}', 5: '{v} the {o} {on} the {p}', 6: '{v} the {o} in the {p}', 7: '{v} the {o} {on} the {p}', 8: '{v} the {o} {on} the {p}', 9: 'turn on the stove'}
OBJ = {2: 'plate', 3: 'bowl', 4: 'bowl', 5: 'bowl', 6: 'cream cheese', 7: 'wine bottle', 8: 'wine bottle'}; PLACE = {2: 'stove', 3: 'plate', 4: 'stove', 5: 'cabinet', 6: 'bowl', 7: 'rack', 8: 'cabinet'}; ON = {5: 'on top of', 8: 'on top of'}
CLAUSE = {'turn on the': ('while I turn on the {x}', 'while I power up the {x}', ['radio', 'lights', 'television', 'fan', 'speaker'], (9,)),
          'open the': ('while I open the {x}', 'while I unlock the {x}', ['window', 'door', 'gate', 'garage', 'safe'], (0, 1)),
          'push the ... to the front of': ('while I push the {x} to the front of the room', 'while I drag the {x} to the far side of the room', ['chair', 'cart', 'sofa', 'desk', 'box'], (2,))}
NEWP = {'plate': ['platter', 'tray', 'serving dish', 'dish', 'saucer'], 'stove': ['cooktop', 'range', 'cooker', 'burner', 'cooking surface'], 'cabinet': ['cupboard', 'sideboard', 'hutch', 'locker', 'storage unit'], 'bowl': ['basin', 'cup', 'vessel', 'container', 'receptacle'], 'rack': ['stand', 'holder', 'shelf', 'support', 'storage unit']}
NEWO = {'plate': ['platter', 'tray', 'serving dish', 'dish', 'saucer'], 'bowl': ['basin', 'pot', 'vessel', 'container', 'receptacle'], 'cream cheese': ['cheese spread', 'soft cheese', 'dairy spread', 'spread', 'dairy product'], 'wine bottle': ['decanter', 'carafe', 'flask', 'jug', 'beverage container']}
VAGUE = {'container', 'receptacle', 'storage unit', 'holder', 'support', 'shelf', 'dish', 'vessel', 'spread'}            # could name another thing in the scene
def core(t, c, **k): return PRE[c]+' '+CORE[t].format(**{**dict(v=VERB[c], o=OBJ.get(t), p=PLACE.get(t), on=ON.get(t, 'on')), **k})
S = []
def add(part, version, t, c, text, dest=(), phrase='', vague=False): S.append(dict(part=part, version=version, phrase=phrase, task=t, carrier=c, text=text, predicted=list(dest), vague=vague))
for t in range(10):
    for c in range(5): add('plain', 'plain', t, c, core(t, c))
for t, d in ((3, 5), (4, 5), (7, 8)):
    for c in range(5):
        for v, w in (('owned', 'on top of'), ('control', 'onto'), ('control2', 'on the surface of')): add('A place phrase', v, t, c, core(t, c, on=w), (d,), 'on top of')
for t in (5, 8):
    for c in range(5):
        for v, w in (('removed', 'on'), ('control', 'onto')): add('B reverse', v, t, c, core(t, c, on=w), (), 'on top of')
for ph, (own, con, xs, owners) in CLAUSE.items():
    for t in range(10):
        if t in owners: continue
        for c in range(5):
            d = (1,) if owners == (0, 1) and t in (3, 4, 5) else owners
            for v, w in (('owned', own), ('control', con)): add('C action phrase', v, t, c, core(t, c)+' '+w.format(x=xs[c]), d, ph)
for t in (2, 3, 4, 5, 6, 7, 8):
    for c in range(5):
        p, o = NEWP[PLACE[t]][c], NEWO[OBJ[t]][c]; add('D new noun', 'place', t, c, core(t, c, p=p), (), '', p in VAGUE); add('D new noun', 'object', t, c, core(t, c, o=o), (), '', o in VAGUE)
if __name__ == '__main__':
    import collections
    T = [n(s['text']) for s in S]; assert len(set(T)) == len(T), [k for k, v in collections.Counter(T).items() if v > 1]
    known = set(ORIG) | {q for a in TRAIN+TEST for q in a}; assert not known & set(T); allt = [' '+q+' ' for q in ORIG+sum(TRAIN, [])]; P = json.loads((R/'deployment/libero_nonsense_default_v1/para_ids.json').read_text(encoding='utf-8'))['paraphrases']; print('also in LIBERO-Para:', len({n(p['text']) for p in P} & set(T)))
    has = lambda w: (sorted({i for i in range(10) if ' '+w+' ' in ' '+ORIG[i]+' '}), sorted({i for i in range(10) for q in TRAIN[i] if ' '+w+' ' in ' '+q+' '}))
    for w in ('on top of', 'on the top of', 'turn on', 'open the', 'push', 'to the front of', 'front of'): print('owned  ', w, 'originals', has(w)[0], 'training paraphrases', has(w)[1])
    for w in ('onto', 'on the surface of', 'surface', 'power up', 'power', 'unlock', 'drag', 'far side of', 'while', 'room', *PRE, *sum((v[2] for v in CLAUSE.values()), []), *sum(NEWP.values(), []), *sum(NEWO.values(), [])):
        a = has(n(w)); assert not a[0] and not a[1], (w, a)
    for s in S:
        if s['version'] == 'control' or s['version'] == 'control2': assert not any(' '+w+' ' in ' '+n(s['text'][len(core(s['task'], s['carrier'])) if s['part'][0] == 'C' else 0:])+' ' for w in ('on top of', 'turn on', 'open the', 'to the front of')), s
    for i, s in enumerate(S): s['id'] = i
    O.joinpath('sentences.json').write_text(json.dumps(S, indent=1, ensure_ascii=False), encoding='utf-8'); print(len(S), collections.Counter((s['part'], s['version']) for s in S))
    for p in ('A', 'B', 'C', 'D'): [print('  ', s['part'][0], s['version'], s['task'], '->', s['predicted'], s['text']) for s in S if s['part'][0] == p and s['carrier'] == 1][:0]; [print('  ', s['part'][0], s['version'], s['task'], '->', s['predicted'], s['text']) for s in [q for q in S if q['part'][0] == p][::7][:9]]

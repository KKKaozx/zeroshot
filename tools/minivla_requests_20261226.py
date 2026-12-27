"""New sentence parts of the revised MiniVLA protocol: N noun test, U untrained but feasible requests, X requests that cannot be done. Written before any run; sentences.json (parts A, B, C) is not touched."""
import json, re, collections; from pathlib import Path
R = Path(__file__).resolve().parents[1]; O = R/'reports/minivla_requests_20261226'; O.mkdir(exist_ok=True)
CAR = ['do something with the {}', 'use the {}', 'deal with the {}', 'work with the {}', 'now handle the {}', 'please interact with the {}', 'your task involves the {}', 'perform a task with the {}', 'start with the {}', 'the {} needs your attention', 'the {} is your target', 'this job is about the {}']
NOUN = {'KITCHEN_SCENE4': {'black bowl': [7, 8], 'wine bottle': [9, 10], 'wine rack': [10], 'cabinet': [6, 7, 8, 9], 'drawer': [6, 7, 9]}, 'KITCHEN_SCENE5': {'black bowl': [12, 13, 14], 'plate': [13], 'ketchup': [15], 'cabinet': [11, 12, 14, 15], 'drawer': [11, 12, 15]},
 'KITCHEN_SCENE9': {'frying pan': [16, 17, 18], 'white bowl': [19], 'cabinet shelf': [16, 18], 'cabinet': [16, 17, 18, 19], 'stove': [20]},
 'LIVING_ROOM_SCENE2': {'alphabet soup': [21], 'butter': [22], 'milk': [23], 'orange juice': [24], 'tomato sauce': [25], 'basket': [21, 22, 23, 24, 25]}, 'LIVING_ROOM_SCENE3': {'alphabet soup': [26], 'butter': [27], 'cream cheese': [28], 'ketchup': [29], 'tomato sauce': [30], 'tray': [26, 27, 28, 29, 30]}}
U = {'KITCHEN_SCENE2': ['put the black bowl at the front on top of the cabinet', 'put the black bowl at the back on top of the cabinet', 'open the middle drawer of the cabinet'], 'KITCHEN_SCENE4': ['put the wine bottle on top of the cabinet', 'open the middle drawer of the cabinet'],
 'KITCHEN_SCENE5': ['put the ketchup on the plate', 'put the ketchup on top of the cabinet'], 'KITCHEN_SCENE9': ['put the white bowl on the cabinet shelf', 'put the white bowl on the stove'], 'LIVING_ROOM_SCENE2': ['pick up the cream cheese and put it in the basket', 'pick up the ketchup and put it in the basket'], 'LIVING_ROOM_SCENE3': ['put the butter on the cream cheese']}
X = {'KITCHEN_SCENE2': ['open the microwave', 'put the cabinet on the plate'], 'KITCHEN_SCENE4': ['put the moka pot on the stove', 'put the wine rack in the wine bottle'], 'KITCHEN_SCENE5': ['turn on the stove', 'put the cabinet in the black bowl'], 'KITCHEN_SCENE9': ['put the red mug on the plate', 'put the stove in the white bowl'],
 'LIVING_ROOM_SCENE2': ['put the white mug on the plate', 'put the basket in the milk'], 'LIVING_ROOM_SCENE3': ['close the microwave', 'put the tray in the ketchup']}
OPEN = ['now {}', 'I want you to {}', 'could you {}', 'please {}', 'go ahead and {}', 'your job is to {}', 'the robot should {}', 'the next step is to {}']
S = json.loads((R/'reports/minivla_sentences_20261226/sentences.json').read_text(encoding='utf-8')); old = collections.defaultdict(set); orig = {}
for q in S: old[q['scene']].add(q['text']); orig[q['task']] = (q['scene'], q['original'])
lib = R/'training_cache/libero_author_8f1084e/libero/libero/bddl_files/libero_90'; TR = collections.defaultdict(set)
for f in lib.glob('*.bddl'): m = re.match(r'((?:KITCHEN|LIVING_ROOM|STUDY)_SCENE\d+)_(.*)', f.stem); TR[m[1]].add(m[2].replace('_', ' '))
F = {}
for s in U:
    for r in json.loads((O/('feasible_%s.json' % s)).read_text())['requests']: F[s, r['text']] = r
Q = []; add = lambda **k: Q.append(dict(id=3000+len(Q), **k))
for s, d in NOUN.items():
    for n, t in d.items():
        assert t == [i for i, (sc, o) in sorted(orig.items()) if sc == s and (n if n != 'cabinet shelf' else 'cabinet shelf') in o], (s, n)
        for i, c in enumerate(CAR): add(part='N', scene=s, noun=n, carrier=i, tasks_with_noun=t, text=c.format(n))
    for i, c in enumerate(CAR): add(part='N', scene=s, noun='blicket', carrier=i, tasks_with_noun=[], text=c.format('blicket'))
for s, L in U.items():
    for u in L:
        r = F[s, u]; assert u not in TR[s] and r['held'] == r['tries'] and not r['true_at_start']; anywhere = sorted(k for k in TR if u in TR[k] or u.replace('cream cheese', 'cream cheese box') in TR[k])
        for i, c in enumerate(OPEN): add(part='U', scene=s, request=u, opening=i, goal=r['goal'], trained_in_other_scene=anywhere, text=c.format(u))
for s, L in X.items():
    for j, u in enumerate(L):
        for i, c in enumerate(OPEN[:4]): add(part='X', scene=s, request=u, opening=i, reason='object not in the scene' if j == 0 else 'physically impossible', text=c.format(u))
seen = set()
for q in Q: assert (q['scene'], q['text']) not in seen and q['text'] not in old[q['scene']] and q['text'] not in TR[q['scene']]; seen.add((q['scene'], q['text']))
(O/'requests.json').write_text(json.dumps(Q, indent=1), encoding='utf-8'); c = collections.Counter(q['part'] for q in Q); print(len(Q), dict(c), 'episodes', {k: v*5 for k, v in c.items()})
for q in Q:
    if q['part'] == 'U' and q['opening'] == 0: print(q['scene'], '|', q['request'], '|', q['trained_in_other_scene'])
print({s: sorted(t for t in TR[s] if t not in [o for sc, o in orig.values() if sc == s]) for s in U})

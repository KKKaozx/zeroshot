"""Object test of "on top of" (docs/OBJECT_TEST_PROTOCOL_20261229_en.md): sentences, episodes and goals. Used by the runner, the analysis and the checks; no model and no simulator here."""
import hashlib, json, re
from pathlib import Path
R = Path(__file__).resolve().parents[2]; D = R/'reports/object_test_20261229'; O = R/'reports/formal_object_test_20261229'
BASE = R/'training_cache/libero_author_8f1084e/libero/libero'; SCENES = (1, 2, 4, 5, 9, 10); LONG = {s: 'KITCHEN_SCENE%d' % s for s in SCENES}; FORM = {'source': 'main_source', 'clause': 'main_clause'}
TASKS = {s: sorted(p.stem for p in (BASE/'bddl_files/libero_90').glob(n+'_*.bddl')) for s, n in LONG.items()}       # all trained tasks of a scene, in the order of their file names
words = lambda stem: re.sub(r'^KITCHEN_SCENE\d+_', '', stem).replace('_', ' ')                                       # the instruction used in training is the file name
PLACE = {1: 'wooden_cabinet_1_top_side', 2: 'wooden_cabinet_1_top_side', 4: 'white_cabinet_1_top_side', 5: 'white_cabinet_1_top_side', 9: 'wooden_two_layer_shelf_1_top_side', 10: 'wooden_cabinet_1_top_side'}
MOVE = {1: ['akita_black_bowl_1'], 2: ['akita_black_bowl_1', 'akita_black_bowl_2', 'akita_black_bowl_3'], 4: ['akita_black_bowl_1', 'wine_bottle_1'], 5: ['akita_black_bowl_1', 'ketchup_1'],
        9: ['chefmate_8_frypan_1', 'white_bowl_1'], 10: ['akita_black_bowl_1', 'butter_1', 'butter_2', 'chocolate_pudding_1']}
NAME = {(1, 'black bowl', ''): 'akita_black_bowl_1', (2, 'black bowl', ' at the front'): 'akita_black_bowl_1', (2, 'black bowl', ' in the middle'): 'akita_black_bowl_2', (2, 'black bowl', ' at the back'): 'akita_black_bowl_3',
        (4, 'black bowl', ''): 'akita_black_bowl_1', (4, 'wine bottle', ''): 'wine_bottle_1', (5, 'black bowl', ''): 'akita_black_bowl_1', (5, 'ketchup', ''): 'ketchup_1', (9, 'frying pan', ''): 'chefmate_8_frypan_1', (9, 'white bowl', ''): 'white_bowl_1',
        (10, 'black bowl', ''): 'akita_black_bowl_1', (10, 'butter', ' at the front'): 'butter_1', (10, 'butter', ' at the back'): 'butter_2', (10, 'chocolate pudding', ''): 'chocolate_pudding_1'}
WHERE = {(1, 'on the plate'): ('on', 'plate_1'), (2, 'on the plate'): ('on', 'plate_1'), (5, 'on the plate'): ('on', 'plate_1'), (4, 'in the bottom drawer of the cabinet'): ('in', 'white_cabinet_1_bottom_region'), (4, 'on the wine rack'): ('on', 'wine_rack_1_top_region'),
         (5, 'in the top drawer of the cabinet'): ('in', 'white_cabinet_1_top_region'), (10, 'in the top drawer of the cabinet'): ('in', 'wooden_cabinet_1_top_region'), (9, 'on the stove'): ('on', 'flat_stove_1_cook_region')}
ONTOP = {1: ['put the black bowl on top of the cabinet'], 2: ['put the middle black bowl on top of the cabinet'], 4: ['put the black bowl on top of the cabinet'], 5: ['put the black bowl on top of the cabinet'],
         9: ['put the frying pan on top of the cabinet', 'put the white bowl on top of the cabinet'], 10: ['close the top drawer of the cabinet and put the black bowl on top of it']}
S = json.loads((D/'sentences_draft.json').read_text(encoding='utf-8')); assert len(S) == 420 and [q['id'] for q in S] == list(range(420))
for q in S:
    q['s'] = int(q['scene'][13:]); q['name'] = NAME[q['s'], q['object'], q['pos']]; p, z = WHERE[q['s'], q['dest']]; q['ask'] = [p, q['name'], z]
    q['command'] = 'K%d | %s%s | %s' % (q['s'], q['object'], q['pos'], q['dest'])
    # the outcome: which objects count when they are on top of the cabinet. Kitchen 2: any of the three black bowls (the trained task moves the middle one); kitchen 9: the object that is named; otherwise the black bowl
    q['count'] = MOVE[2] if q['s'] == 2 else [q['name']] if q['s'] == 9 else ['akita_black_bowl_1']
BY = {q['id']: q for q in S}; ORIG = [(s, t) for s in SCENES for t in TASKS[s] if s in (1, 10) or words(t) in ONTOP[s]]; assert len(ORIG) == 16
for s, w in ONTOP.items(): assert set(w) <= {words(t) for t in TASKS[s]}, s


def jobs(part, form=None):
    """part: orig, one, main (needs the form chosen in step 1), dest. An episode ends when the requested task is completed, otherwise after 400 steps."""
    if part == 'orig': return [dict(part='orig', key='orig:%s:%d' % (t, k), id=None, text=words(t), s=s, env=t, state=k) for s, t in ORIG for k in range(30, 40)]
    p = FORM[form] if part == 'main' else part; J = [dict(part=part, key='%s:%d:%d' % (part, q['id'], k), id=q['id'], text=q['text'], s=q['s'], env=TASKS[q['s']][0], state=k) for q in S if q['part'] == p for k in range(30, 35)]
    return sorted(J, key=lambda j: SCENES.index(j['s']))


sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()
LOCKED = [Path(__file__).with_name(n) for n in ('design.py', 'run_object.py', 'analyse.py', 'selftest.py')]+[R/'docs/OBJECT_TEST_PROTOCOL_20261229_en.md', D/'sentences_draft.json', R/'deployment/minivla_libero90_v1/load_minivla.py']


def locked():
    """True if the lock file exists and nothing has changed since."""
    f = D/'frozen_before_run.txt'
    if not f.exists(): return False
    want = dict(reversed(l.split('  ', 1)) for l in f.read_text(encoding='utf-8').splitlines() if re.match(r'[0-9a-f]{64}  ', l)); have = {p.relative_to(R).as_posix(): sha(p) for p in LOCKED}
    if want != have: raise SystemExit('锁定以后有文件变了：'+', '.join(k for k in have if want.get(k) != have[k]))
    return True


if __name__ == '__main__':
    n = {p: len(jobs(p, 'source')) for p in ('orig', 'one', 'main', 'dest')}; print(n, sum(n.values())); assert sum(n.values()) == 1660 and len(jobs('main', 'clause')) == n['main']
    print(*[q['command']+'  '+str(q['ask'])+'  counted: '+', '.join(q['count']) for q in S if q['opening'] == 0 and q['version'] == 'control' and q['form'] != 'clause'], sep='\n'); print(*[words(t) for _, t in ORIG], sep='\n')

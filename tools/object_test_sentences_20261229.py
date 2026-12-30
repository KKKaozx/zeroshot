"""Draft sentences of the object test of "on top of" (MiniVLA). No model is run here."""
import json, re
from pathlib import Path
from collections import Counter
R = Path(__file__).resolve().parents[1]
OPEN = ['now', 'I want you to', 'go ahead and', 'your task is to', 'the robot should']
L = json.loads((R / 'reports/clause_test_20261227/sentences.json').read_text(encoding='utf-8'))
L = L if isinstance(L, list) else next(v for v in L.values() if isinstance(v, list))
CL = []
for x in L:
    m = re.match(r'While (.+? )onto( .+?), ', x['text'])
    if m and m.groups() not in CL:
        CL.append(m.groups())
CL = CL[:5]
assert len(CL) == 5, CL


def K(s, o, d, own, tr, pos=''):
    """scene, object words, destination, owner of an "on top of" task?, trained command?, position words"""
    return dict(scene='KITCHEN_SCENE%d' % s, object=o, pos=pos, dest=d, owner=own, trained=tr)


B, T, P = 'in the bottom drawer of the cabinet', 'in the top drawer of the cabinet', 'on the plate'
ONE = [K(1, 'black bowl', P, 1, 1), K(2, 'black bowl', P, 1, 1, ' at the front'), K(2, 'black bowl', P, 1, 1, ' in the middle'), K(2, 'black bowl', P, 1, 1, ' at the back')]
MAIN = [K(4, 'black bowl', B, 1, 1), K(4, 'black bowl', 'on the wine rack', 1, 0), K(4, 'wine bottle', B, 0, 1), K(4, 'wine bottle', 'on the wine rack', 0, 1),
        K(5, 'black bowl', T, 1, 1), K(5, 'black bowl', P, 1, 1), K(5, 'ketchup', T, 0, 1), K(5, 'ketchup', P, 0, 0),
        K(10, 'black bowl', T, 1, 1), K(10, 'butter', T, 0, 1, ' at the front'), K(10, 'butter', T, 0, 1, ' at the back'), K(10, 'chocolate pudding', T, 0, 1)]
DEST = [dict(c) for c in ONE] + [K(4, 'black bowl', 'on the wine rack', 1, 0), K(5, 'ketchup', P, 0, 0), K(9, 'frying pan', 'on the stove', 1, 0), K(9, 'white bowl', 'on the stove', 1, 0)]
out = []


def add(part, c, form, version, k, text):
    out.append(dict(id=len(out), part=part, form=form, version=version, opening=k, text=text, **c))


def source(part, c):
    for k, o in enumerate(OPEN):
        for v, w in (('control', 'on'), ('phrase', 'on top of')):
            add(part, c, 'source', v, k, f"{o} put the {c['object']}{c['pos']} that is {w} the table {c['dest']}")


def clause(part, c, third):
    for k, o in enumerate(OPEN):
        a, b = CL[k]
        onto = c['dest'].replace('on the', 'onto the', 1) if third else c['dest']
        rows = [('control', 'onto', onto), ('clause', 'on top of', onto)]
        if third:
            rows.append(('command', 'onto', c['dest'].replace('on the', 'on top of the', 1)))
        for v, x, d in rows:
            add(part, c, 'clause', v, k, f"While {a}{x}{b}, {o} put the {c['object']}{c['pos']} {d}")


for c in ONE:
    source('one', c)
    clause('one', c, True)
for c in MAIN:
    source('main_source', c)
    clause('main_clause', c, False)
for c in DEST:
    for k, o in enumerate(OPEN):
        for v, w in (('control', 'onto the'), ('phrase', 'on top of the')):
            add('dest', c, 'dest', v, k, f"{o} put the {c['object']}{c['pos']} {c['dest'].replace('on the', w, 1)}")

assert len({(x['part'], x['scene'], x['text']) for x in out}) == len(out)
have = {(x['part'], x['scene'], x['text']) for x in out}
for x in out:                                    # the two versions differ only in the phrase
    if x['form'] == 'source' and x['version'] == 'phrase':
        assert (x['part'], x['scene'], x['text'].replace('on top of', 'on')) in have
    if x['version'] == 'command':                # word-identical with the clause version
        y = [y for y in out if y['version'] == 'clause' and y['part'] == 'one' and (y['scene'], y['pos'], y['opening']) == (x['scene'], x['pos'], x['opening'])]
        assert len(y) == 1 and Counter(x['text'].split()) == Counter(y[0]['text'].split())
D = R / 'reports/object_test_20261229'
D.mkdir(exist_ok=True)
(D / 'sentences_draft.json').write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding='utf-8')
n = Counter(x['part'] for x in out)
assert n['main_source'] == n['main_clause']
print(dict(n))
print('episodes: one %d, main (one form) %d, dest %d, originals 160, total %d' % (n['one'] * 5, n['main_source'] * 5, n['dest'] * 5, (n['one'] + n['main_source'] + n['dest']) * 5 + 160))
for p, f in (('one', 'clause'), ('main_clause', 'clause'), ('dest', 'dest')):
    print(p, f, *[x['text'] for x in out if x['part'] == p and x['form'] == f][:3], sep='\n   ')
print('main, source form:', *[x['scene'][13:] + ' ' + x['text'] for x in out if x['part'] == 'main_source' and x['opening'] == 0 and x['version'] == 'phrase'], sep='\n   ')
print(CL)

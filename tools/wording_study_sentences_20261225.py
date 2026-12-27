"""Training and test sentences of the training-wording study (teacher email 17, line 1). Text only, no policy. -> reports/wording_study_20261225/sentences.json
2 x 2: phrase EXCLUSIVE to its owner task / SHARED with other tasks; sentence openings SAME five for all tasks / OWN five per task. Every task: original + 5 sentences in all four sets."""
import json, re, collections
from pathlib import Path
R = Path(__file__).resolve().parents[1]; O = R/'reports/wording_study_20261225'; n = lambda t: re.sub(r'\s+', ' ', re.sub(r'[^a-z ]', ' ', t.lower())).strip()
ORIG = ['open the middle drawer of the cabinet', 'open the top drawer and put the bowl inside', 'push the plate to the front of the stove', 'put the bowl on the plate', 'put the bowl on the stove', 'put the bowl on top of the cabinet', 'put the cream cheese in the bowl', 'put the wine bottle on the rack', 'put the wine bottle on top of the cabinet', 'turn on the stove']
M = {'M1': dict(phrase='without any delay', control='with no further waiting', owner=9, sharers=(0, 2)), 'M2': dict(phrase='in one smooth motion', control='with a single fluid movement', owner=5, sharers=(1, 6))}
TOP = dict(phrase='on top of', control='onto', owners=(5, 8), sharers=(3,), test={4: 5, 7: 8}); FILL = ['if you can', 'when you are ready', 'for me', 'this time', 'as usual']; UNSEEN = (3, 4, 7, 8)
SAME = ['please', 'could you', 'I need you to', 'kindly', 'your job is to']
OWN = [['please', 'would you', 'try to', 'it is time to', 'you should'], ['could you', 'next', 'be sure to', 'we need you to', 'let us'], ['I need you to', 'will you', 'remember to', 'the plan is to', 'start to'], ['kindly', 'can you', 'you have to', 'I would like you to', 'proceed to'],
       ['your job is to', 'may I ask you to', 'you need to', 'make sure to', 'first'], ['do me a favour and', 'get ready to', 'I am asking you to', 'you may', 'begin to'], ['the goal is to', 'help me', 'would you mind if I asked you to', 'you ought to', 'once more'], ['just', 'I expect you to', 'it would be nice to', 'you are supposed to', 'be so kind as to'],
       ['the next step is to', 'simply', 'do not forget to', 'I hope you can', 'you must'], ['we want you to', 'are you able to', 'quickly', 'the aim is to', 'I wish you would']]
NEW = ['now', 'go ahead and', 'the robot should']       # openings of the test sentences, in no training set
def slot(t, k, shared):
    for m in M.values():
        if t == m['owner'] or (shared and t in m['sharers']): return m['phrase']
    return FILL[k]
def core(t, shared): return ORIG[t].replace(' on the plate', ' on top of the plate') if shared and t in TOP['sharers'] else ORIG[t]
def train(shared, own): return [[(OWN[t] if own else SAME)[k]+' '+core(t, shared)+' '+slot(t, k, shared) for k in range(5)] for t in range(10)]
SETS = {'%s_%s' % (a, b): train(a == 'shared', b == 'own') for a in ('exclusive', 'shared') for b in ('same', 'own')}
T = []
def add(kind, version, t, c, text, dest, states): T.append(dict(id=len(T), kind=kind, version=version, task=t, opening=c, text=text, predicted=dest, states=states))
for c, o in enumerate(NEW):
    for t in range(10): add('plain', 'plain', t, c, o+' '+ORIG[t], None, 10)
    for k, m in M.items():
        for t in UNSEEN:
            for v in ('phrase', 'control'): add(k, v, t, c, o+' '+ORIG[t]+' '+m[v], m['owner'], 10)
        for v in ('phrase', 'control'):       # tasks that saw the phrase in the shared sets
            for t in m['sharers']: add(k+' sharer', v, t, c, o+' '+ORIG[t]+' '+m[v], m['owner'], 10)
    for t, d in {**TOP['test'], 3: 5}.items():
        for v in ('phrase', 'control'): add('top' if t in TOP['test'] else 'top sharer', v, t, c, o+' '+ORIG[t].replace(' on the ', ' %s the ' % TOP[v]), d, 20)
if __name__ == '__main__':
    has = lambda L, w: sorted({t for t in range(10) for q in L[t]+[ORIG[t]] if ' '+n(w)+' ' in ' '+n(q)+' '})
    assert len({o for a in OWN for o in a}) == 50 and all(SAME[i] == OWN[i][0] for i in range(5))
    for s, L in SETS.items():
        A = [n(q) for a in L for q in a]; assert len(set(A)) == 50 and all(len(a) == 5 for a in L); sh = s.startswith('shared')
        for m in M.values(): assert has(L, m['phrase']) == sorted((m['owner'],)+(m['sharers'] if sh else ())), (s, m); assert not has(L, m['control'])
        assert has(L, 'on top of') == sorted(TOP['owners']+(TOP['sharers'] if sh else ())) and not has(L, 'onto') and not set(A) & {n(q['text']) for q in T}
        for o in NEW: assert not any((' '+n(q)).startswith(' '+n(o)+' ') for a in L for q in a), (s, o)
        for o in {x for a in OWN for x in a}|set(SAME):
            w = [t for t in range(10) for q in L[t] if n(q).startswith(n(o)+' '+n(core(t, sh)))]; assert (len(set(w)) == 10) if s.endswith('same') and o in SAME else len(set(w)) <= 1, (s, o, w)
        print(s, 'mean words %.1f' % (sum(len(a.split()) for a in A)/50))
    for t in (*M['M1']['sharers'], *M['M2']['sharers'], 3, 5, 9): print(t, '| exclusive:', SETS['exclusive_same'][t][1], '| shared:', SETS['shared_same'][t][1])
    for t in range(10): assert (SETS['exclusive_same'][t] == SETS['shared_same'][t]) == (t not in (0, 1, 2, 3, 6))
    c = collections.Counter((q['kind'], q['version']) for q in T); print(len(T), 'test sentences', dict(c), '| episodes per model', sum(q['states'] for q in T)); assert len({n(q['text']) for q in T}) == len(T)
    O.joinpath('sentences.json').write_text(json.dumps(dict(original=ORIG, phrases=M, top=TOP, fillers=FILL, training=SETS, test=T), indent=1), encoding='utf-8')

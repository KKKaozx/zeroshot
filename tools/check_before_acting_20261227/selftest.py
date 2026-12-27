"""End-to-end test with made-up data in a temporary folder: python selftest.py <seed> <signal strength 0-1> [folder]"""
import collections, contextlib, io, json, shutil, sys, tempfile, time
from pathlib import Path
import numpy as np
seed, power = int(sys.argv[1]), float(sys.argv[2]); rng = np.random.default_rng(seed); import data as d
tmp = Path(tempfile.mkdtemp(prefix='check_', dir=d.R/'training_cache/tmp')); d.O = tmp/'O'; d.O.mkdir(); import core as c, analyse as a; a.F = tmp/'F'; a.F.mkdir(); dump = lambda p, L: p.write_text(''.join(json.dumps(r)+'\n' for r in L), encoding='utf-8'); t0 = time.time()
Q, refs, image, saved = d.vla(); L = [dict(scene='goal', text=d.clean(x), rewrites=['r%d %s' % (k, d.clean(x)) for k in range(5 if i % 50 else 3)]) for i, (_, _, x) in enumerate(Q)]; dump(d.O/'qwen_rewrite_vla.jsonl', L); RW = {r['text']: r['rewrites'] for r in L}; W = np.load(d.R/'reports/preexec_look_20261225.npz')['Y'] == 1; (d.O/'chunks_vla').mkdir(); need = collections.defaultdict(dict)
for i, row in enumerate(image):
    for s, f in enumerate(row): need[int(f)][Q[i][2]] = (saved[i, s], .15+.6*power*W[i, s])
for f, v in need.items():
    T, E = list(v), [x for x, _ in v.values()]
    for x, (e, sd) in v.items():
        for y in RW[d.clean(x)]: T.append(y); E.append(e+rng.normal(0, sd, e.shape))
    np.savez(d.O/'chunks_vla'/('image_%03d.npz' % f), text=np.array(T), E=np.stack(E), Z=rng.normal(size=(len(v), 60)))
np.savez(d.O/'chunks_vla/demos.npz', X=rng.normal(size=(500, 60)))
tasks, TR, M = d.mini(); dump(d.O/'qwen_rewrite_mini.jsonl', [dict(scene=q['scene'], text=d.clean(q['text']), rewrites=['r%d %s' % (k, d.clean(q['text'])) for k in range(5)]) for q in M]); (d.O/'mini_stats.json').write_text(json.dumps(dict(q99=[1.]*7, q01=[-1.]*7))); (d.O/'chunks_mini').mkdir(); np.savez(d.O/'chunks_mini/demos.npz', X=rng.normal(size=(300, 60)))
pos = lambda q: [g for g, _ in TR[q['scene']]].index(q['task']); two = list({(q['scene'], d.clean(q['text'])): q for q in M}.values()); dump(d.O/'qwen_choose_mini.jsonl', [dict(scene=q['scene'], text=d.clean(q['text']), answer=pos(q) if q['part'] == 'C' and rng.random() < .9 else int(rng.integers(len(TR[q['scene']])))) for q in two])
dump(d.O/'qwen_none_mini.jsonl', [dict(scene=q['scene'], text=d.clean(q['text']), answer=[pos(q)] if q['part'] == 'C' and rng.random() < .85 else [int(rng.integers(len(TR[q['scene']])))] if rng.random() < .3 else []) for q in two])
by = collections.defaultdict(list); [by[q['env'], s].append(q) for q in M for s in q['states']]; run = collections.defaultdict(list); truth = collections.Counter()
for (e, s), L in by.items():
    R = rng.normal(0, .4, (len(TR[tasks[e]['scene']]), 8, 7)); T, E, X = [], [], []; g = [k for k, _ in TR[tasks[e]['scene']]]
    for q in L:
        bad = rng.random() < (.25 if q['part'] == 'C' else .5); to = int(rng.integers(len(g))) if bad or q['part'] != 'C' else g.index(q['task']); ch = R[to]+rng.normal(0, .15, (8, 7)); T.append(q['text']); E.append(ch); X += [('r%d %s' % (k, d.clean(q['text'])), ch+rng.normal(0, .15+.6*power*bad, (8, 7))) for k in range(5)]; first = {str(g[to]): int(rng.integers(50, 300))} if bad or q['part'] == 'C' and rng.random() < .8 else {}
        if q['part'] == 'C' and str(q['task']) in first: bad = False
        truth[q['part'], 'wrong' if [k for k in first if int(k) != q['task']] else 'right' if first else 'nothing'] += 1; p = 'C' if q['part'] == 'C' else 'new'; run[p].append(dict(key='%s:%s:%d:%d' % (p, q['id'], e, s), text=q['text'], goal_first_tick=first, new_goal_first_tick={}, first_chunk=ch.tolist()))
    np.savez(d.O/'chunks_mini'/('env%02d_state%d.npz' % (e, s)), text=np.array(T+[x for x, _ in X]), E=np.stack(E+[x for _, x in X]), Z=rng.normal(size=(len(T), 60)), refs=R, empty=np.zeros((8, 7)))
quiet = io.StringIO(); keep_R = d.R
with contextlib.redirect_stdout(quiet): a.select()
sel = json.loads((d.O/'selection.json').read_text()); print('\n'.join(l for l in quiet.getvalue().splitlines() if 'CHOSEN' in l or 'leaving' in l or 'chosen' in l or 'fewer' in l))
tr = a.translations(); N = {(q['env'], g, s) for q in M for k in ('choose', 'none') for g in [a.goal_of(k, tr, q, TR)] if g is not None for s in q['states']}; run['orig'] = [dict(key='orig:orig:%d:%d' % (e, s), goal_first_tick={str(e): 90}, new_goal_first_tick={}) for e in range(31) for s in range(5)]; run['T'] = [dict(key='T:to%d:%d:%d' % (g, e, s), goal_first_tick={str(g): 90}, new_goal_first_tick={}) for e, g, s in N if e != g]
for p, L in run.items(): dump(a.F/(p+'.jsonl'), L)
a.check_lock = lambda: None; a.final(); r = json.loads((d.O/'results.json').read_text()); n = {p: sum(v for (q, _), v in truth.items() if q == p) for p in 'CUX'}
for p in 'CUX': assert np.allclose(r['methods'][p+' | direct']['shares'][:3], [truth[p, k]/n[p] for k in ('right', 'wrong', 'nothing')]), p      # the counts put in come out again
run['C'].pop(); dump(a.F/'C.jsonl', run['C']); (d.O/'results.json').unlink()
try: 
    with contextlib.redirect_stdout(io.StringIO()): a.final()
    raise SystemExit('missing episode accepted')
except AssertionError as x: assert 'missing episodes: 1' in str(x); print('a missing episode is refused')
shutil.rmtree(tmp); print('SELFTEST_OK seed %d strength %.1f, %.0f s' % (seed, power, time.time()-t0))

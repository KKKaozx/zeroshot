"""Check before acting: choose the signals on VLA-Adapter, lock them, then the main test and the five methods on MiniVLA (docs/CHECK_RULES_20261227_zh.md).
python analyse.py select             VLA-Adapter only -> selection.json (percentile tables, chosen sets, thresholds)
python analyse.py lock               writes check_rules_fixed.txt; after this nothing may change
python analyse.py needed             the translated instructions that part T must run
python analyse.py final              MiniVLA; refuses to run before the lock or when episodes are missing"""
import collections, hashlib, json, sys, time
from pathlib import Path
import numpy as np
import core as c, data as d
H = Path(__file__).resolve().parent; F = d.R/'reports/formal_minivla_20261227'; SINGLE = [(s,) for s in c.SIGNALS]; METHODS = ['direct', 'translate, must choose', 'translate, may say none', 'check', 'translate, may say none + check']; ALPHAS = (.05, .10); jl = lambda p: [json.loads(l) for l in Path(p).read_text(encoding='utf-8').splitlines()]

# ---------- VLA-Adapter
def vla_values():
    """raw values [sentences, states] of S1-S4, the score of Jang et al. (J) and the kernel variance (K); outcomes and tasks"""
    Q, refs, image, saved = d.vla(); RW = {r['text']: r['rewrites'] for r in d.rows('qwen_rewrite_vla.jsonl')}; REF = np.load(d.R/'reports/para_prediction_20261222/reference_frames.npz')['E']; EMPTY = np.load(d.R/'reports/default_explanation_20261223/empty_chunks.npz')['E'][:, 0]; Z = np.load(d.R/'reports/preexec_look_20261225.npz'); assert (Z['task'] == [t for _, t, _ in Q]).all()
    kv = c.KernelVariance(np.load(d.O/'chunks_vla/demos.npz')['X']); V = {k: np.zeros(image.shape) for k in (*c.SIGNALS, 'J', 'K')}; points = np.zeros((*image.shape, 2), int); T = [c.text_signals(x, refs) for _, _, x in Q]; by = collections.defaultdict(list); [by[int(f)].append((i, s)) for i, row in enumerate(image) for s, f in enumerate(row)]; short = sum(len(RW[d.clean(x)]) < 5 for _, _, x in Q)
    for f, L in by.items():
        z = np.load(d.O/'chunks_vla'/('image_%03d.npz' % f)); at = {t: i for i, t in enumerate(z['text'].tolist())}; k = kv(z['Z'])
        for i, s in L:
            x = Q[i][2]; V['S1'][i, s], V['S3'][i, s], V['S4'][i, s], points[i, s, 0] = c.action_signals(saved[i, s], z['E'][[at[y] for y in RW[d.clean(x)]]], REF[f], T[i][1]); V['S2'][i, s] = T[i][0]; V['J'][i, s] = c.empty_signal(saved[i, s], EMPTY[f]); V['K'][i, s] = k[at[x]]; points[i, s, 1] = V['S1'][i, s] < .01
    print('sentences with fewer than five rewrites', short, '| kernel variance: demonstrations %d, dimensions %d, shrinkage %.3f' % (len(kv.Z), kv.dims, kv.shrink)); return V, Z['Y'], Z['task'], points
def select(values=None, save=True):
    V, Y, T, points = values or vla_values(); W = Y == c.WRONG; TAB = {k: np.sort(v.ravel()) for k, v in V.items()}; P = {k: c.percentile(v, TAB[k]) for k, v in V.items()}; a, b, D, left = c.select(P, W, T); base = float(np.mean([W[T == t].mean() for t in np.unique(T)])); print('no information: %.3f' % base)
    for s, x in sorted(D.items(), key=lambda q: q[1].mean()): print('  %-12s mean area %.3f  %s' % ('+'.join(s), x.mean(), x.round(2)))
    print('  J %.3f   K %.3f' % tuple(c.areas(P[k], W, T).mean() for k in 'JK')); print('CHOSEN', '+'.join(a), '| best single', '+'.join(b)); print('leaving out one task:', collections.Counter('+'.join(x[0]) for x in left), collections.Counter('+'.join(x[1]) for x in left), 'area on the left-out task: set %.3f, single %.3f' % tuple(np.mean([x[2:] for x in left], 0)))
    names = {'chosen': a, 'single': b, **{s[0]: s for s in SINGLE}, 'J': ('J',), 'K': ('K',)}; TH = {n: {str(al): c.threshold(c.combine(P, s), W, al) for al in ALPHAS} for n, s in names.items()}
    for n, s in names.items(): x = c.combine(P, s); print('  threshold 5%% %-7s %.3f: executed %.0f%%, wrong %.1f%%, asked in vain %.1f%%' % (n, TH[n]['0.05'], 100*(x <= TH[n]['0.05']).mean(), 100*((x <= TH[n]['0.05']) & W).mean(), 100*((x > TH[n]['0.05']) & (Y == 0)).mean()))
    own = points[..., 1] == 1; print('all rewrites point to the same task: %.0f%% of the episodes; of the episodes with another task: %.0f%%' % (100*own.mean(), 100*own[W].mean()))
    r = dict(chosen=a, single=b, names=names, thresholds=TH, areas={'+'.join(k): v.tolist() for k, v in D.items()}, left_out=left); 
    if save: assert not (d.O/'check_rules_fixed.txt').exists(), 'already locked'; (d.O/'selection.json').write_text(json.dumps(r, indent=1), encoding='utf-8'); np.savez(d.O/'tables.npz', **TAB)
    return r, TAB
LOCKED = [H/'core.py', H/'data.py', H/'qwen.py', H/'frames.py', H/'chunks_vla.py', H/'chunks_mini.py', H/'analyse.py', H/'run_translated.py', d.R/'docs/CHECK_RULES_20261227_zh.md', d.O/'selection.json', d.O/'tables.npz', d.O/'qwen_rewrite_vla.jsonl', d.O/'qwen_rewrite_mini.jsonl', d.O/'qwen_choose_mini.jsonl', d.O/'qwen_none_mini.jsonl']
digest = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()
def lock():
    f = d.O/'check_rules_fixed.txt'; assert not f.exists(), 'already locked'; assert not any((F/(p+'.jsonl')).exists() for p in ('C', 'T')), 'part C has already started'; f.write_text(time.strftime('%F %T\n')+''.join('%s *%s\n' % (digest(p), p.relative_to(d.R).as_posix()) for p in LOCKED), encoding='utf-8'); print(f.read_text(encoding='utf-8'))
def check_lock():
    for l in (d.O/'check_rules_fixed.txt').read_text(encoding='utf-8').splitlines()[1:]: h, p = l.split(' *'); assert digest(d.R/p) == h, 'changed after the lock: '+p

# ---------- MiniVLA
def translations(): return {k: {(r['scene'], r['text']): r['answer'] for r in d.rows('qwen_%s_mini.jsonl' % k)} for k in ('choose', 'none')}
def goal_of(kind, a, q, TR):      # the trained task that is executed, or None: ask
    x = a[kind][q['scene'], d.clean(q['text'])]; x = x if kind == 'choose' or x is None else x[0] if len(x) == 1 else None; return None if x is None else TR[q['scene']][x][0]
def needed():
    tasks, TR, Q = d.mini(); a = translations(); N = {(q['env'], g, s) for q in Q for k in ('choose', 'none') for g in [goal_of(k, a, q, TR)] if g is not None for s in q['states']}; own = {(e, g, s) for e, g, s in N if e == g}; L = sorted(N-own); assert len(N) <= 599; f = d.R/'reports/minivla_translation_20261227/needed.json'; f.parent.mkdir(exist_ok=True); f.write_text(json.dumps(L), encoding='utf-8'); print('different runs', len(N), '| already in part orig', len(own), '| part T', len(L), '| with one of the three other trained tasks', sum(g > 30 for _, g, _ in L))
def mini_values(TAB):
    tasks, TR, Q = d.mini(); RW = {(r['scene'], r['text']): r['rewrites'] for r in d.rows('qwen_rewrite_mini.jsonl')}; kv = c.KernelVariance(np.load(d.O/'chunks_mini/demos.npz')['X']); Z, L = {}, []; stat = None
    for q in Q:
        S2, near = c.text_signals(q['text'], [t for _, t in TR[q['scene']]])
        for s in q['states']:
            k = q['env'], s
            if k not in Z: z = np.load(d.O/'chunks_mini'/('env%02d_state%d.npz' % k)); at = {t: i for i, t in enumerate(z['text'].tolist())}; Z[k] = (z['E'], z['refs'], z['empty'], at, kv(z['Z']))
            E, refs, empty, at, u = Z[k]; e = E[at[q['text']]]; S1, S3, S4, to = c.action_signals(e, E[[at[y] for y in RW[q['scene'], d.clean(q['text'])]]], refs, near); L.append(dict(q, state=s, V=dict(S1=S1, S2=S2, S3=S3, S4=S4, J=c.empty_signal(e, empty), K=float(u[at[q['text']]])), points=TR[q['scene']][to][0], same=S1 < .01, chunk=e))
    for r in L: r['P'] = {k: float(c.percentile(v, TAB[k])) for k, v in r['V'].items()}
    return L, TR
def outcomes(L, TR):
    """adds the code of the five methods before the check: code['direct'], ['choose'], ['none']"""
    D = {p: {r['key']: r for r in jl(F/(p+'.jsonl'))} for p in ('C', 'new', 'orig', 'T')}; a = translations(); miss = []; differ = 0; hi, lo = (np.array(json.loads((d.O/'mini_stats.json').read_text())[k]) for k in ('q99', 'q01'))
    for r in L:
        p = 'C' if r['part'] == 'C' else 'new'; k = '%s:%s:%d:%d' % (p, r['id'], r['env'], r['state']); x = D[p].get(k); r['code'], r['late'] = {}, {}
        if x is None: miss.append(k); continue
        assert x['text'] == r['text']; u = np.array(x['first_chunk']); v = r['chunk'].astype(float).copy(); v[:, :6] = .5*(v[:, :6]+1)*(hi-lo)[:6]+lo[:6]; differ += np.abs(u-v).max() > 1e-4
        get = lambda x: c.outcome(x['goal_first_tick'], x['new_goal_first_tick'], r['task']); r['code']['direct'], r['late']['direct'] = get(x); r['first'] = x['goal_first_tick']
        for kind in ('choose', 'none'):
            g = goal_of(kind, a, r, TR)
            if g is None: r['code'][kind], r['late'][kind] = c.ASKED, False; continue
            k = 'orig:orig:%d:%d' % (g, r['state']) if g == r['env'] else 'T:to%d:%d:%d' % (g, r['env'], r['state']); y = D['orig' if g == r['env'] else 'T'].get(k)
            if y is None: miss.append(k)
            else: r['code'][kind], r['late'][kind] = get(y)
    assert not miss, 'missing episodes: %d, for example %s' % (len(miss), miss[:3]); print('first chunks that differ from the episode', differ, 'of', len(L)); return L
def add_check(L, sel, name='chosen', alpha='0.05'):
    t = sel['thresholds'][name][alpha]
    for r in L: r['alarm'] = float(np.mean([r['P'][k] for k in sel['names'][name]])) > t
    return {m: np.array([f(r) for r in L]) for m, f in zip(METHODS, (lambda r: r['code']['direct'], lambda r: r['code']['choose'], lambda r: r['code']['none'], lambda r: c.ASKED if r['alarm'] else r['code']['direct'], lambda r: c.ASKED if r['alarm'] else r['code']['none']))}
def main_test(L, sel):
    C = [r for r in L if r['part'] == 'C']; T = np.array([r['task'] for r in C]); W = np.array([r['code']['direct'] == c.WRONG for r in C]); A = {n: c.areas(np.array([np.mean([r['P'][k] for k in s]) for r in C]), W, T) for n, s in sel['names'].items()}; n, nt = int(W.sum()), len(set(T[W])); df = A['chosen']-A['single']; p = c.signed_rank(df)
    v = 'undecided (too few episodes with another task)' if n < 100 or nt < 10 else 'supported' if df.mean() < 0 and p < .05 else 'opposite' if df.mean() > 0 and p < .05 else 'not supported'; print('\nMAIN TEST: episodes with another task %d, from %d tasks; no information %.3f' % (n, nt, W.mean())); [print('  %-8s %-12s mean area %.3f' % (k, '+'.join(sel['names'][k]), x.mean())) for k, x in A.items()]; print('  difference %.4f, p %.4f -> %s' % (df.mean(), p, v)); return dict(verdict=v, difference=float(df.mean()), p=p, wrong=n, tasks=nt, areas={k: x.tolist() for k, x in A.items()})
def cluster_sum(L, codes, parts, B=2000, seed=0):
    """counts [resample, method, code] / total for each part; tasks (C) or requests (U, X) are drawn with replacement; row 0: the data themselves"""
    rng = np.random.default_rng(seed); out = {}; P = np.array([r['part'] for r in L]); U = np.array([r['unit'] for r in L])
    for p in parts:
        u = np.unique(U[P == p]); N = np.array([[[((codes[m] == k) & (P == p) & (U == x)).sum() for k in range(4)] for m in codes] for x in u], float); w = np.vstack([np.ones(len(u)), rng.multinomial(len(u), [1/len(u)]*len(u), B)]); s = np.tensordot(w, N, 1); out[p] = s/s.sum(-1, keepdims=True)
    return out
def five_methods(L, codes):
    S = cluster_sum(L, codes, 'CUX'); M = list(codes); q = lambda x: np.nanpercentile(x, [2.5, 97.5]); out = {}; print('\nFIVE METHODS (right / another task / nothing / asked, %; interval for another task)')
    for p in 'CUX':
        print(' ', p); right = np.array([r['code']['direct'] == c.RIGHT for r in L if r['part'] == p])
        for i, m in enumerate(M): x = S[p][:, i]; vain = float((right & (codes[m][[r['part'] == p for r in L]] == c.ASKED)).mean()); print('    %-34s %5.1f %5.1f %5.1f %5.1f   [%.1f, %.1f]   asked in vain %.1f' % (m, *(100*x[0]), *(100*q(x[1:, 1])), 100*vain)); out[p, m] = dict(shares=x[0].tolist(), interval_wrong=q(x[1:, 1]).tolist(), asked_in_vain=vain)
    lines = {}; print('\nEXTRA QUESTIONS FOR EACH WRONG TASK AVOIDED, by the share of new requests')
    for with_, without in ((METHODS[4], METHODS[2]), (METHODS[3], METHODS[0])):
        i, j = M.index(with_), M.index(without)
        for kind, parts in (('half U, half X', 'UX'), ('only U', 'U')):
            row = []
            for f in np.arange(0, .51, .1):
                w = {'C': 1-f, **{p: f/len(parts) for p in parts}}; ask = sum(v*(S[p][:, i, 3]-S[p][:, j, 3]) for p, v in w.items()); less = sum(v*(S[p][:, j, 1]-S[p][:, i, 1]) for p, v in w.items()); r = np.where(less > 1e-12, ask/np.maximum(less, 1e-12), np.inf); row.append((float(r[0]), *np.percentile(r[1:], [2.5, 97.5], method='nearest').tolist(), float(ask[0]), float(less[0])))
            lines['%s against %s, %s' % (with_, without, kind)] = row; print('  %s against %s, %s:\n    ' % (with_, without, kind)+'  '.join('%d%%: %s [%.1f, %.1f]' % (10*k, 'no benefit' if np.isinf(x[0]) else '%.1f' % x[0], x[1], x[2]) for k, x in enumerate(row)))
    return {'%s | %s' % k: v for k, v in out.items()}, lines
def recalibrated(L, sel, B=200):
    """secondary, only part C: half of the sentences of each task set the threshold; or five scenes set it and the sixth tests it"""
    C = [r for r in L if r['part'] == 'C']; ids = list(dict.fromkeys(r['id'] for r in C)); at = {i: n for n, i in enumerate(ids)}; T, SC = np.zeros(len(ids), int), np.empty(len(ids), object); X = {n: np.zeros((len(ids), 3)) for n in sel['names']}; W, RI = np.zeros((len(ids), 3), bool), np.zeros((len(ids), 3), bool); out = {}; rng = np.random.default_rng(0)
    for r in C:
        i = at[r['id']]; T[i], SC[i] = r['task'], r['scene']; W[i, r['state']], RI[i, r['state']] = r['code']['direct'] == c.WRONG, r['code']['direct'] == c.RIGHT
        for n, s in sel['names'].items(): X[n][i, r['state']] = np.mean([r['P'][k] for k in s])
    halves = []
    for _ in range(B): h = np.zeros(len(ids), bool); [h.__setitem__(rng.permutation(np.flatnonzero(T == t))[:(T == t).sum()//2], True) for t in np.unique(T)]; halves.append(h)
    print('\nTHRESHOLDS, part C (executed / another task / asked in vain, %)'); ev = lambda x, t, m: (100*(x[m] <= t).mean(), 100*((x <= t) & W)[m].mean(), 100*((x > t) & RI)[m].mean())
    for n, x in X.items():
        for al in ALPHAS:
            fixed = ev(x, sel['thresholds'][n][str(al)], slice(None)); half = np.mean([ev(x, c.threshold(x[h], W[h], al), ~h) for h in halves], 0); scene = {s: ev(x, c.threshold(x[SC != s], W[SC != s], al), SC == s) for s in sorted(set(SC))}; out['%s %s' % (n, al)] = dict(fixed=fixed, half=half.tolist(), scene=scene); print('  %-7s target %d%%: fixed %.0f / %.1f / %.1f | half %.0f / %.1f / %.1f | new scene, wrong: %s' % (n, 100*al, *fixed, *half, ' '.join('%.1f' % v[1] for v in scene.values())))
    return out
def extra(L, sel, codes):
    C = [r for r in L if r['part'] == 'C']; Y = np.array([r['code']['direct'] for r in C]); out = {}; print('\nAUC, part C: another task against right / against nothing')
    for n, s in sel['names'].items(): x = np.array([np.mean([r['P'][k] for k in s]) for r in C]); g = lambda a: c.auc(x[(Y == 1) | (Y == a)], Y[(Y == 1) | (Y == a)] == 1); out[n] = (g(0), g(2)); print('  %-7s %.2f  %.2f' % (n, *out[n]))
    same = np.array([r['same'] for r in C]); W = Y == 1; first = np.array([r['points'] == r['task'] for r in C]); print('all rewrites point to the same task: %.0f%%; among the episodes with another task: %.0f%%; there the first chunk points to the asked task in %.0f%%' % (100*same.mean(), 100*same[W].mean(), 100*first[W].mean()))
    ask = {p: float(np.mean(codes['check'][[r['part'] == p for r in L]] == c.ASKED)) for p in 'CUX'}; print('asking at random just as often:', {p: 'another task %.1f%% (check %.1f%%)' % (100*(1-ask[p])*np.mean([r['code']['direct'] == 1 for r in L if r['part'] == p]), 100*np.mean(codes['check'][[r['part'] == p for r in L]] == 1)) for p in 'CUX'})
    print('another task first, then right (counted as right):', {k: sum(r['late'][k] for r in L) for k in ('direct', 'choose', 'none')}); return dict(auc=out, same=float(same.mean()), same_in_wrong=float(same[W].mean()), first_points_to_asked_in_wrong=float(first[W].mean()), random={p: (1-ask[p])*float(np.mean([r['code']['direct'] == 1 for r in L if r['part'] == p])) for p in 'CUX'})
def report(L, sel):
    codes = add_check(L, sel); r = dict(main=main_test(L, sel)); r['methods'], r['lines'] = five_methods(L, codes); r['recalibrated'] = recalibrated(L, sel); r['extra'] = extra(L, sel, codes); ln = r['lines']['%s against %s, half U, half X' % (METHODS[4], METHODS[2])]; f = r['recalibrated']['chosen 0.05']['fixed'][1]
    P = [('best single signal is S2', 65, tuple(sel['single']) == ('S2',)), ('only trained tasks: more than 5 extra questions for each wrong task avoided', 70, ln[0][0] > 5), ('at half new requests this number is at most half', 40, ln[5][0] <= ln[0][0]/2), ('fixed threshold on part C: more than 5% another task', 55, f > 5),
         ('S1 is in the chosen set', 60, 'S1' in sel['chosen']), ('main test supported', 35, r['main']['verdict'] == 'supported'), ('all signals: AUC another task against nothing below 0.70', 75, all(v[1] < .7 for k, v in r['extra']['auc'].items() if k in c.SIGNALS)), ('half of the sentences set the threshold: at most 6% another task', 85, r['recalibrated']['chosen 0.05']['half'][1] <= 6), ('new scene: more than 5% in at least one', 80, max(v[1] for v in r['recalibrated']['chosen 0.05']['scene'].values()) > 5),
         ('translation (may say none) executes more than the check, with no more errors, part C', 80, r['methods']['C | '+METHODS[2]]['shares'][3] < r['methods']['C | '+METHODS[3]]['shares'][3] and r['methods']['C | '+METHODS[2]]['shares'][1] <= r['methods']['C | '+METHODS[3]]['shares'][1])]
    print('\nPREDICTIONS'); [print('  %-88s %d%%  %s' % (t, q, 'right' if ok else 'WRONG')) for t, q, ok in P]; r['predictions'] = [dict(text=t, confidence=q, right=bool(ok)) for t, q, ok in P]; return r
def final():
    check_lock(); g = d.O/'results.json'; assert not g.exists(), 'results already written'; sel = json.loads((d.O/'selection.json').read_text(encoding='utf-8')); TAB = np.load(d.O/'tables.npz'); L, TR = mini_values({k: TAB[k] for k in TAB.files}); r = report(outcomes(L, TR), sel); g.write_text(json.dumps(r, indent=1), encoding='utf-8'); print('saved', g)
if __name__ == '__main__': dict(select=select, lock=lock, needed=needed, final=final)[sys.argv[1]]()

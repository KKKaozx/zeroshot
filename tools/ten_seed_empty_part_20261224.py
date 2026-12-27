"""The parts that need no paraphrase episodes: integrity, default of each model, hold-still control, teacher's closest-chunk rule (DEFAULT_RULE_TEST.md),
agreement of the three non-instructions (NONSENSE_NOTES.md 1), adapter gap with / without paraphrase training (addendum section 3a). -> empty_part.json"""
import collections, importlib.util, json, re, sys
from pathlib import Path
import numpy as np
from scipy.stats import binomtest, wilcoxon
sys.dont_write_bytecode = True
R = Path(__file__).resolve().parents[1]; s_ = importlib.util.spec_from_file_location('a', R/'tools/ten_seed_default_20261223.py'); a = importlib.util.module_from_spec(s_); s_.loader.exec_module(a)
C = a.O/'cluster_20261224'; EM, NO = C/'libero-empty-default-v1', C/'libero-nonsense-default-v1'; out = {}
E, _, miss = a.load(EM, Path('no_such_folder')); assert len(E) == 26 and all(m.startswith('paraphrase') for m in miss)
bad = 0; NE = {}
for (c, s) in E:
    n = 'libero_goal_%s_s%d' % (c, s); x, y = a.read(EM/n/'evaluation_settings.json'), a.read(NO/n/'evaluation_settings.json'); assert x['policy_sha256'] == y['policy_sha256'] and not y['smoke'] and x['run_info']['name'] == n, n
    T = [a.read(NO/n/('task_%d.json' % t)) for t in range(10)]; TE = [a.read(EM/n/('task_%d.json' % t)) for t in range(10)]; NE[c, s] = [e for q in T for e in q['episodes']]; assert len(NE[c, s]) == 200
    bad += sum(q.get('goal_check_mismatches', 0) for q in T+TE)
    for q in TE: assert sorted(e['init_state'] for e in q['episodes']) == list(range(50)), n
out['models'] = 26; out['goal check mismatches'] = bad; print('26 models complete, same policy files in both evaluations, goal check mismatches', bad)
res = a.analyse(E, {}, None)['empty']; out['empty'] = res; name = lambda t: '-' if t is None else a.TASK[t]
for k, v in res.items(): print('%-19s default %-6s halves %-6s %-6s completed %3d %s still 5/10/20cm %s path %.2f' % (k, name(v['default']), name(v['default_half1']), name(v['default_half2']), v['completed'], v['counts'], [round(100*q, 1) for q in v['still'].values()], v['median_path']))
for c in ('none', 'paraphrase'):
    d = {s: res['%s_s%d' % (c, s)]['default'] for s in a.SEEDS}; use = {s: x for s, x in d.items() if x is not None}; print(c, 'seeds with a default', len(use), 'distinct', len(set(use.values())), 'completed share %.1f%%' % (sum(res['%s_s%d' % (c, s)]['completed'] for s in a.SEEDS)/50))
# teacher's rule
def rank(d, dims):
    Z = [np.load(d/('chunks_%d.npz' % t))['chunks'] for t in range(10)]; X = np.stack(Z)[..., :dims]; assert X.shape[:3] == (10, 25, 61); X = X/X[:, :, 1:11].reshape(-1, dims).std(0)
    return np.sqrt(((X[:, :, 1:11]-X[:, :, :1])**2).mean((-1, -2))).mean((0, 1))
out['rule'] = {}
for c in ('none', 'paraphrase'):
    for dims in (6, 7):
        rows = {}
        for s in a.SEEDS:
            q = rank(EM/('libero_goal_%s_s%d' % (c, s)), dims); o = np.argsort(q); d = res['%s_s%d' % (c, s)]['default']; rows[s] = dict(predicted=int(o[0]), order=o.tolist(), default=d, rank=None if d is None else int(np.where(o == d)[0][0])+1)
        u = [r for r in rows.values() if r['default'] is not None]; hit = sum(r['rank'] == 1 for r in u); top = collections.Counter(r['default'] for r in u).most_common(1)[0][1]
        out['rule']['%s_%d' % (c, dims)] = dict(rows=rows, n=len(u), hit=hit, top2=sum(r['rank'] <= 2 for r in u), mean_rank=float(np.mean([r['rank'] for r in u])), common_guess=top, p=float(binomtest(hit, len(u), .1, alternative='greater').pvalue))
        w = out['rule']['%s_%d' % (c, dims)]; print('rule', c, dims, 'dims:', {k: v for k, v in w.items() if k != 'rows'}, 'predicted', {s: name(r['predicted']) for s, r in rows.items()}, 'ranks', {s: r['rank'] for s, r in rows.items()})
# three non-instructions
out['non-instructions'] = {}; tot = collections.defaultdict(list); pairs = []; combined = {}
for (c, s), eps in E.items():
    r = {}; first = lambda L: np.bincount([g for e in L if (g := a.earliest(e['first_tick'])) >= 0], minlength=10)
    cnt = {'empty': first(eps), **{k: first([e for e in NE[c, s] if e['kind'] == k]) for k in ('do something', 'xxx')}}
    for k, v in cnt.items(): tot[c, k].append(v.sum()/(500 if k == 'empty' else 100))
    top = {k: (int(v.argmax()) if v.sum() >= 5 and (v == v.max()).sum() == 1 else None) for k, v in cnt.items()}
    for x, y in (('empty', 'do something'), ('empty', 'xxx'), ('do something', 'xxx')):
        if top[x] is not None and top[y] is not None: pairs.append((c, s, x, y, top[x] == top[y]))
    al = eps+NE[c, s]; combined[c, s] = a.default_of([(a.earliest(e['first_tick']), {int(k) for k, v in e['first_tick'].items() if v > 0}) for e in al]); out['non-instructions']['%s_s%d' % (c, s)] = dict(counts={k: v.tolist() for k, v in cnt.items()}, top=top, combined_default=combined[c, s][0])
for k, v in tot.items(): print('completed', k, 'mean %.1f%%' % (100*np.mean(v)))
for x, y in (('empty', 'do something'), ('empty', 'xxx'), ('do something', 'xxx')):
    q = [p for p in pairs if p[2:4] == (x, y)]; print('same top task', x, '/', y, sum(p[4] for p in q), 'of', len(q), '| differ:', [p[:2] for p in q if not p[4]])
print('combined default', {('%s_s%d' % k): name(v[0]) for k, v in combined.items()}); out['pairs'] = pairs
# adapter gap
P = a.read(R/'deployment/libero_nonsense_default_v1/para_ids.json')['paraphrases']; norm = lambda t: re.sub(r'[^a-z0-9 ]', '', t.lower()).strip(); B = a.read(R/'reports/libero_paraphrase_bank_20261112/libero_paraphrase_bank_v1.json')['tasks']
train = {norm(q) for t in B if t['suite'] == 'libero_goal' for q in t['train_paraphrases']}; drop = {i for i, p in enumerate(P) if norm(p['text']) in train}; print('LIBERO-Para sentences equal to a training paraphrase', len(drop), 'of', len(train))
def gap(d):
    g = []
    for t in range(10):
        z = np.load(d/('outputs_%d.npz' % t)); assert z['states'][:5].tolist() == list(range(5)); keep = np.array([i not in drop for i in z['para_index']]); v = []
        for j in range(5):
            D, K, n2 = z['dots'][keep, j, 3:], z['gram'][j][3:13, 3:13], z['norm2'][keep, j]; num = D-D.mean(1, keepdims=True)-K.mean(0)+K.mean(); S = num/np.sqrt(n2-2*D.mean(1)+K.mean())[:, None]/np.sqrt(np.diag(K)-2*K.mean(0)+K.mean())
            o = np.delete(S, t, 1).max(1); v.append((S[:, t]-o))
        g.append((np.mean(v), np.mean(np.array(v) < 0)))
    return np.array(g).mean(0)
G = {c: np.array([gap(NO/('libero_goal_%s_s%d' % (c, s))) for s in a.SEEDS]) for c in ('none', 'paraphrase')}; df = G['paraphrase'][:, 0]-G['none'][:, 0]
out['adapter gap'] = dict(none=G['none'].tolist(), paraphrase=G['paraphrase'].tolist(), larger=int((df > 0).sum()), p=float(wilcoxon(df).pvalue), dropped=len(drop))
print('adapter gap none', G['none'][:, 0].round(3), 'mean %.3f' % G['none'][:, 0].mean(), '| paraphrase', G['paraphrase'][:, 0].round(3), 'mean %.3f' % G['paraphrase'][:, 0].mean(), '| larger in', out['adapter gap']['larger'], 'of 10, p', out['adapter gap']['p'], '| nearer to another task', G['none'][:, 1].mean().round(3), G['paraphrase'][:, 1].mean().round(3))
(a.O/'empty_part.json').write_text(json.dumps(out, indent=1, ensure_ascii=False, default=lambda x: x.item()), encoding='utf-8')

"""Prediction test, version 2 plus addendum (sent 2026-12-22). Implementation choices: reports/para_prediction_20261222/IMPLEMENTATION_CHOICES.md
--fake retrieval|late|none : synthetic outcomes, to test the program. Without it: the formal run -> results.json"""
import argparse, collections, json, sys
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from pathlib import Path
import numpy as np
R = Path(__file__).resolve().parents[1]; A = R/'deployment/vla_adapter_para_v1'; F = R/'reports/formal_vla_para_20261220'; O = R/'reports/para_prediction_20261222'
sys.path[:0] = [str(A), str(R/'tools')]; import evaluate_para as ev, para_stats_20261222 as st
Z = np.load(O/'sims.npz') if (O/'sims.npz').exists() else None
MOVE = ['akita_black_bowl_1', 'cream_cheese_1', 'wine_bottle_1', 'plate_1']; PARTS = MOVE+['top drawer', 'middle drawer', 'bottom drawer', 'stove knob']
TARGET = {0: [5], 1: [4, 0], 2: [3], 3: [0], 4: [0], 5: [0], 6: [1], 7: [2], 8: [2], 9: [7]}; CATS = ['correct object', 'wrong object', 'nothing']

POOL = None
def margins(S, task):                                    # S [n, 10]
    n = np.arange(len(S)); own = S[n, task]; o = S.copy(); o[n, task] = -np.inf; return own-o.max(1), o.argmax(1), own
def table():
    items = ev.plan('full'); D = ev.read(A/'para_texts.json')['paraphrases']; pid = {p['id']: p for p in D}
    human = {(r['task_id'], r['text']): r for r in ev.read(A/'ambiguity_sample/human/main_ambiguous_list.json')}
    llm = {(r['task_id'], r['text']): len(r['tasks']) != 1 for r in ev.read(A/'ambiguous_llm.json')['labels']}
    keep = [i for i, x in enumerate(items) if not x[2][0].startswith('original')]; k = [(items[i][0], ' '.join(items[i][1].lower().split())) for i in keep]
    M = {'key': np.array([items[i][2][0] for i in keep]), 'task': np.array([items[i][0] for i in keep]), 'text': np.array([items[i][1] for i in keep]), 'rep': np.array([len(items[i][2]) for i in keep]),
         'pride': np.array([1-(pid[items[i][2][0]]['S_K']+pid[items[i][2][0]]['S_T'])/2 for i in keep]), 'rules': np.array([x in human for x in k]), 'storage': np.array([human.get(x, {}).get('storage_unit', False) for x in k]), 'qwen': np.array([llm[x] for x in k])}
    assert len(keep) == 3888 and M['rules'].sum() == 271 and M['storage'].sum() == 74; return M, keep
def places(keep, layer=-1):
    T = Z['A'][keep]; P = {'A': T[:, 0]+1e-6*T[:, 2], 'A oov': T[:, 1]+1e-6*T[:, 2], 'A trigram': T[:, 2], 'B': Z['B'][keep][:, layer]}
    for q in ('C', 'D', 'Dmean'): P[q] = Z[q][keep][:, :, layer].mean(1)
    P['E'] = Z['E'][keep].mean(1); return P
def outcome(eps, task, need):
    """eps: five rows of one sentence -> number failed, failure with another task, performed task, category, tasks completed"""
    bad = [r for r in eps if not r['success']]; c, first, cat = collections.Counter(), {}, collections.Counter(); hit = 0
    for r in bad:
        g = {int(a): v for a, v in r['goal_first_tick'].items() if v > 0 and int(a) != task}; hit += bool(g)
        for a, v in g.items(): c[a] += 1; first[a] = min(v, first.get(a, 999))
        m = [r['moved_m'][o] > .03 for o in MOVE]+[abs(x) > .02 for x in r['fixture_moved']['wooden_cabinet_1']]+[abs(r['fixture_moved']['flat_stove_1'][0]) > .1]
        cat[0 if any(m[i] for i in TARGET[task]) else 1 if any(m) else 2] += 1
    fail = len(bad) >= need; other = fail and hit >= len(bad)/2 and hit > 0
    return len(bad), fail, other, min(c, key=lambda a: (-c[a], first[a], a)) if other else -1, min(cat, key=lambda a: (-cat[a], a)) if fail and not other else -1, hit
def fake(kind, P, M, rng):
    base = {'retrieval': 'B', 'late': 'D', 'none': None}[kind]; rows = {}
    if base: m, near, _ = margins(P[base], M['task']); z = (m-m.mean())/m.std()
    else: z = rng.normal(size=len(M['task'])); near = rng.integers(0, 10, len(z)); near = np.where(near == M['task'], (near+1) % 10, near)
    for i, k in enumerate(M['key']):
        p = 1/(1+np.exp(3*z[i])); dest = near[i] if rng.random() < .8 else (M['task'][i]+1+rng.integers(0, 9)) % 10
        rows[k] = [dict(success=bool(rng.random() > p), goal_first_tick={}, moved_m=dict.fromkeys(MOVE, 0.), fixture_moved={'wooden_cabinet_1': [0, 0, 0], 'flat_stove_1': [0]}) for _ in range(5)]
        for r in rows[k]:
            if r['success']: r['goal_first_tick'] = {str(M['task'][i]): 90}
            elif rng.random() < .7 and dest != M['task'][i]: r['goal_first_tick'] = {str(dest): 90}; r['moved_m'][MOVE[0]] = .2
    return rows
def load():
    rows = collections.defaultdict(list)
    for f in sorted(F.glob('state*_task*.jsonl')):
        for l in f.read_text(encoding='utf-8').splitlines(): r = json.loads(l); rows[r['key'].rsplit(':', 1)[0]].append(r)
    assert all(len(v) == 5 for v in rows.values()); return rows

def main_test(M, P, Y, sel, full=False):
    """The rule on one selection of sentences. Y: failed count, fail, other, performed"""
    task, other, fail, perf = M['task'], Y['other'], Y['fail'], Y['perf']; use_s = sel & (other | ~fail); r = {'eligible': [], 'counts': {}}
    for t in range(10):
        a, b = int((sel & other & (task == t)).sum()), int((sel & ~fail & (task == t)).sum()); r['counts'][t] = [a, b]
        if a >= 10 and b >= 10: r['eligible'].append(t)
    U = r['eligible']
    if not U: return r
    k = use_s & np.isin(task, U); T, y = task[k], other[k]; f = k & other; mar = {q: margins(P[q], task) for q in P}; S = {q: -mar[q][0] for q in P}; S['PRIDE'] = M['pride']
    for q in ('A', 'B', 'C', 'D', 'E'): S['own '+q] = -mar[q][2]
    af = sel & np.isin(task, U); r['auc'] = {}
    for q, s in S.items():
        v = [st.auc(s[k & (task == t)], other[k & (task == t)]) for t in U]; d = {'auc': float(np.mean(v)), 'by_task': dict(zip(U, v)), 'ci_tasks': st.boot(v), 'all_failures_within': st.within(s[af], fail[af], task[af], U), 'all_failures_pooled': st.auc(s[af], fail[af]), 'other_pooled': st.auc(s[k], y)}
        if full or q in 'ABCDE': d['p'] = POOL.submit(st.perm_auc, s[k], y, T, U).result()[1]
        r['auc'][q] = d
    pairs = [('D', 'B'), ('D', 'E')]+([('C', 'B'), ('D', 'C'), ('B', 'A'), ('D', 'PRIDE'), ('B', 'PRIDE'), ('E', 'PRIDE'), ('D', 'A')] if full else []); r['diff'] = {}
    jobs = [POOL.submit(st.perm_diff, S[a][k], S[b][k], y, T, U) for a, b in pairs]        # 10,000 permutations each, in parallel processes
    for (a, b), j in zip(pairs, jobs):
        o, p = j.result(); v = [r['auc'][a]['by_task'][t]-r['auc'][b]['by_task'][t] for t in U]; r['diff'][a+'-'+b] = {'diff': o, 'p': p, 'ci_tasks': st.boot(v)}
    r['sign'] = {}
    for q in 'ABCDE':
        neg = [int((mar[q][0][f & (task == t)] < 0).sum()) for t in U]; n = [int((f & (task == t)).sum()) for t in U]
        g = [int((mar[q][0][k & ~other & (task == t)] < 0).sum()) for t in U]; gn = [int((k & ~other & (task == t)).sum()) for t in U]
        r['sign'][q] = {'negative_among_other_failures': sum(neg)/sum(n), 'by_task': dict(zip(U, [a/b for a, b in zip(neg, n)])), 'mean_over_tasks': float(np.mean([a/b for a, b in zip(neg, n)])), 'ci_tasks': st.boot_pool(neg, n), 'negative_among_successes': sum(g)/sum(gn)}
    r['positive_B_negative_C'] = float(((mar['B'][0] > 0) & (mar['C'][0] < 0))[f].mean()); r['positive_B_negative_D'] = float(((mar['B'][0] > 0) & (mar['D'][0] < 0))[f].mean())
    ok = {q: mar[q][1][f] == perf[f] for q in P}; freq = {}
    for t in range(10):
        c = collections.Counter(perf[sel & other & (task != t)].tolist()); c.pop(t, None); freq[t] = c.most_common(1)[0][0] if c else -1
    ok['most frequent wrong task'] = np.array([freq[t] for t in task[f]]) == perf[f]; r['top1'] = {'n': int(f.sum()), 'chance': 1/9}
    for q, v in ok.items(): r['top1'][q] = {'accuracy': float(v.mean()), 'mean_over_tasks': float(np.mean([v[task[f] == t].mean() for t in U])), 'ci_tasks': st.boot_pool([v[task[f] == t].sum() for t in U], [(task[f] == t).sum() for t in U])}
    r['mcnemar'] = {a+' vs '+b: st.mcnemar(ok[a], ok[b]) for a, b in [('B', 'A'), ('D', 'E'), ('D', 'B'), ('D', 'A'), ('E', 'A'), ('C', 'B')]}
    a, sg, tp = r['auc'], r['sign'], r['top1']
    r['rule'] = {'applies (>=5 tasks)': len(U) >= 5, 'retrieval': {'AUC B >= 0.70': a['B']['auc'] >= .7, 'AUC B above 0.5, p<0.05': a['B']['auc'] > .5 and a['B']['p'] < .05, 'B negative in >= half': sg['B']['negative_among_other_failures'] >= .5, 'B names task better than TF-IDF': tp['B']['accuracy'] > tp['A']['accuracy']},
                 'late': {'B positive in >= 90%': 1-sg['B']['negative_among_other_failures'] >= .9, 'D-B >= 0.10': r['diff']['D-B']['diff'] >= .1, 'D-B above 0, p<0.05': r['diff']['D-B']['diff'] > 0 and r['diff']['D-B']['p'] < .05},
                 'D better than E': {'failure': r['diff']['D-E']['diff'] >= .05 and r['diff']['D-E']['p'] < .05, 'task': tp['D']['accuracy']-tp['E']['accuracy'] >= .05 and r['mcnemar']['D vs E'][2] < .05}}
    if full:
        r['logistic'] = {}
        for name, cols in [('PRIDE', ['PRIDE'])]+[('PRIDE + '+q, ['PRIDE', q]) for q in ('A', 'B', 'C', 'D', 'E')]+[('PRIDE + B + D', ['PRIDE', 'B', 'D']), ('PRIDE + D + E', ['PRIDE', 'D', 'E'])]:
            u, l = st.lofo(np.stack([S[c][k] for c in cols], 1), y, T, U); r['logistic'][name] = {'auc': float(np.mean(u)), 'log_loss': float(np.mean(l)), 'by_task': dict(zip(U, u))}
    return r

if __name__ == '__main__':
    import time; t0 = time.time(); ap = argparse.ArgumentParser(); ap.add_argument('--fake'); a = ap.parse_args(); M, keep = table(); P = places(keep); n = len(keep)
    E = fake(a.fake, P, M, np.random.default_rng(0)) if a.fake else load(); names = [r['text'] for r in ev.read(A/'para_texts.json')['originals']]
    POOL = ProcessPoolExecutor(12)
    def Y(need):
        q = [outcome(E[k], t, need) for k, t in zip(M['key'], M['task'])]; return {c: np.array([x[i] for x in q]) for i, c in enumerate(('n', 'fail', 'other', 'perf', 'cat', 'hit'))}
    Y3 = Y(3); al = np.ones(n, bool); out = {'fake': a.fake, 'instructions': n}
    nf, rep = Y3['n'], M['rep']; out['success'] = {'distinct': float(1-nf.mean()/5), 'weighted_all_4092': float((((5-nf)*rep).sum()+(0 if a.fake else sum(r['success'] for r in E['original_eval5'])))/5/(rep.sum()+1)), 'by_task': {t: float(1-nf[M['task'] == t].mean()/5) for t in range(10)}, 'failed_paraphrases': int(Y3['fail'].sum()), 'with_another_task': int(Y3['other'].sum()), 'failed_count_histogram': np.bincount(nf, minlength=6).tolist()}
    if not a.fake: out['success']['originals'] = {t: sum(r['success'] for r in E['original_eval%d' % t]) for t in range(10)}; out['success']['by_state'] = [float(np.mean([r['success'] for k in M['key'] for r in E[k] if r['state'] == s])) for s in range(5)]
    out['confusion'] = np.array([[int(((M['task'] == t) & (Y3['perf'] == g)).sum()) for g in range(10)] for t in range(10)]).tolist(); out['categories'] = {t: {CATS[c]: int(((M['task'] == t) & (Y3['cat'] == c)).sum()) for c in range(3)} for t in range(10)}
    wine = np.isin(M['task'], [7, 8]); Y1, Y5 = Y(1), Y(5)
    sels = {'main': (Y3, al), 'without wine bottle tasks': (Y3, ~wine), 'without rules list (main exclusion)': (Y3, ~M['rules']), 'without Qwen list': (Y3, ~M['qwen']), 'without either list': (Y3, ~(M['rules'] | M['qwen'])),
            'without storage unit': (Y3, ~M['storage']), 'failure = at least 1 of 5': (Y1, al), 'failure = at least 5 of 5': (Y5, al)}
    with ThreadPoolExecutor(8) as e: res = dict(zip(sels, e.map(lambda q: main_test(M, P, q[1][0], q[1][1], q[0] == 'main'), sels.items())))
    out['main'] = res.pop('main'); out['variants'] = res
    U = out['main']['eligible']; k = (Y3['other'] | ~Y3['fail']) & np.isin(M['task'], U); y, T = Y3['other'][k], M['task'][k]; f = Y3['other'] & k; out['layers'] = {q: [] for q in ('B', 'C', 'D', 'Dmean')}
    for l in range(25):
        Pl = places(keep, l)
        for q in out['layers']: m, near, _ = margins(Pl[q], M['task']); out['layers'][q].append({'auc': st.within(-m[k], y, T, U), 'negative': float((m[f] < 0).mean()), 'top1': float((near[f] == Y3['perf'][f]).mean())})
    out['margin_averaged_after'] = {q: st.within(-np.mean([margins(Z[q][keep][(slice(None), s)+((-1,) if q != 'E' else ())], M['task'])[0] for s in range(5)], 0)[k], y, T, U) for q in ('C', 'D', 'Dmean', 'E')}
    conv = lambda o: o.item() if hasattr(o, 'item') else str(o); fn = O/('results%s.json' % ('_fake_'+a.fake if a.fake else '')); fn.write_text(json.dumps(out, indent=1, default=conv), encoding='utf-8')
    if not a.fake: np.savez(O/'per_sentence.npz', key=M['key'], task=M['task'], text=M['text'], **{'Y_'+c: v for c, v in Y3.items()}, **{'margin_'+q: margins(P[q], M['task'])[0] for q in P}, **{'near_'+q: margins(P[q], M['task'])[1] for q in P})
    m = out['main']; print(fn.name, '| eligible', U, '| failed', out['success']['failed_paraphrases'], 'other', out['success']['with_another_task']); print({q: round(v['auc'], 3) for q, v in m['auc'].items()}); print('neg', {q: round(v['negative_among_other_failures'], 3) for q, v in m['sign'].items()}); print('top1', {q: round(v['accuracy'], 3) for q, v in m['top1'].items() if isinstance(v, dict)}); print(json.dumps(m['rule'], default=conv)); print('%.0f s' % (time.time()-t0))

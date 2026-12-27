"""Do failed paraphrases of each training seed go to that seed's own default task? Rules: docs/DEFAULT_EXPLANATION_PREDICTIONS_20261223_zh.md sections 5-6;
details: reports/ten_seed_default_20261223/IMPLEMENTATION_CHOICES.md
  --fake own|shared|noise|few|null100 : synthetic episodes, to test the program
  --empty DIR --para DIR              : downloaded runs/libero-empty-default-v1 and runs/libero-ten-seeds-eval-v1 -> results.json"""
import argparse, collections, json
from pathlib import Path
import numpy as np
from scipy.stats import rankdata
R = Path(__file__).resolve().parents[1]; O = R/'reports/ten_seed_default_20261223'; SEEDS = list(range(42, 52)); N = 10000
TASK = ['中间抽屉', '上层抽屉放碗', '推盘子', '碗放盘子', '碗放炉子', '碗放柜顶', '奶酪放碗', '酒瓶放架', '酒瓶放柜顶', '开炉子']

def earliest(first, skip=None): return min(((v, int(k)) for k, v in first.items() if v > 0 and int(k) != skip), default=(0, -1))[1]
def default_of(eps):
    """eps: list of (earliest task or -1, set of all completed tasks) -> default task or None, counts"""
    a = np.bincount([e for e, _ in eps if e >= 0], minlength=10); b = np.bincount([g for _, s in eps for g in s], minlength=10)
    top = [t for t in range(10) if a[t] == a.max()]; top = [t for t in top if b[t] == max(b[u] for u in top)]
    return (top[0] if a.max() >= 10 and len(top) == 1 else None), a
def table(para):
    """para: {seed: [(task, destination)]} -> counts [seed, task, destination]"""
    c = np.zeros((len(para), 10, 10))
    for i, s in enumerate(sorted(para)):
        for t, g in para[s]: c[i, t, g] += 1
    return c
def shares(c):
    """share[i, d]: among the episodes of seed i whose own task is not d, how many went to d"""
    tot = c.sum((1, 2))[:, None]-c.sum(2); return np.divide(c.sum(1), tot, out=np.zeros_like(tot), where=tot > 0)
def difference(c, d, equal=False):
    """d [..., seeds]: default of each seed; returns the statistic for each row of d"""
    sh = shares(c); d = np.atleast_2d(d); n = c.sum((1, 2)); w = (n >= 5).astype(float) if equal else n; m = len(n); i = np.arange(m)
    own = sh[i, d]; others = np.stack([sh[k][d] for k in range(m)], 1)          # others[p, k, j] = share of seed k going to the default of seed j
    return ((own-(others.sum(2)-own)/(m-1))*w).sum(1)/max(w.sum(), 1)
def test(para, dfl, n=N, seed=0):
    use = [s for s in sorted(para) if dfl.get(s) is not None]; out = {'seeds': use, 'defaults': {s: dfl[s] for s in use}, 'distinct defaults': len({dfl[s] for s in use})}
    c = table({s: para[s] for s in use}) if use else np.zeros((0, 10, 10)); out['episodes'] = int(c.sum())
    if len(use) < 3 or not c.sum(): return dict(out, verdict='undecided')
    d = np.array([dfl[s] for s in use]); rng = np.random.default_rng(seed); P = np.stack([rng.permutation(d) for _ in range(n)]); sh = shares(c); wt = c.sum((1, 2))
    for name, eq in (('main', False), ('equal weight per seed', True)):
        o = float(difference(c, d, eq)[0]); q = difference(c, P, eq); out[name] = {'difference': o, 'p': float((1+(np.abs(q) >= abs(o)-1e-12).sum())/(1+n))}
    own = sh[np.arange(len(use)), d]; oth = np.array([np.mean([sh[i, d[j]] for j in range(len(use)) if j != i]) for i in range(len(use))])
    out['to own default'] = float((own*wt).sum()/wt.sum()); out['to defaults of other seeds'] = float((oth*wt).sum()/wt.sum()); out['by seed'] = {s: dict(episodes=int(wt[i]), own=float(own[i]), others=float(oth[i])) for i, s in enumerate(use)}
    ok = out['distinct defaults'] >= 3 and out['episodes'] >= 50; out['verdict'] = 'undecided' if not ok else 'supported' if out['main']['difference'] > 0 and out['main']['p'] < .05 else 'not supported'
    return out
def naming(rows, dfl, seed=0):
    """rows: (seed, own task, destination, nearest at B, nearest at E); accuracy of three guesses, bootstrap over seeds"""
    rows = [r for r in rows if dfl.get(r[0]) is not None]
    if not rows: return {}
    a = np.array(rows); d = np.array([dfl[s] for s in a[:, 0]]); common = np.bincount(a[:, 2], minlength=10).argmax()
    H = {'own default': d == a[:, 2], 'nearest at B (same for all seeds)': a[:, 3] == a[:, 2], 'nearest at E (own seed)': a[:, 4] == a[:, 2], 'most frequent destination of all seeds': a[:, 2] == common}
    S = np.unique(a[:, 0]); num = {k: np.array([v[a[:, 0] == s].sum() for s in S], float) for k, v in H.items()}; den = np.array([(a[:, 0] == s).sum() for s in S], float); i = np.random.default_rng(seed).integers(0, len(S), (N, len(S))); D = den[i].sum(1)
    ci = lambda x: np.percentile(x, [2.5, 97.5]).tolist(); out = {k: {'accuracy': float(v.mean()), 'ci_seeds': ci(num[k][i].sum(1)/D)} for k, v in H.items()}; out['episodes'] = len(rows); out['common destination'] = int(common)
    for k in list(H)[1:]: out['own default minus '+k] = ci((num['own default']-num[k])[i].sum(1)/D)
    return out
def auc(x, y): r = rankdata(x); n = y.sum(); m = (~y).sum(); return float((r[y].sum()-n*(n+1)/2)/(n*m)) if n and m else None

def nearest_B():
    """last CLIP layer, mean over the words of the instruction, centred on the ten originals; frozen, so the same for all seeds -> [10 tasks, 5 wordings]"""
    f = O/'nearest_B.npz'
    if f.exists(): return np.load(f)['near']
    import os, sys; os.environ.update(CUDA_VISIBLE_DEVICES='', HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1'); P = R/'deployment/libero_empty_default_v1'; sys.path[:0] = [str(P), str(P/'code')]; sys.dont_write_bytecode = True
    import torch; from transformers import CLIPTextConfig, CLIPTextModel; from frozen_encoders import restore_text, text_weights
    rd = lambda q: json.loads((P/q).read_text(encoding='utf-8')); T = rd('eval_texts.json'); cfg = CLIPTextConfig.from_dict(rd('text_config.json')); cfg._attn_implementation = 'eager'; m = restore_text(CLIPTextModel(cfg), text_weights(Path(rd('protocol.json')['local_clip_assets']))).eval()
    g = {r['task_id']: r['text_rows'] for r in T['tasks'] if r['suite'] == 'libero_goal'}; rows = [q for t in range(10) for q in g[t]]; ids = torch.tensor(T['input_ids'])[rows]; am = torch.tensor(T['attention_mask'])[rows]
    with torch.no_grad(): h = m(input_ids=ids, attention_mask=am).last_hidden_state.float().numpy()
    v = np.stack([h[i, 1:int(am[i].sum())-1].mean(0) for i in range(60)]).reshape(10, 6, -1); mu = v[:, 0].mean(0); v = v-mu; v /= np.linalg.norm(v, axis=-1, keepdims=True); S = np.einsum('tkd,od->tko', v[:, 1:], v[:, 0])
    for t in range(10): S[t, :, t] = -9
    np.savez(f, near=S.argmax(-1), sim=S); return S.argmax(-1)
def chunk_scores(d):
    """first action chunks of one model -> closeness [task, wording, state, 12] (ten originals, their mean, empty) and distance to the own original; gripper left out"""
    Z = [np.load(d/('chunks_%d.npz' % t)) for t in range(10)]; X = np.stack([z['chunks'] for z in Z])[..., :6]; assert all((z['states'] == np.arange(25)).all() for z in Z) and X.shape[:3] == (10, 25, 61), X.shape
    X = X/X[:, :, 1:11].reshape(-1, 6).std(0); dist = lambda a, b: np.sqrt(((a-b)**2).mean((-1, -2))); C = np.zeros((10, 5, 25, 12)); W = np.zeros((10, 5, 25)); raw = np.zeros((10, 5, 25, 10))
    for t in range(10):
        G = np.concatenate([X[t, :, 1:11], X[t, :, 1:11].mean(1, keepdims=True), X[t, :, :1]], 1); own = G[:, t]; base = dist(own[:, None], G); base[:, t] = np.nan
        for k in range(5): p = X[t, :, 11+5*t+k]; e = dist(p[:, None], G); C[t, k] = 1-e/base; W[t, k] = e[:, t]; raw[t, k] = e[:, :10]
    return C, W, raw
def read(p): return json.loads(p.read_text(encoding='utf-8'))
def load(empty, para):
    E, PA, miss = {}, {}, []
    for cond in ('none', 'paraphrase', 'counterfactual', 'combined'):
        for s in SEEDS if cond in ('none', 'paraphrase') else SEEDS[:3]:
            n = 'libero_goal_%s_s%d' % (cond, s); d = empty/n
            if all((d/('task_%d.json' % t)).exists() for t in range(10)):
                E[cond, s] = [dict(e, scene=t) for t in range(10) for e in read(d/('task_%d.json' % t))['episodes']]; assert len(E[cond, s]) == 500 and not read(d/'evaluation_settings.json')['smoke'], n
            else: miss.append('empty '+n)
            if cond in ('none', 'paraphrase'):
                d = para/n
                if all((d/('task_%d.json' % t)).exists() for t in range(10)):
                    PA[cond, s] = [dict(e, task=t) for t in range(10) for e in read(d/('task_%d.json' % t))['episodes'] if e['kind'] == 'paraphrase']; assert len(PA[cond, s]) == 1250 and not read(d/'evaluation_settings.json')['smoke'], n
                else: miss.append('paraphrase '+n)
    return E, PA, miss
def analyse(E, PA, near_b, chunks=None):
    res = {}; pick = lambda eps, ok: [(earliest(e['first_tick']), {int(k) for k, v in e['first_tick'].items() if v > 0}) for e in eps if ok(e['init_state'])]; every = lambda s: True
    res['empty'] = {}
    for (c, s), eps in E.items():
        d, a = default_of(pick(eps, every)); h1, h2 = default_of(pick(eps, lambda i: i < 25)), default_of(pick(eps, lambda i: i >= 25)); mv = collections.Counter(min(((v, k) for k, v in e['first_moved_tick'].items()), default=(0, 'nothing'))[1] for e in eps)
        res['empty']['%s_s%d' % (c, s)] = dict(default=d, completed=int(a.sum()), counts=a.tolist(), default_half1=h1[0], default_half2=h2[0], counts_half1=h1[1].tolist(), counts_half2=h2[1].tolist(), first_moved=dict(mv.most_common()), still={'%d cm' % x: float(np.mean([e['eef_path'] < x/100 for e in eps])) for x in (5, 10, 20)}, median_path=float(np.median([e['eef_path'] for e in eps])))
    for c in ('none', 'paraphrase'):
        S = [s for s in SEEDS if (c, s) in E and (c, s) in PA]; dest, rows, ch = {}, [], {}
        for s in S:
            bad = [(e, earliest(e['first_tick'], e['task'])) for e in PA[c, s] if not e['success']]; dest[s] = [(e['task'], g) for e, g in bad if g >= 0]
            if chunks and (c, s) in chunks:
                C, W, raw = chunks[c, s]; f = np.zeros((10, 5, 25), bool)
                for e in PA[c, s]: f[e['task'], e['text']-1, e['init_state']] = not e['success']
                oth = np.nanmax(C[..., :10], -1); v = {'empty': C[..., 11], 'mean of ten': C[..., 10], 'nearest other': oth, 'own distance': W}
                ch[s] = {'closeness failed / succeeded': {k: [float(x[f].mean()), float(x[~f].mean()) if (~f).any() else None] for k, x in v.items()}, 'auc failure within task': {k: float(np.nanmean([np.nan if (q := auc(x[t].ravel(), f[t].ravel())) is None else q for t in range(10)])) for k, x in v.items()}}
                r2 = raw.copy()
                for t in range(10): r2[t, ..., t] = np.inf
                ne = r2.argmin(-1)
            else: ne = None
            rows += [(s, e['task'], g, int(near_b[e['task'], e['text']-1]), int(ne[e['task'], e['text']-1, e['init_state']]) if ne is not None else -1) for e, g in bad if g >= 0]
        D = lambda k: {s: res['empty']['%s_s%d' % (c, s)][k] for s in S}
        res[c] = dict(seeds=S, provisional=len(S) < 10, failed={s: int(sum(not e['success'] for e in PA[c, s])) for s in S}, destinations={s: np.bincount([g for _, g in dest[s]], minlength=10).tolist() for s in S}, test=test(dest, D('default')), test_default_from_states_25_49=test(dest, D('default_half2')), naming=naming(rows, D('default')), chunks=ch)
    return res
def fake(kind, rng, n_fail=.6, rate=.25):
    """ten seeds with chosen defaults; destinations of failed paraphrases: own default / same nearest task for all seeds / random"""
    near = np.array([[(t+1+k) % 10 for k in range(5)] for t in range(10)]); E, PA = {}, {}; d0 = rng.choice([3, 5, 7, 9] if kind != 'few' else [5], 10)
    for c in ('none', 'paraphrase'):
        for i, s in enumerate(SEEDS):
            em = []
            for t in range(10):
                for k in range(50):
                    g = {} if rng.random() > .1 else {str(d0[i] if rng.random() < .7 else rng.integers(10)): 120}; em.append(dict(first_tick=g, first_moved_tick={}, init_state=k, eef_path=1., scene=t))
            pa = []
            for t in range(10):
                for w in range(5):
                    for k in range(25):
                        ok = rng.random() > n_fail; g = {str(t): 90} if ok else {}
                        if not ok and rng.random() < rate:
                            q = {'own': d0[i], 'few': d0[i], 'shared': near[t, w]}.get(kind, rng.integers(10)) if rng.random() < .7 else rng.integers(10)
                            if q != t: g = {str(q): 100}
                        pa.append(dict(task=t, text=w+1, init_state=k, success=bool(ok), first_tick=g))
            E[c, s], PA[c, s] = em, pa
    return E, PA, near

if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('--fake'); ap.add_argument('--empty', type=Path); ap.add_argument('--para', type=Path); a = ap.parse_args(); show = lambda q: {k: q.get(k) for k in ('verdict', 'distinct defaults', 'episodes', 'to own default', 'to defaults of other seeds', 'main', 'equal weight per seed')}
    if a.fake == 'null100':       # false positive rate when destinations have nothing to do with the seed's default but follow a shared task
        hit = und = 0
        for r in range(200):
            rng = np.random.default_rng(r); d = dict(zip(SEEDS, rng.choice([3, 5, 7, 9], 10).tolist())); pa = {s: [(int(t), int(g)) for t, g in zip(rng.integers(0, 10, rng.integers(5, 60)), rng.choice(10, 60, p=[.04]*5+[.6]+[.05]*4)) if t != g] for s in SEEDS}; q = test(pa, d, n=1000, seed=r); hit += q['verdict'] == 'supported'; und += q['verdict'] == 'undecided'
        print('null: supported in %d of 200 (at most about 5 expected, one side of 0.05), undecided %d' % (hit, und))
    elif a.fake:
        E, PA, near = fake(a.fake, np.random.default_rng(1)); r = analyse(E, PA, near); print(a.fake, json.dumps(show(r['none']['test']))); print('   states 25-49:', r['none']['test_default_from_states_25_49']['verdict'], '| naming', {k: round(v['accuracy'], 2) for k, v in r['none']['naming'].items() if isinstance(v, dict)})
    else:
        E, PA, miss = load(a.empty, a.para); print('missing:', miss or 'nothing'); ch = {k: chunk_scores(a.empty/('libero_goal_%s_s%d' % k)) for k in E if k in PA}; r = analyse(E, PA, nearest_B(), ch); r['missing'] = miss
        (O/'results.json').write_text(json.dumps(r, indent=1, ensure_ascii=False, default=lambda x: x.item()), encoding='utf-8')
        for k, v in r['empty'].items(): print('%-20s default %-8s completed %3d %s | still(10cm) %.0f%%' % (k, TASK[v['default']] if v['default'] is not None else '-', v['completed'], v['counts'], 100*v['still']['10 cm']))
        for c in ('none', 'paraphrase'): print(c, json.dumps(show(r[c]['test'])), '\n   naming', json.dumps(r[c]['naming']))

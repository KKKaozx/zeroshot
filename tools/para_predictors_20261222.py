"""Similarity of every LIBERO-Para sentence to each of the ten original instructions, at places A-E. Reads no outcome.
python tools/para_predictors_20261222.py state <0-4>   (one process per initial state)
python tools/para_predictors_20261222.py merge"""
import collections, json, math, re, sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np
R = Path(__file__).resolve().parents[1]; A = R/'deployment/vla_adapter_para_v1'; F = R/'reports/formal_vla_para_20261220'; O = R/'reports/para_prediction_20261222'
sys.path.insert(0, str(A)); import evaluate_para as ev
items = [(t, x, ids) for t, x, ids in ev.plan('full')]
orig = [r['text'].lower() for r in ev.read(A/'para_texts.json')['originals']]

def cos(x, refs):
    """x [..., d], refs [10, ..., d]; centred on the mean of the ten references -> [..., 10]"""
    m = refs.mean(0); x = x-m; refs = refs-m
    return np.stack([(x*r).sum(-1)/np.maximum(np.linalg.norm(x, axis=-1)*np.linalg.norm(r, axis=-1), 1e-12) for r in refs], -1)
def prep(refs):
    """references [10, L, d] -> their mean, and centred unit vectors [L, d, 10]"""
    m = refs.mean(0); r = refs-m; r /= np.maximum(np.linalg.norm(r, axis=-1, keepdims=True), 1e-12); return m, r.transpose(1, 2, 0).copy()
def fast(x, pre):
    """the same as cos(), with the references prepared once"""
    x = x-pre[0]; return np.matmul(x[:, None], pre[1])[:, 0]/np.maximum(np.linalg.norm(x, axis=-1), 1e-12)[:, None]
def action(x, refs):
    m = refs.mean(0); u = lambda v: v/max(np.linalg.norm(v), 1e-12)
    return np.array([-np.linalg.norm(u(x-m)-u(r-m)) for r in refs])
def words(s): return re.findall(r'\w+', s.lower())
def tfidf(oov):
    df = collections.Counter(w for o in orig for w in set(words(o))); idf = lambda w: math.log(11/(1+df.get(w, 0)))+1
    def vec(s): return {w: c*idf(w) for w, c in collections.Counter(words(s)).items() if oov or w in df}
    return vec
def tri(s):
    return collections.Counter(p[i:i+3] for w in words(s) for p in [' '+w+' '] for i in range(len(p)-2))
def spcos(a, b):
    n = math.sqrt(sum(v*v for v in a.values())*sum(v*v for v in b.values())); return sum(v*b.get(k, 0) for k, v in a.items())/n if n else 0.
def text_sims(s):
    return [[spcos(f(s), f(o)) for o in orig] for f in (tfidf(False), tfidf(True), tri)]

def state(s):
    ref = np.load(O/'reference_frames.npz'); fr = json.loads((O/'frames.json').read_text(encoding='utf-8')); idx = fr['index']
    use = sorted({v for k, v in idx.items() if k.startswith('%d_' % s)}); RC = {i: x for i, x in zip(use, ref['C'][use])}; RE = {i: x for i, x in zip(use, ref['E'][use])}
    RD, RM = {}, {}
    for i, x in zip(use, ref['D'][use]): x = x.astype(np.float32); RD[i] = prep(x.reshape(10, 25, -1)); RM[i] = prep(x.mean(2))
    PC = {i: prep(x) for i, x in RC.items()}
    check = {i[0] for _, _, i in items[::600]}; keepd = {}
    for t, x, ids in items:
        if ids[0] in check: i = idx['%d_%d/%s' % (s, t, ids[0])]; keepd[i] = None
    D0 = ref['D']; keepd = {i: D0[i].astype(np.float32).reshape(10, 25, -1) for i in keepd}; ref_d = keepd.get; del D0
    def one(it):
        t, x, ids = it; i = idx['%d_%d/%s' % (s, t, ids[0])]; z = np.load(F/('repr/state%d_task%d/%s.npz' % (s, t, ids[0])))
        d = z['D'].astype(np.float32); c = z['C'].astype(np.float32).mean(1)
        if ids[0] in check: assert np.abs(fast(d.reshape(25, -1), RD[i])-cos(d.reshape(25, -1), ref_d(i))).max() < 1e-4 and np.abs(fast(c, PC[i])-cos(c, RC[i])).max() < 1e-4
        return fast(c, PC[i]), fast(d.reshape(25, -1), RD[i]), fast(d.mean(1), RM[i]), action(z['E'].reshape(-1).astype(np.float64), RE[i].reshape(10, -1).astype(np.float64))
    with ThreadPoolExecutor(5) as e: r = list(e.map(one, items))
    np.savez(O/('sims_state%d.npz' % s), **{k: np.stack([q[j] for q in r]).astype(np.float32) for j, k in enumerate(('C', 'D', 'Dmean', 'E'))}); print('state', s, len(r), flush=True)

def merge():
    lang = {t: np.load(F/('repr/language/task%d.npz' % t)) for t in range(10)}
    refs = np.stack([lang[t]['original_eval%d' % t].astype(np.float32).mean(1) for t in range(10)])
    B = np.stack([cos(lang[t][ids[0]].astype(np.float32).mean(1), refs) for t, x, ids in items])
    T = np.array([text_sims(x) for _, x, _ in items]); S = [np.load(O/('sims_state%d.npz' % s)) for s in range(5)]
    out = {k: np.stack([z[k] for z in S], 1) for k in ('C', 'D', 'Dmean', 'E')}      # [sentence, state, (layer,) task]
    np.savez(O/'sims.npz', key=np.array([i[2][0] for i in items]), task=np.array([i[0] for i in items]), text=np.array([i[1] for i in items]), A=T, B=B, **out)
    own = [k for k, i in enumerate(items) if i[2][0].startswith('original')]
    for k, v in dict(B=B[own][:, -1], C=out['C'][own][:, :, -1].mean(1), D=out['D'][own][:, :, -1].mean(1), E=out['E'][own].mean(1)).items():
        print(k, 'similarity of each original to itself: min %.4f; nearest is itself: %d/10' % (min(v[j][j] for j in range(10)), sum(int(v[j].argmax()) == j for j in range(10))))
    print('all finite', all(np.isfinite(x).all() for x in (T, B, *out.values())), {k: v.shape for k, v in out.items()}, 'sentences without any known word', int((T[:, 0].max(1) == 0).sum()))
if __name__ == '__main__':
    state(int(sys.argv[2])) if sys.argv[1] == 'state' else merge()

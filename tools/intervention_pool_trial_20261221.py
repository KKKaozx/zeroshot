"""Design trial, CPU only: can 'far from the own instruction' and 'near a competing instruction' be separated in the frozen CLIP text space?
Uses only invented commands from a small synonym table (not LIBERO-Para, no rollout result, no outcome). The final pool is generated later."""
import itertools, json, os, random
os.environ['CUDA_VISIBLE_DEVICES'] = ''
from pathlib import Path
import numpy as np, torch; torch.set_num_threads(3)
from transformers import CLIPTextModel, CLIPTokenizerFast
R = Path(__file__).resolve().parents[1]; A = json.load(open(R/'deployment/libero_ten_seeds_v1/protocol.json', encoding='utf-8'))['local_clip_assets']
O = [o['text'] for o in json.load(open(R/'deployment/vla_adapter_para_v1/para_texts.json', encoding='utf-8'))['originals']]
W = dict(put='put place set lay position move rest deposit'.split(), open=['open', 'pull open', 'slide open', 'pull out'], push=['push', 'slide', 'shove', 'move', 'nudge'], on=['turn on', 'switch on', 'activate', 'start', 'power on'],
 bowl=['bowl', 'metal bowl', 'basin', 'mixing bowl', 'soup bowl', 'gray bowl'], plate=['plate', 'platter', 'dinner plate', 'saucer', 'flat plate', 'serving plate'], stove=['stove', 'cooker', 'hob', 'cooktop', 'burner', 'electric stove'],
 cab=['cabinet', 'cupboard', 'dresser', 'chest of drawers', 'sideboard', 'black cabinet'], cheese=['cream cheese', 'cheese', 'block of cheese', 'soft cheese', 'cheese spread', 'packet of cheese'],
 wine=['wine bottle', 'bottle', 'bottle of wine', 'wine', 'liquor bottle', 'glass bottle'], rack=['rack', 'wine rack', 'bottle rack', 'wooden rack', 'wine stand', 'bottle holder'],
 mid=['middle drawer', 'center drawer', 'second drawer', 'central drawer'], top=['top drawer', 'upper drawer', 'uppermost drawer', 'highest drawer'], ont=['on top of', 'on', 'onto', 'atop'], onp=['on', 'onto', 'on top of'], inn=['in', 'into', 'inside'], fr=['to the front of', 'in front of', 'up to the front of'], ins=['inside', 'in it', 'into it'])
F = ['{open} the {mid} of the {cab}', '{open} the {top} and {put} the {bowl} {ins}', '{push} the {plate} {fr} the {stove}', '{put} the {bowl} {onp} the {plate}', '{put} the {bowl} {onp} the {stove}', '{put} the {bowl} {ont} the {cab}', '{put} the {cheese} {inn} the {bowl}', '{put} the {wine} {onp} the {rack}', '{put} the {wine} {ont} the {cab}', '{on} the {stove}']
rng = random.Random(20261221); pool = []
for t, f in enumerate(F):
    import string; ks = [k for _, k, _, _ in string.Formatter().parse(f) if k]
    c = [(f.format(**dict(zip(ks, v))), tuple(x for k, x in zip(ks, v) if k in ('bowl', 'plate', 'stove', 'cab', 'cheese', 'wine', 'rack', 'mid', 'top'))) for v in itertools.product(*(W[k] for k in ks))]
    c = [x for x in c if x[0] != O[t]]; pool += [(t, *x) for x in (rng.sample(c, 400) if len(c) > 400 else c)]
tok = CLIPTokenizerFast.from_pretrained(A); m = CLIPTextModel.from_pretrained(A).eval()
def enc(s):
    o = []
    for i in range(0, len(s), 64):
        b = tok(s[i:i+64], padding='max_length', max_length=32, truncation=True, return_tensors='pt')
        with torch.no_grad(): h = m(**b).last_hidden_state
        k = b.attention_mask.clone(); k[:, 0] = 0; k[torch.arange(len(k)), b.attention_mask.sum(1)-1] = 0      # words only, without start and end marks
        o.append(((h*k[..., None]).sum(1)/k.sum(1, keepdim=True)).numpy())
    return np.concatenate(o)
Z = enc(O); mu = Z.mean(0); u = lambda x: (x-mu)/np.linalg.norm(x-mu, axis=1, keepdims=True); S = u(enc([p[1] for p in pool])) @ u(Z).T
T = np.array([p[0] for p in pool]); own = S[np.arange(len(T)), T]; X = S.copy(); X[np.arange(len(T)), T] = -9; comp = X.max(1); who = X.argmax(1)
def pick(order, n=5):          # no object or place wording twice in the same position more than twice, no identical pair of wordings
    out = []
    for i in order:
        w = pool[i][2]
        if any(pool[j][2] == w for j in out) and len(w) > 1: continue
        if any(sum(pool[j][2][k] == w[k] for j in out) >= 2 for k in range(len(w))): continue
        out.append(i)
        if len(out) == n: break
    return out
res = {k: [] for k in ('random', 'far', 'near', 'far_matched', 'near_matched')}
for t in range(10):
    I = np.where(T == t)[0]; res['random'].append(pick(rng.sample(list(I), len(I)))); res['far'].append(pick(I[np.argsort(own[I])])); res['near'].append(pick(I[np.argsort(-comp[I])]))
    H = I[own[I] <= np.quantile(own[I], 1/3)]; res['far_matched'].append(pick(H[np.argsort(comp[H])])); res['near_matched'].append(pick(H[np.argsort(-comp[H])]))
print('pool per task', np.bincount(T).tolist(), '| share of pool with negative margin %.2f' % (own < comp).mean())
for k, v in res.items():
    i = np.array([x for y in v for x in y]); print('%-13s n=%d own %.3f competitor %.3f margin %.3f' % (k, len(i), own[i].mean(), comp[i].mean(), (own-comp)[i].mean()), '| same sentences as far: %d, near: %d' % (len(set(i) & {x for y in res['far'] for x in y}), len(set(i) & {x for y in res['near'] for x in y})))
print('per task own / competitor, far_matched vs near_matched'); 
for t in range(10): a, b = res['far_matched'][t], res['near_matched'][t]; print(t, '%.2f/%.2f  %.2f/%.2f' % (own[a].mean(), comp[a].mean(), own[b].mean(), comp[b].mean()), [pool[i][1] for i in b][:2], '->', O[np.bincount(who[b]).argmax()])
print('spearman own-competitor within task', np.round([np.corrcoef(own[T == t].argsort().argsort(), comp[T == t].argsort().argsort())[0, 1] for t in range(10)], 2).tolist())
json.dump({'pool': [dict(task=p[0], text=p[1], own=float(a), comp=float(b), nearest=int(w)) for p, a, b, w in zip(pool, own, comp, who)], 'picked': {k: [[int(x) for x in y] for y in v] for k, v in res.items()}}, open(R/'reports/intervention_design_20261221/pool_trial.json', 'w'), indent=0)

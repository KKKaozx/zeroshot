"""MiniVLA: first action chunk (normalised) of every C, U and X sentence, its rewrites, the trained instructions of the scene and the empty instruction on the first image, and the mean hidden states for the kernel variance. No simulation, no outcome.
python chunks_mini.py sentences [--limit images] | demos"""
import argparse, collections, json, os, sys, time
import data as d
ap = argparse.ArgumentParser(); ap.add_argument('part', choices=['sentences', 'demos']); ap.add_argument('--limit', type=int, default=0); a = ap.parse_args()
import numpy as np, torch
from PIL import Image
sys.path.insert(0, str(d.R/'deployment/minivla_libero90_v1')); from load_minivla import load
O = d.O/'chunks_mini'; O.mkdir(parents=True, exist_ok=True); tasks, TR, Q = d.mini(); RW = {(r['scene'], r['text']): r['rewrites'] for r in d.rows('qwen_rewrite_mini.jsonl')}; assert a.part == 'demos' or a.limit or all((q['scene'], d.clean(q['text'])) in RW for q in Q), 'rewrite the sentences first'
torch.manual_seed(7); np.random.seed(7); m = load('cuda'); keep = {}; vq = m.action_tokenizer.vq_vae; decode = vq.get_action_from_latent
def spy(z): keep['chunk'] = decode(z); return keep['chunk']
vq.get_action_from_latent = spy; tok = m.llm_backbone.tokenizer; norms = [x for n, x in m.llm_backbone.llm.named_modules() if n == 'model.norm']; assert len(norms) == 1
def hook(_, i, o):
    if 'hidden' not in keep: keep['hidden'] = o.detach()        # the first call reads the whole prompt
norms[0].register_forward_hook(hook)
q = m.get_action_stats('libero_90'); assert list(q.get('mask', [True]*6+[False])) == [True]*6+[False], q.get('mask'); (d.O/'mini_stats.json').write_text(json.dumps({k: [float(x) for x in q[k]] for k in ('q99', 'q01')}))
def axis(q): q = q.copy(); q[3] = np.clip(q[3], -1, 1); s = np.sqrt(1-q[3]**2); return np.zeros(3) if abs(s) < 1e-9 else q[:3]*2*np.arccos(q[3])/s
def query(agent, wrist, st, text, want):
    keep.clear(); img = [Image.fromarray(np.ascontiguousarray(x[::-1])) for x in (agent, wrist)]; m.predict_action(img, text, unnorm_key='libero_90'); c = keep['chunk']; E = np.asarray(c.detach().float().cpu() if torch.is_tensor(c) else c)[0]; assert E.shape == (8, 7), E.shape
    if not want: return E, None
    b = m.get_prompt_builder(); b.add_turn(role='human', message='What action should the robot take to %s?' % text.lower()); p = b.get_prompt(); e = tok(p, truncation=True, return_offsets_mapping=True); k = p.index('robot take to ')+14; pos = [i for i, (x, y) in enumerate(e['offset_mapping']) if y > k and x < k+len(text) and y > x]
    h = keep['hidden'][0].float(); n = len(h)-len(e['input_ids']); assert n > 0 and n % 2 == 0, n; return E, np.concatenate([h[1:1+n//2].mean(0).cpu().numpy(), h[1+n//2:1+n].mean(0).cpu().numpy(), h[n+pos[0]:n+pos[-1]+1].mean(0).cpu().numpy(), st[:3], axis(st[3:7]), st[7:9]]).astype(np.float32)     # images are put after the first word
t0 = time.time(); n = 0
if a.part == 'demos':
    X, which = [], []
    for t in range(34):
        z = np.load(d.O/'frames'/('mini_%02d.npz' % t))
        for k in range(len(z['number'])): X.append(query(z['agent'][k], z['wrist'][k], z['state'][k], tasks[t]['text'], True)[1]); which.append(t)
    np.savez(O/'demos.npz', X=np.stack(X), task=which); print('DEMOS_DONE', len(X)); sys.exit(0)
need = collections.defaultdict(list); [need[q['env'], s].append(q) for q in Q for s in q['states']]; print('images', len(need), flush=True)
for (e, s), L in sorted(need.items())[:a.limit or None]:
    f = O/('env%02d_state%d.npz' % (e, s))
    if f.exists(): continue
    z = np.load(d.O/'frames'/('test_%02d.npz' % e)); k = list(z['number']).index(s); im = (z['agent'][k], z['wrist'][k], z['state'][k]); sc = tasks[e]['scene']; own = sorted({q['text'] for q in L}); refs = [t for _, t in TR[sc]]; rest = sorted({y for x in own for y in RW.get((sc, d.clean(x)), [])}-set(own))
    own_out = [query(*im, x, True) for x in own]; ref_out = [query(*im, x, False)[0] for x in refs+['']]; rest_out = [query(*im, x, False)[0] for x in rest]; n += len(own)+len(refs)+1+len(rest)
    tmp = f.with_name('tmp_'+f.name); np.savez(tmp, text=np.array(own+rest), E=np.stack([x for x, _ in own_out]+rest_out).astype(np.float32), Z=np.stack([x for _, x in own_out]), refs=np.stack(ref_out[:-1]).astype(np.float32), empty=ref_out[-1].astype(np.float32)); os.replace(tmp, f); print('%s  %s  chunks %d, %.3f s each' % (time.strftime('%H:%M'), f.name, n, (time.time()-t0)/n), flush=True)
print('CHUNKS_DONE', n, flush=True)

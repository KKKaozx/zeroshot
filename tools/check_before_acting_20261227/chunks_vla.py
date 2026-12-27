"""VLA-Adapter: first action chunk (normalised) of every original and rewritten LIBERO-Para sentence on its saved first image, and the mean hidden states for the kernel variance. No simulation, no outcome. Resumable (one file for each image).
python chunks_vla.py sentences [--limit n] [--check] | demos"""
import argparse, collections, json, os, sys, time
from pathlib import Path
import data as d
ap = argparse.ArgumentParser(); ap.add_argument('part', choices=['sentences', 'demos']); ap.add_argument('--limit', type=int, default=0); ap.add_argument('--check', action='store_true', help='original sentences only, compared with the saved chunks'); a = ap.parse_args()
import numpy as np
O = d.O/'chunks_vla'; O.mkdir(parents=True, exist_ok=True); Q, refs, image_of, saved = d.vla(); RW = {r['text']: r['rewrites'] for r in d.rows('qwen_rewrite_vla.jsonl')}; assert a.part == 'demos' or a.check or all(d.clean(x) in RW for _, _, x in Q), 'rewrite the sentences first'
s = (d.R/'deployment/vla_adapter_para_v1/reference_first_frames.py').read_text(encoding='utf-8'); argv = sys.argv; sys.argv = argv[:1]
exec(s[:s.index('frames, own = {}, {}')].replace('Path(__file__).resolve().parent', "Path(r'%s')" % (d.R/'deployment/vla_adapter_para_v1'))); OUT = d.R/'reports/para_prediction_20261222'; exec(s[s.index("vla = ev.ROOT/'training_cache/vla_adapter_src'"):s.index('class Rec(ev.Recorder)')])
rec = ev.Recorder(m, head, proc, d.O); rec.on = True; F = R/'repr/first_images'
def query(img, st, text, want):
    ob = {'full_image': resize_image_for_policy(get_libero_image(img), size), 'wrist_image': resize_image_for_policy(get_libero_wrist_image(img), size), 'state': np.concatenate((st[:3], quat2axisangle(st[3:7].copy()), st[7:9]))}
    get_action(cfg, m, ob, text, processor=proc, action_head=head, proprio_projector=prop, noisy_action_projector=None, use_film=False, use_minivlm=True); E = rec.got['chunk'].float().cpu().numpy().reshape(8, 7); z = None
    if want:        # mean of the last layer for each camera and for the instruction, and the robot state
        ids = rec.got['ids'][0].tolist(); i, j = rec.span(text, ids); n = rec.image_tokens; h = rec.got['hidden'][-1][0].float(); assert len(h)-(len(ids)+65) == n and n % 2 == 0; z = np.concatenate([h[1:1+n//2].mean(0).cpu().numpy(), h[1+n//2:1+n].mean(0).cpu().numpy(), h[n+i:n+j].mean(0).cpu().numpy(), ob['state']]).astype(np.float32)
    return E, z
t0 = time.time(); n = 0
if a.part == 'demos':
    X = []; which = []
    for t in range(10):
        z = np.load(d.O/'frames'/('goal_%02d.npz' % t))
        for k in range(len(z['number'])): X.append(query({'agentview_image': z['agent'][k], 'robot0_eye_in_hand_image': z['wrist'][k]}, z['state'][k], refs[t], True)[1]); which.append(t)
    np.savez(O/'demos.npz', X=np.stack(X), task=which); print('DEMOS_DONE', len(X)); sys.exit(0)
J = json.loads((OUT/'frames.json').read_text(encoding='utf-8')); first = {}; [first.setdefault(i, k) for k, i in J['index'].items()]; need = collections.defaultdict(dict)
for (_, _, x), f, e in zip(Q, image_of, saved):
    for i, c in zip(f, e): need[int(i)][x] = c
total = sum(len({d.clean(x) for x in v} | {d.clean(y) for x in v for y in RW.get(d.clean(x), [])}) for v in need.values()); worst = 0.; left = a.limit or 10**9; print('images', len(need), 'chunks', total, flush=True); ev.keep_awake(True)
for i in sorted(need):
    f = O/('image_%03d.npz' % i)
    if f.exists() and not a.check: total -= len(np.load(f)['text']); continue
    st = np.load(R/('repr/state%s_task%s' % tuple(first[i].split('/')[0].split('_')))/(first[i].split('/')[1]+'.npz'))['state']; _, _, p, w = J['frames'][i]; img = {'agentview_image': np.load(F/(p+'.npy')), 'robot0_eye_in_hand_image': np.load(F/(w+'.npy'))}; T, E, Z = [], [], []; own = list(need[i])[:a.limit and max(1, a.limit//len(need)+1) if a.check else None]
    for x in own+([] if a.check else sorted({y for x in need[i] for y in RW[d.clean(x)]}-set(own))):
        c, z = query(img, st, x, x in need[i]); T.append(x); E.append(c); n += 1
        if z is not None: Z.append(z); worst = max(worst, float(np.abs(c-need[i][x]).max()))
        if n % 1000 == 0: print('%s  %d/%d  %.3f s each, %.1f h left; largest difference from the saved chunks %.2g' % (time.strftime('%m-%d %H:%M'), n, total, (time.time()-t0)/n, (total-n)*(time.time()-t0)/n/3600, worst), flush=True)
    if not a.check: tmp = f.with_name('tmp_'+f.name); np.savez(tmp, text=np.array(T), E=np.stack(E).astype(np.float32), Z=np.stack(Z), own=len(own)); os.replace(tmp, f)
    if n >= left: break
print('CHUNKS_DONE' if not a.limit else 'CHECKED', n, '%.3f s each' % ((time.time()-t0)/max(n, 1)), 'largest difference from the saved chunks', worst, flush=True); ev.keep_awake(False); assert worst < 1e-3, 'not the same as the saved chunks'

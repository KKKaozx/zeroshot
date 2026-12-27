"""在 97 张第一帧上补算空指令、"do something"、"xxx" 的第一段动作 E（不跑仿真）。同时重算几条原指令，核对和以前存的完全一样。"""
from pathlib import Path
s = (Path(__file__).resolve().parents[1]/'deployment/vla_adapter_para_v1/reference_first_frames.py').read_text(encoding='utf-8')
def cut(a, b): return s[s.index(a):s.index(b)]
head = s[:s.index('frames, own = {}, {}')].replace('Path(__file__).resolve().parent', "Path(r'%s')" % (Path(__file__).resolve().parents[1]/'deployment/vla_adapter_para_v1'))
exec(head)
OUT2 = ev.ROOT/'reports/default_explanation_20261223'; J = json.loads((OUT/'frames.json').read_text(encoding='utf-8')); keys = J['frames']; first = {}
for k, i in J['index'].items(): first.setdefault(i, k)
ref = np.load(OUT/'reference_frames.npz')['E']
exec(cut("vla = ev.ROOT/'training_cache/vla_adapter_src'", 'class Rec(ev.Recorder)'))
rec = ev.Recorder(m, head, proc, OUT2); rec.on = True; F = R/'repr/first_images'
orig = [r['text'] for r in ev.read(ev.HERE/'para_texts.json')['originals']]; TEXTS = ['', 'do something', 'xxx']; E = np.zeros((len(keys), 3, 8, 7), np.float32); same = 0; tried = 0; t0 = time.time()
for i, (s_, t, a, w) in enumerate(keys):
    st = np.load(R/('repr/state%s_task%s' % tuple(first[i].split('/')[0].split('_')))/(first[i].split('/')[1]+'.npz'))['state']
    obs = {'agentview_image': np.load(F/(a+'.npy')), 'robot0_eye_in_hand_image': np.load(F/(w+'.npy'))}
    for k, text in enumerate(TEXTS+([orig[i % 10]] if i % 10 == 3 else [])):
        ob = {'full_image': resize_image_for_policy(get_libero_image(obs), size), 'wrist_image': resize_image_for_policy(get_libero_wrist_image(obs), size),
              'state': np.concatenate((st[:3], quat2axisangle(st[3:7].copy()), st[7:9]))}
        get_action(cfg, m, ob, text, processor=proc, action_head=head, proprio_projector=prop, noisy_action_projector=None, use_film=False, use_minivlm=True)
        e = rec.got['chunk'].float().cpu().numpy().reshape(8, 7)
        if k < 3: E[i, k] = e
        else: tried += 1; same += np.array_equal(e, ref[i, i % 10])
assert np.isfinite(E).all(); np.savez(OUT2/'empty_chunks.npz', E=E); print('EMPTY_DONE', len(keys), 'frames; originals re-run', tried, 'identical', same, '%.0f s' % (time.time()-t0), flush=True)

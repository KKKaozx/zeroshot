"""十条原指令在每一张评测用过的第一帧上各算一次 C、D、E（2026-12-22）。不跑仿真，不读成败。
方案要求 C、D、E 和十条原指令"在同一张画面上"比较；正式评测里，原指令只在自己的场景跑过，所以在这里补算。
核对：本场景自己的原指令重新算出来的结果，要和正式评测当时存下的一致。
输出 reports/para_prediction_20261222/reference_frames.npz 和 frames.json。"""
import json, os, sys, time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import evaluate_para as ev
R = ev.ROOT/'reports/formal_vla_para_20261220'; OUT = ev.ROOT/'reports/para_prediction_20261222'
os.environ.update(HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1', TF_CPP_MIN_LOG_LEVEL='3', WANDB_MODE='disabled')
import numpy as np
def frame(p):
    z = np.load(p); return z['images'].tolist(), z['state']
frames, own = {}, {}                       # (state, task) -> list of distinct frames
index = {}
for s in range(5):
    for t in range(10):
        ps = sorted((R/('repr/state%d_task%d' % (s, t))).glob('*.npz'))
        with ThreadPoolExecutor(8) as e: got = list(e.map(frame, ps))
        for p, (im, st) in zip(ps, got):
            k = (s, t, im[0], im[1], st.tobytes()); i = frames.setdefault(k, len(frames)); index['%d_%d/%s' % (s, t, p.stem)] = i
            if p.stem == 'original_eval%d' % t: own[i] = p
keys = list(frames); print('distinct first frames', len(keys), 'for', len(index), 'episodes', flush=True)
vla = ev.ROOT/'training_cache/vla_adapter_src'; ck = ev.ROOT/'training_cache/vla_adapter_ckpt/LIBERO-Goal-Pro'
os.chdir(vla); sys.argv.append('libero'); sys.path[:0] = [str(vla), str(ev.ROOT/'training_cache/libero_author_8f1084e')]
cfgd = R/'_libero_config'; os.environ['LIBERO_CONFIG_PATH'] = str(cfgd)
import tensorflow as tf; tf.config.set_visible_devices([], 'GPU')
import torch
from experiments.robot.libero.libero_utils import get_libero_image, get_libero_wrist_image, quat2axisangle
from experiments.robot.openvla_utils import get_action_head, get_processor, get_proprio_projector, resize_image_for_policy
from experiments.robot.robot_utils import get_action, get_image_resize_size, get_model, set_seed_everywhere
class Cfg:
    model_family = 'openvla'; pretrained_checkpoint = str(ck); use_l1_regression = True; use_minivlm = True; num_diffusion_steps = 50; use_film = False
    num_images_in_input = 2; use_proprio = True; center_crop = True; num_open_loop_steps = 8; unnorm_key = 'libero_goal'; load_in_8bit = False
    load_in_4bit = False; task_suite_name = 'libero_goal'; save_version = 'vla-adapter'; use_pro_version = True
cfg = Cfg(); set_seed_everywhere(7); m = get_model(cfg); m.set_version('vla-adapter')
if cfg.unnorm_key not in m.norm_stats: cfg.unnorm_key = 'libero_goal_no_noops'
prop = get_proprio_projector(cfg, m.llm_dim, proprio_dim=8); head = get_action_head(cfg, m.llm_dim); proc = get_processor(cfg); size = get_image_resize_size(cfg)
class Rec(ev.Recorder):
    def grab(self, text):
        ids = self.got['ids'][0].tolist(); i, j = self.span(text, ids); sh = self.image_tokens
        assert self.got['hidden'][0].shape[1] - (len(ids)+65) == sh
        half = lambda x: x.float().cpu().numpy().astype(np.float16)
        return np.stack([half(h[0, sh+i:sh+j]) for h in self.got['hidden']]), half(self.got['head_in'][0, :, sh:]), self.got['chunk'].float().cpu().numpy().reshape(8, 7)
rec = Rec(m, head, proc, OUT); rec.on = True
texts = [r['text'] for r in ev.read(ev.HERE/'para_texts.json')['originals']]
n = len(keys); C = np.zeros((n, 10, 25, 896), np.float32); D = np.zeros((n, 10, 25, 64, 896), np.float16); E = np.zeros((n, 10, 8, 7), np.float32)
worst = {'C': 0., 'D': 0., 'E': 0.}; exact = 0; t0 = time.time(); F = R/'repr/first_images'
for i, (s, t, a, w, st) in enumerate(keys):
    st = np.frombuffer(st); obs = {'agentview_image': np.load(F/(a+'.npy')), 'robot0_eye_in_hand_image': np.load(F/(w+'.npy'))}
    for k, text in enumerate(texts):
        ob = {'full_image': resize_image_for_policy(get_libero_image(obs), size), 'wrist_image': resize_image_for_policy(get_libero_wrist_image(obs), size),
              'state': np.concatenate((st[:3], quat2axisangle(st[3:7].copy()), st[7:9]))}
        get_action(cfg, m, ob, text, processor=proc, action_head=head, proprio_projector=prop, noisy_action_projector=None, use_film=False, use_minivlm=True)
        c, d, e = rec.grab(text); C[i, k] = c.astype(np.float32).mean(1); D[i, k] = d; E[i, k] = e
        if k == t and i in own:
            z = np.load(own[i]); dif = {q: float(np.abs(z[q].astype(np.float32)-v.astype(np.float32)).max()) for q, v in (('C', c), ('D', d), ('E', e))}
            exact += not any(dif.values()); worst = {q: max(worst[q], dif[q]) for q in dif}
    if i % 20 == 0: print(i, n, '%.0f s' % (time.time()-t0), flush=True)
assert np.isfinite(C).all() and np.isfinite(D).all() and np.isfinite(E).all()
np.savez(OUT/'reference_frames.npz', C=C, D=D, E=E)
(OUT/'frames.json').write_text(json.dumps({'frames': [[s, t, a, w] for s, t, a, w, _ in keys], 'index': index, 'own_checked': len(own), 'own_identical': exact, 'largest_difference': worst}), encoding='utf-8')
print('REFERENCE_DONE frames', n, '| own originals re-run', len(own), 'bit-identical', exact, 'largest difference', worst, flush=True)

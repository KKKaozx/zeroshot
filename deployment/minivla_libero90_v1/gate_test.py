"""MiniVLA 在选定的 LIBERO-90 场景上的门槛测试：只跑 31 条原指令 × 20 个初始状态，每次预测执行 1 步或 8 步（2026-12-22）。
规则见 docs/SECOND_SETTING_PROTOCOL_20261220_en.md 第 3 节。不跑任何换说法。
和官方 run_libero_eval.py 相同：224 分辨率、上下翻转、先等 10 步、最多 400 步、夹爪取正负号、不裁剪中心。
不同：每个回合前重新 seed(0)（可重复）；指令用训练时的原文；记录同场景各任务目标第一次成立的步数；中断后重新运行会接着跑；出错会停下，不记成失败。
顺序：先做初始状态 0-4 的全部任务，再 5-9 ……；同一批里先 8 步再 1 步。"""
import argparse, hashlib, json, os, sys, time
from pathlib import Path
HERE = Path(__file__).resolve().parent; ROOT = HERE.parents[1]; MAX, WAIT = 400, 10
ap = argparse.ArgumentParser(); ap.add_argument('--output', required=True); ap.add_argument('--steps', type=int, nargs='*', default=[8, 1]); ap.add_argument('--states', type=int, nargs='*', default=list(range(20)))
ap.add_argument('--tasks', type=int, nargs='*', default=list(range(31))); ap.add_argument('--film', action='store_true'); a = ap.parse_args()
out = Path(a.output).resolve(); out.mkdir(parents=True, exist_ok=True); LOG = out/'episodes.jsonl'
sel = json.loads((ROOT/'reports/competing_task_design_20261220/libero90_selected.json').read_text(encoding='utf-8'))
tasks = [dict(scene=s, name=t['file'].replace('_demo.hdf5', ''), text=t['training_instruction']) for s, v in sel.items() for t in v]; assert len(tasks) == 31
sys.path.insert(0, str(ROOT/'deployment/vla_adapter_para_v1')); import evaluate_para as ev
done = ev.load_done(LOG); blocks = []
for lo in range(0, 20, 5):
    for i in a.tasks:
        b = [(k, s) for s in a.states if lo <= s < lo+5 for k in a.steps if '%d:%d:%d' % (k, i, s) not in done]
        if b: blocks.append((i, b))
left = sum(len(b) for _, b in blocks); total = len(a.tasks)*len(a.states)*len(a.steps); print('共 %d 个回合，还剩 %d 个。随时可以按 Ctrl+C 停止，重新运行就接着跑。' % (total, left), flush=True)
if not left: print('ALL_DONE'); sys.exit(0)
lib = ROOT/'training_cache/libero_author_8f1084e'; base = lib/'libero/libero'; cfg = out/'_libero_config'; cfg.mkdir(exist_ok=True)
(cfg/'config.yaml').write_text('\n'.join('%s: %s' % (k, v.as_posix()) for k, v in dict(benchmark_root=base, bddl_files=base/'bddl_files', init_states=base/'init_files', assets=base/'assets', datasets=cfg).items()), encoding='utf-8')
os.environ.update(LIBERO_CONFIG_PATH=str(cfg), TMP=str(ROOT/'training_cache/tmp'), TEMP=str(ROOT/'training_cache/tmp')); os.environ.setdefault('MUJOCO_GL', 'glfw' if os.name == 'nt' else 'egl')
sys.path.insert(0, str(lib))
import numpy as np, torch
from PIL import Image
import libero.libero.envs.bddl_utils as BU
from libero.libero.envs import OffScreenRenderEnv
sys.path.insert(0, str(HERE)); from load_minivla import load, to_env, CKPT
torch.manual_seed(7); np.random.seed(7); m = load('cuda'); keep = {}; vq = m.action_tokenizer.vq_vae; decode = vq.get_action_from_latent
def spy(z): keep['chunk'] = decode(z); return keep['chunk']
vq.get_action_from_latent = spy
S = m.get_action_stats('libero_90'); mask = np.array(S.get('mask', np.ones(7, bool))); hi, lo_ = np.array(S['q99']), np.array(S['q01'])
def predict(obs, text):
    img = [Image.fromarray(np.ascontiguousarray(obs[k][::-1])) for k in ('agentview_image', 'robot0_eye_in_hand_image')]; first = m.predict_action(img, text, unnorm_key='libero_90')
    c = keep['chunk']; c = np.asarray(c.detach().float().cpu() if torch.is_tensor(c) else c)[0]; assert c.shape == (8, 7), c.shape
    c = np.where(mask, .5*(c+1)*(hi-lo_)+lo_, c); assert np.allclose(c[0], first); return [to_env(x) for x in c]
goals = {i: BU.robosuite_parse_problem(str(base/'bddl_files/libero_90'/(t['name']+'.bddl')))['goal_state'] for i, t in enumerate(tasks)}
ck = dict(checkpoint=CKPT.name, bytes=CKPT.stat().st_size, tasks=[t['name'] for t in tasks], max_steps=MAX, wait=WAIT); sf = out/'settings.json'
if sf.exists() and json.loads(sf.read_text(encoding='utf-8')) != ck: raise SystemExit('设置和已有结果不同，不混在一起')
sf.write_text(json.dumps(ck, indent=1), encoding='utf-8'); ev.keep_awake(True); t0 = time.time(); n = 0; last = 0
try:
    for i, block in blocks:
        t = tasks[i]; init = np.asarray(torch.load(base/'init_files/libero_90'/(t['name']+'.pruned_init'), weights_only=False)); near = [j for j, u in enumerate(tasks) if u['scene'] == t['scene']]
        env = OffScreenRenderEnv(bddl_file_name=str(base/'bddl_files/libero_90'/(t['name']+'.bddl')), camera_heights=224, camera_widths=224, ignore_done=True, horizon=MAX+WAIT+50); inner = env.env
        holds = lambda j: all(inner._eval_predicate(x) for x in goals[j])
        for k, s in block:
            e0 = time.time(); env.seed(0); env.reset(); obs = env.set_init_state(init[s])
            for _ in range(WAIT): obs, _, _, _ = env.step([0, 0, 0, 0, 0, 0, -1])
            first = {j: 0 for j in near if holds(j)}; q = []; ok = False; calls = 0; net = 0.; film = []
            for tick in range(1, MAX+1):
                if not q: c0 = time.time(); q = predict(obs, t['text'])[:k]; net += time.time()-c0; calls += 1
                obs, _, _, _ = env.step(q.pop(0).tolist())
                if a.film and tick % 10 == 0: film.append(obs['agentview_image'][::-1].copy())
                for j in near:
                    if j not in first and holds(j): first[j] = tick
                if env.check_success(): ok = True; break
            r = dict(key='%d:%d:%d' % (k, i, s), steps=k, task=i, state=s, success=ok, ticks=tick, goal_first_tick={str(j): v for j, v in sorted(first.items())}, calls=calls, model_seconds=round(net, 2), seconds=round(time.time()-e0, 2))
            with LOG.open('a', encoding='utf-8') as h: h.write(json.dumps(r)+'\n'); h.flush(); os.fsync(h.fileno())
            if film: Image.fromarray(np.concatenate([film[int(x*(len(film)-1))] for x in (0, .25, .5, .75, 1)], 1)).save(out/('film_%d_%d_%d.png' % (k, i, s)))
            n += 1; now = time.time()
            if now-last > 60 or n == left: last = now; print('%s  已完成 %d/%d  本次平均每回合 %.1f 秒  (每次执行 %d 步，任务 %d，状态 %d)' % (time.strftime('%m-%d %H:%M'), total-left+n, total, (now-t0)/n, k, i, s), flush=True)
        env.close()
    print('ALL_DONE', flush=True)
except KeyboardInterrupt: print('\n已停止，进度已保存。重新运行同一条命令就接着跑。'); sys.exit(130)
finally: ev.keep_awake(False)

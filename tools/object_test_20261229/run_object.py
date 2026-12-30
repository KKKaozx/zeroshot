"""MiniVLA, object test of "on top of" (docs/OBJECT_TEST_PROTOCOL_20261229_en.md). Made from deployment/minivla_test_v1/run_test.py: same model, images, waiting steps, at most 400 steps, 8 executed steps per prediction, furniture fixed at its first place.
Differences: the sentences, and for every object of the scene the first step at which it is on top of the cabinet is recorded.
Usage: run_object.py orig one | main | dest [--limit n --output folder] | --check. Resumable. Refuses to run without the lock file; --check needs no lock and writes nothing."""
import argparse, json, os, sys, time
from pathlib import Path
HERE = Path(__file__).resolve().parent; sys.path.insert(0, str(HERE)); import design as d
ROOT = d.R; MAX, WAIT, STEPS = 400, 10, 8; MOMENTS = (0, 20, 40, 80, 120, 180, 240, 320)
ap = argparse.ArgumentParser(); ap.add_argument('parts', nargs='*', choices=['orig', 'one', 'main', 'dest', []]); ap.add_argument('--output', default=str(d.O)); ap.add_argument('--limit', type=int, default=0); ap.add_argument('--check', action='store_true'); a = ap.parse_args()
if not a.check and not d.locked(): raise SystemExit('还没有锁定，不能跑。要等老师同意方案。')
out = Path(a.output).resolve(); sys.path.insert(0, str(ROOT/'deployment/vla_adapter_para_v1')); import evaluate_para as ev
todo = {}
for p in ([] if a.check else a.parts):
    form = None
    if p == 'main':
        f = out/'form.json'
        if not f.exists(): raise SystemExit('先跑完第一步并选好说法')
        form = json.loads(f.read_text(encoding='utf-8'))['form']
        if form is None: print('两种说法都没有效果，按方案不跑主检验。', flush=True); continue
    J = d.jobs(p, form); done = ev.load_done(out/(p+'.jsonl')); assert set(done) <= {j['key'] for j in J}, '结果文件和现在的任务不一致'
    L = [j for j in J if j['key'] not in done]; todo[p] = L[::max(1, len(L)//a.limit)][:a.limit] if a.limit else L; print('部分 %-4s 共 %4d 个回合，还剩 %4d 个' % (p, len(J), len(L)), flush=True)
if not a.check and not any(todo.values()): print('ALL_DONE'); sys.exit(0)
out.mkdir(parents=True, exist_ok=True) if not a.check else None
cfg = ROOT/'training_cache/tmp/object_test_libero_config'; cfg.mkdir(parents=True, exist_ok=True); base = d.BASE
(cfg/'config.yaml').write_text('\n'.join('%s: %s' % (k, v.as_posix()) for k, v in dict(benchmark_root=base, bddl_files=base/'bddl_files', init_states=base/'init_files', assets=base/'assets', datasets=cfg).items()), encoding='utf-8')
os.environ.update(LIBERO_CONFIG_PATH=str(cfg), TMP=str(ROOT/'training_cache/tmp'), TEMP=str(ROOT/'training_cache/tmp')); os.environ.setdefault('MUJOCO_GL', 'glfw' if os.name == 'nt' else 'egl'); sys.path.insert(0, str(ROOT/'training_cache/libero_author_8f1084e'))
import numpy as np, torch
from PIL import Image
import libero.libero.envs.bddl_utils as BU
from libero.libero.envs import OffScreenRenderEnv
sys.path.insert(0, str(ROOT/'deployment/minivla_libero90_v1')); from load_minivla import load, to_env, CKPT
bddl = lambda stem: str(base/'bddl_files/libero_90'/(stem+'.bddl')); GOAL = {t: BU.robosuite_parse_problem(bddl(t))['goal_state'] for s in d.SCENES for t in d.TASKS[s]}
torch.manual_seed(7); np.random.seed(7); m = load('cuda'); keep = {}; vq = m.action_tokenizer.vq_vae; decode = vq.get_action_from_latent


def spy(z): keep['chunk'] = decode(z); return keep['chunk']


vq.get_action_from_latent = spy
Q = m.get_action_stats('libero_90'); mask = np.array(Q.get('mask', np.ones(7, bool))); hi, lo = np.array(Q['q99']), np.array(Q['q01'])


def predict(pair, text):      # pair: the two camera images as stored by the simulator
    img = [Image.fromarray(np.ascontiguousarray(x[::-1])) for x in pair]; one = m.predict_action(img, text, unnorm_key='libero_90')
    c = keep['chunk']; c = np.asarray(c.detach().float().cpu() if torch.is_tensor(c) else c)[0]; assert c.shape == (8, 7), c.shape
    c = np.where(mask, .5*(c+1)*(hi-lo)+lo, c); assert np.allclose(c[0], one); return c


def furniture(env): e = env.env; return {b: e.sim.model.body_name2id(o.root_body) for b, o in e.fixtures_dict.items()}


def make(stem):      # the furniture keeps the place of the first reset in all episodes, as in the earlier MiniVLA tests
    env = OffScreenRenderEnv(bddl_file_name=bddl(stem), camera_heights=224, camera_widths=224, ignore_done=True, horizon=MAX+WAIT+50); env.seed(0); env.reset(); env.place = {b: (env.env.sim.model.body_pos[i].copy(), env.env.sim.model.body_quat[i].copy()) for b, i in furniture(env).items()}
    return env, np.asarray(torch.load(base/'init_files/libero_90'/(stem+'.pruned_init'), weights_only=False))


def episode(env, init, j):
    e0 = time.time(); inner = env.env; holds = lambda g: all(inner._eval_predicate(x) for x in g); env.seed(0); env.reset(); M = inner.sim.model
    trained = {t: GOAL[t] for t in d.TASKS[j['s']]}; top = {o: [['on', o, d.PLACE[j['s']]]] for o in d.MOVE[j['s']]}; aim = GOAL[j['env']] if j['id'] is None else [d.BY[j['id']]['ask']]
    for b, i in furniture(env).items(): M.body_pos[i], M.body_quat[i] = env.place[b]
    obs = env.set_init_state(init[j['state']])
    for _ in range(WAIT): obs, _, _, _ = env.step([0, 0, 0, 0, 0, 0, -1])
    first = {k: 0 for k, g in trained.items() if holds(g)}; up = {k: 0 for k, g in top.items() if holds(g)}; at_start = holds(aim); pair = lambda: (obs['agentview_image'].copy(), obs['robot0_eye_in_hand_image'].copy()); img = {0: pair()}; path = [obs['robot0_eef_pos'].copy()]; q = []; calls = 0; end = False; E = None
    for tick in range(1, MAX+1):
        if not q: c = predict(pair(), j['text']); E = c if E is None else E; q = [to_env(x) for x in c]; calls += 1
        obs, _, _, _ = env.step(q.pop(0).tolist())
        for G, H in ((trained, first), (top, up)):
            for k, g in G.items():
                if k not in H and holds(g): H[k] = tick
        if tick in MOMENTS: img[tick] = pair()
        if tick % 8 == 0: path.append(obs['robot0_eef_pos'].copy())
        end = holds(aim)
        if end: break
    last = sorted(k for k, g in top.items() if holds(g))
    return dict(j, ended=bool(end), at_start=bool(at_start), ticks=tick, trained_first_tick=first, top_first_tick=up, top_at_end=last, calls=calls, first_chunk=np.asarray(E, float).tolist(), hand_path=np.round(path, 4).tolist(), seconds=round(time.time()-e0, 2)), img


if a.check:         # two finished episodes of the earlier run must come out identical
    old = {(r['env'], r['state']): r for r in map(json.loads, open(ROOT/'reports/formal_minivla_20261227/orig.jsonl', encoding='utf-8'))}; bad = 0
    for s, n in ((4, 8), (5, 14)):
        t = next(t for t in d.TASKS[s] if d.words(t) == d.ONTOP[s][0]); env, I = make(t); r, _ = episode(env, I, dict(part='check', key='', id=None, text=d.words(t), s=s, env=t, state=0)); env.close(); o = old[n, 0]; assert o['text'] == r['text']
        same = all(r[k] == o[k] for k in ('ended', 'ticks', 'first_chunk', 'hand_path', 'calls')); bad += not same; print('CHECK 厨房 %d：和以前的同一个回合相同 %s（%d 步）' % (s, same, r['ticks']), flush=True)
    print('CHECK_DONE 不同的有 %d 个' % bad, flush=True); sys.exit(bool(bad))
ck = dict(checkpoint=CKPT.name, bytes=CKPT.stat().st_size, max_steps=MAX, wait=WAIT, steps=STEPS, lock=d.sha(d.D/'frozen_before_run.txt')); sf = out/'settings.json'
if sf.exists() and json.loads(sf.read_text(encoding='utf-8')) != ck: raise SystemExit('设置和已有结果不同，不混在一起')
sf.write_text(json.dumps(ck, indent=1), encoding='utf-8'); ev.keep_awake(True); t0 = time.time(); n = 0; last = 0; left = sum(map(len, todo.values()))
print('随时可以按 Ctrl+C 停止，重新运行就接着跑。', flush=True)
try:
    for p, L in todo.items():
        env = None; now_env = None
        for j in L:
            if j['env'] != now_env:
                if env: env.close()
                env, I = make(j['env']); now_env = j['env']
            r, img = episode(env, I, j)
            if not r['ended']:
                f = out/'images'/p/(j['key'].replace(':', '_')+'.npz'); f.parent.mkdir(parents=True, exist_ok=True); tmp = f.with_name('tmp.npz'); np.savez_compressed(tmp, moments=sorted(img), agent=np.stack([img[k][0] for k in sorted(img)]), wrist=np.stack([img[k][1] for k in sorted(img)])); os.replace(tmp, f)
            with (out/(p+'.jsonl')).open('a', encoding='utf-8') as h: h.write(json.dumps(r, allow_nan=False)+'\n'); h.flush(); os.fsync(h.fileno())
            n += 1; now = time.time()
            if now-last > 60 or n == left: last = now; print('%s  部分 %s，已完成 %d/%d  每回合 %.1f 秒  预计还要 %.1f 小时' % (time.strftime('%m-%d %H:%M'), p, n, left, (now-t0)/n, (now-t0)/n*(left-n)/3600), flush=True)
        if env: env.close()
        print('PART_DONE %s' % p, flush=True)
    print('ALL_DONE', flush=True)
except KeyboardInterrupt: print('\n已停止，进度已保存。重新运行同一条命令就接着跑。'); sys.exit(130)
finally: ev.keep_awake(False)

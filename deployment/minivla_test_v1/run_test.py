"""MiniVLA in six LIBERO-90 scenes: all test sentences (protocol docs/SECOND_SETTING_PROTOCOL_V3_20261227_en.md, section 10). Made from ../minivla_libero90_v1/gate_test.py.
Same model, images, waiting steps, at most 400 steps, 8 executed steps per prediction, env.seed(0) before every episode. Differences: the sentences, the end of an episode, all trained goals and the 12 new goals of a scene are recorded, and images are kept.
End of an episode: A, B, C, orig: the task of the sentence is completed. E, N, X: the first trained task that was not true at the start is completed. U: the new request is completed. T: the instructed trained task is completed. Otherwise after 400 steps.
Usage: run_test.py --parts E N A B new orig C T [--limit n] [--output folder] | --check. Resumable."""
import argparse, json, os, sys, time, collections
from pathlib import Path
HERE = Path(__file__).resolve().parent; ROOT = HERE.parents[1]; MAX, WAIT, STEPS = 400, 10, 8; MOMENTS = (0, 20, 40, 80, 120, 180, 240, 320); ORDER = ['E', 'N', 'A', 'B', 'new', 'orig', 'C', 'T']
ap = argparse.ArgumentParser(); ap.add_argument('--parts', nargs='*', default=ORDER[:7], choices=ORDER); ap.add_argument('--output', default=str(ROOT/'reports/formal_minivla_20261227')); ap.add_argument('--limit', type=int, default=0); ap.add_argument('--check', action='store_true'); ap.add_argument('--tasks', type=int, nargs='*', default=[0, 8, 15, 20, 24]); a = ap.parse_args()
read = lambda p: json.loads((ROOT/p).read_text(encoding='utf-8')); sel = read('reports/competing_task_design_20261220/libero90_selected.json')
tasks = [dict(scene=s, name=t['file'].replace('_demo.hdf5', ''), text=t['training_instruction']) for s, v in sel.items() for t in v]; assert len(tasks) == 31
S = read('reports/minivla_sentences_20261226/sentences_v3.json'); X = read('reports/minivla_requests_20261226/requests.json'); first_task = {}
for i, t in enumerate(tasks): first_task.setdefault(t['scene'], i)
new_goals = {}      # request -> (number, goal)
for q in X:
    if q['part'] == 'U': new_goals.setdefault((q['scene'], q['request']), (100+len(new_goals), q['goal']))
def jobs(part):     # (key, text, environment task, state, end rule, goal number)
    J = []; add = lambda k, x, e, s, end, g=None, i=None: J.append(dict(part=part, key='%s:%s:%d:%d' % (part, k, e, s), id=i, text=x, env=e, state=s, end=end, goal=g))
    if part == 'E': [add(n, x, e, s, 'first') for e in range(31) for s in range(20, 30) for n, x in (('empty', ''), ('something', 'do something'), ('xxx', 'xxx'))]
    elif part in 'ABC': [add(q['id'], q['text'], q['task'], s, 'goal', q['task'], q['id']) for q in S if q['part'] == part for s in range(3 if part == 'C' else 5)]
    elif part == 'N': [add(q['id'], q['text'], first_task[q['scene']], s, 'first', None, q['id']) for q in X if q['part'] == 'N' for s in range(5)]
    elif part == 'new': [add(q['id'], q['text'], first_task[q['scene']], s, 'goal' if q['part'] == 'U' else 'first', new_goals[q['scene'], q['request']][0] if q['part'] == 'U' else None, q['id']) for q in X if q['part'] in 'UX' for s in range(5)]
    elif part == 'orig': [add('orig', t['text'], e, s, 'goal', e) for e, t in enumerate(tasks) for s in range(5)]
    else: [add('to%d' % g, tasks[g]['text'], e, s, 'goal', g) for e, g, s in read('reports/minivla_translation_20261227/needed.json')]
    assert len({j['key'] for j in J}) == len(J); return sorted(J, key=lambda j: j['env'])      # one environment after the other
out = Path(a.output).resolve(); out.mkdir(parents=True, exist_ok=True); sys.path.insert(0, str(ROOT/'deployment/vla_adapter_para_v1')); import evaluate_para as ev
if a.check: a.parts = []
todo = {}
for p in a.parts:
    J = jobs(p); d = ev.load_done(out/(p+'.jsonl')); L = [j for j in J if j['key'] not in d]; todo[p] = (L[::max(1, len(L)//a.limit)][:a.limit] if a.limit else L, len(J)); print('部分 %-4s 共 %5d 个回合，还剩 %5d 个' % (p, len(J), len(L)), flush=True)
if not a.check and not any(L for L, _ in todo.values()): print('ALL_DONE'); sys.exit(0)
if not a.check: print('随时可以按 Ctrl+C 停止，重新运行就接着跑。', flush=True)
lib = ROOT/'training_cache/libero_author_8f1084e'; base = lib/'libero/libero'; cfg = out/'_libero_config'; cfg.mkdir(exist_ok=True)
(cfg/'config.yaml').write_text('\n'.join('%s: %s' % (k, v.as_posix()) for k, v in dict(benchmark_root=base, bddl_files=base/'bddl_files', init_states=base/'init_files', assets=base/'assets', datasets=cfg).items()), encoding='utf-8')
os.environ.update(LIBERO_CONFIG_PATH=str(cfg), TMP=str(ROOT/'training_cache/tmp'), TEMP=str(ROOT/'training_cache/tmp')); os.environ.setdefault('MUJOCO_GL', 'glfw' if os.name == 'nt' else 'egl'); sys.path.insert(0, str(lib))
import numpy as np, torch
from PIL import Image
import libero.libero.envs.bddl_utils as BU
from libero.libero.envs import OffScreenRenderEnv
sys.path.insert(0, str(ROOT/'deployment/minivla_libero90_v1')); from load_minivla import load, to_env, CKPT
goal_of = lambda name: BU.robosuite_parse_problem(str(base/'bddl_files/libero_90'/(name+'.bddl')))['goal_state']; G = collections.defaultdict(dict)
for i, t in enumerate(tasks): G[t['scene']][i] = goal_of(t['name'])
n = 31; EXTRA = {}
for s in sel:       # the trained tasks of these scenes that are not among the 31
    for f in sorted((base/'bddl_files/libero_90').glob(s+'_*.bddl')):
        if f.stem not in {t['name'] for t in tasks}: G[s][n] = goal_of(f.stem); EXTRA[n] = f.stem; n += 1
assert n == 34, EXTRA
NEW = collections.defaultdict(dict); [NEW[s].update({k: [g]}) for (s, _), (k, g) in new_goals.items()]; assert sum(map(len, NEW.values())) == 12
torch.manual_seed(7); np.random.seed(7); m = load('cuda'); keep = {}; vq = m.action_tokenizer.vq_vae; decode = vq.get_action_from_latent
def spy(z): keep['chunk'] = decode(z); return keep['chunk']
vq.get_action_from_latent = spy
Q = m.get_action_stats('libero_90'); mask = np.array(Q.get('mask', np.ones(7, bool))); hi, lo = np.array(Q['q99']), np.array(Q['q01'])
def predict(pair, text):      # pair: the two camera images as stored by the simulator
    img = [Image.fromarray(np.ascontiguousarray(x[::-1])) for x in pair]; one = m.predict_action(img, text, unnorm_key='libero_90')
    c = keep['chunk']; c = np.asarray(c.detach().float().cpu() if torch.is_tensor(c) else c)[0]; assert c.shape == (8, 7), c.shape
    c = np.where(mask, .5*(c+1)*(hi-lo)+lo, c); assert np.allclose(c[0], one); return c
def furniture(env): d = env.env; return {b: d.sim.model.body_name2id(o.root_body) for b, o in d.fixtures_dict.items()}
def make(e):      # LIBERO-90 draws more random numbers at every reset, so the cabinet and the rack move by up to 2 cm even with a fixed seed; the place of the first reset is kept for all episodes
    t = tasks[e]; env = OffScreenRenderEnv(bddl_file_name=str(base/'bddl_files/libero_90'/(t['name']+'.bddl')), camera_heights=224, camera_widths=224, ignore_done=True, horizon=MAX+WAIT+50); env.seed(0); env.reset(); env.place = {b: (env.env.sim.model.body_pos[i].copy(), env.env.sim.model.body_quat[i].copy()) for b, i in furniture(env).items()}
    return env, np.asarray(torch.load(base/'init_files/libero_90'/(t['name']+'.pruned_init'), weights_only=False))
def episode(env, init, j):
    e0 = time.time(); inner = env.env; sc = tasks[j['env']]['scene']; g1, g2 = G[sc], NEW[sc]; holds = lambda g: all(inner._eval_predicate(x) for x in g); env.seed(0); env.reset(); M = inner.sim.model
    for b, i in furniture(env).items(): M.body_pos[i], M.body_quat[i] = env.place[b]
    obs = env.set_init_state(init[j['state']])
    for _ in range(WAIT): obs, _, _, _ = env.step([0, 0, 0, 0, 0, 0, -1])
    first = {k: 0 for k, g in g1.items() if holds(g)}; new = {k: 0 for k, g in g2.items() if holds(g)}; pair = lambda: (obs['agentview_image'].copy(), obs['robot0_eye_in_hand_image'].copy()); img = {0: pair()}; path = [obs['robot0_eef_pos'].copy()]; q = []; calls = 0; end = False; E = None; aim = {**g1, **g2}.get(j['goal'])
    for tick in range(1, MAX+1):
        if not q: c = predict(pair(), j['text']); E = c if E is None else E; q = [to_env(x) for x in c]; calls += 1
        obs, _, _, _ = env.step(q.pop(0).tolist())
        for D, H in ((g1, first), (g2, new)):
            for k, g in D.items():
                if k not in H and holds(g): H[k] = tick
        if tick in MOMENTS: img[tick] = pair()
        if tick % 8 == 0: path.append(obs['robot0_eef_pos'].copy())
        end = holds(aim) if j['end'] == 'goal' else any(v > 0 for v in first.values())
        if end: break
    r = dict(j, ended=bool(end), ticks=tick, goal_first_tick={str(k): v for k, v in sorted(first.items())}, new_goal_first_tick={str(k): v for k, v in sorted(new.items())}, calls=calls, first_chunk=np.asarray(E, float).tolist(), hand_path=np.round(path, 4).tolist(), seconds=round(time.time()-e0, 2)); return r, img
if a.check:         # the first episode of each task must be the one of the gate test; the same input must give the same episode after other episodes and in a new environment
    old = {tuple(map(int, r['key'].split(':'))): r for r in map(json.loads, open(ROOT/'reports/minivla_gate_20261222/episodes.jsonl', encoding='utf-8'))}; bad = 0; same = lambda u, v: all(u[k] == v[k] for k in ('ticks', 'ended', 'goal_first_tick', 'first_chunk', 'hand_path'))
    for e in a.tasks:
        J = lambda s, x=None: dict(part='check', key='', id=None, text=x or tasks[e]['text'], env=e, state=s, end='goal', goal=e); env, I = make(e); a1 = episode(env, I, J(0))[0]; b1 = episode(env, I, J(1))[0]; episode(env, I, J(2, 'do something')); a2 = episode(env, I, J(0))[0]; env.close(); env, I = make(e); b2 = episode(env, I, J(1))[0]; env.close(); o = old[8, e, 0]
        r = ((a1['ended'], a1['ticks']) == (o['success'], o['ticks']), same(a1, a2), same(b1, b2)); bad += 3-sum(r); print('CHECK 任务 %d：和门槛测试的第一个回合相同 %s（%d 步）；再跑一次相同 %s；换一个新环境相同 %s（%d 步，门槛测试 %d 步）' % (e, r[0], a1['ticks'], r[1], r[2], b1['ticks'], old[8, e, 1]['ticks']), flush=True)
    print('CHECK_DONE 不同的有 %d 个' % bad, flush=True); sys.exit(bool(bad))
ck = dict(checkpoint=CKPT.name, bytes=CKPT.stat().st_size, max_steps=MAX, wait=WAIT, steps=STEPS, sentences=ev.sha(ROOT/'reports/minivla_sentences_20261226/sentences_v3.json'), requests=ev.sha(ROOT/'reports/minivla_requests_20261226/requests.json')); sf = out/'settings.json'
if sf.exists() and json.loads(sf.read_text(encoding='utf-8')) != ck: raise SystemExit('设置和已有结果不同，不混在一起')
sf.write_text(json.dumps(ck, indent=1), encoding='utf-8'); ev.keep_awake(True); t0 = time.time(); n = 0; last = 0; left = sum(len(L) for L, _ in todo.values())
try:
    for p, (L, _) in todo.items():
        env = None; now_env = None
        for j in L:
            if j['env'] != now_env:
                if env: env.close()
                env, I = make(j['env']); now_env = j['env']
            r, img = episode(env, I, j)
            if p == 'orig' or p in 'ABC' and not r['ended']:
                f = out/'images'/p/(j['key'].replace(':', '_')+'.npz'); f.parent.mkdir(parents=True, exist_ok=True); tmp = f.with_name('tmp.npz'); np.savez_compressed(tmp, moments=sorted(img), agent=np.stack([img[k][0] for k in sorted(img)]), wrist=np.stack([img[k][1] for k in sorted(img)])); os.replace(tmp, f)
            with (out/(p+'.jsonl')).open('a', encoding='utf-8') as h: h.write(json.dumps(r, allow_nan=False)+'\n'); h.flush(); os.fsync(h.fileno())
            n += 1; now = time.time()
            if now-last > 60 or n == left: last = now; print('%s  部分 %s，已完成 %d/%d  每回合 %.1f 秒  预计还要 %.1f 小时' % (time.strftime('%m-%d %H:%M'), p, n, left, (now-t0)/n, (now-t0)/n*(left-n)/3600), flush=True)
        if env: env.close()
        print('PART_DONE %s' % p, flush=True)
    print('ALL_DONE', flush=True)
except KeyboardInterrupt: print('\n已停止，进度已保存。重新运行同一条命令就接着跑。'); sys.exit(130)
finally: ev.keep_awake(False)

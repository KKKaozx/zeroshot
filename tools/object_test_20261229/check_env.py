"""Checks the goals in the simulator without the model and without rendering: nothing requested is true at the start, and an object put on top of the cabinet is recognised (and only this object)."""
import os, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent)); import design as d
base = d.BASE; cfg = d.R/'training_cache/tmp/object_test_check_config'; cfg.mkdir(parents=True, exist_ok=True)
(cfg/'config.yaml').write_text('\n'.join('%s: %s' % (k, v.as_posix()) for k, v in dict(benchmark_root=base, bddl_files=base/'bddl_files', init_states=base/'init_files', assets=base/'assets', datasets=cfg).items()), encoding='utf-8')
os.environ.update(LIBERO_CONFIG_PATH=str(cfg), TMP=str(d.R/'training_cache/tmp'), TEMP=str(d.R/'training_cache/tmp')); sys.path.insert(0, str(d.R/'training_cache/libero_author_8f1084e'))
import numpy as np, torch
from libero.libero.envs.env_wrapper import ControlEnv
import libero.libero.envs.bddl_utils as BU
bad = 0
for s in ([int(x) for x in sys.argv[1:]] or d.SCENES):
    f = base/'bddl_files/libero_90'/(d.TASKS[s][0]+'.bddl'); env = ControlEnv(bddl_file_name=str(f), has_renderer=False, has_offscreen_renderer=False, use_camera_obs=False, ignore_done=True, horizon=1000); env.seed(0); env.reset(); inner = env.env
    I = [np.asarray(torch.load(base/'init_files/libero_90'/(t+'.pruned_init'), weights_only=False)) for t in d.TASKS[s]]; goal = {t: BU.robosuite_parse_problem(str(base/'bddl_files/libero_90'/(t+'.bddl')))['goal_state'] for t in d.TASKS[s]}
    holds = lambda g: all(inner._eval_predicate(x) for x in g); top = {o: ['on', o, d.PLACE[s]] for o in d.MOVE[s]}; asks = {tuple(q['ask']) for q in d.S if q['s'] == s}; start = []; rec = {}
    for k in range(30, 35):
        env.reset(); inner.sim.set_state_from_flattened(I[0][k]); inner.sim.forward()
        for _ in range(10): inner.step(np.array([0, 0, 0, 0, 0, 0, -1.]))
        start += [str(x) for x in [*asks, *map(tuple, top.values())] if inner._eval_predicate(list(x))]+[t for t, g in goal.items() if holds(g)]
    site = inner.sim.model.site_name2id(d.PLACE[s])
    for o in top:       # drop the object above the middle of the cabinet top and let it settle
        env.reset(); inner.sim.set_state_from_flattened(I[0][30]); inner.sim.forward(); P = inner.sim.data.site_xpos[site].copy(); j = inner.objects_dict[o].joints[-1]; q = inner.sim.data.get_joint_qpos(j).copy(); q[:3] = P+[0, 0, .06]; inner.sim.data.set_joint_qpos(j, q); inner.sim.data.set_joint_qvel(j, np.zeros(6)); inner.sim.forward(); seen = set()
        for _ in range(40):
            inner.step(np.array([0, 0, 0, 0, 0, 0, -1.])); seen |= {x for x, g in top.items() if inner._eval_predicate(g)}
        rec[o] = sorted(seen)
    ok = all(v == [k] for k, v in rec.items()) and min(len(i) for i in I) >= 40; bad += not ok or bool(start); print('K%d' % s, 'OK ' if ok and not start else 'BAD', 'states', sorted({len(i) for i in I}), '| true at the start:', sorted(set(start)) or 'nothing', '| on top recognised:', rec, flush=True); env.close()
print('ENV CHECK', 'ALL OK' if not bad else '%d BAD' % bad); sys.exit(bool(bad))

"""Candidate requests that no training instruction of the scene asks for: is the goal false at the start, and does it hold (and stay) when the object is put there / the drawer is moved? Physics only, no policy. Usage: script <scene>"""
import sys, os, json, numpy as np; from pathlib import Path
R = Path(__file__).resolve().parents[1]; SC = sys.argv[1]; lib = R/'training_cache/libero_author_8f1084e'; base = lib/'libero/libero'; cfg = R/'reports/minivla_requests_20261226/_cfg'/SC; cfg.mkdir(parents=True, exist_ok=True)
(cfg/'config.yaml').write_text('\n'.join('%s: %s' % (k, v.as_posix()) for k, v in dict(benchmark_root=base, bddl_files=base/'bddl_files', init_states=base/'init_files', assets=base/'assets', datasets=cfg).items()), encoding='utf-8'); os.environ.update(LIBERO_CONFIG_PATH=str(cfg), MUJOCO_GL='glfw'); sys.path.insert(0, str(lib))
import torch; from libero.libero.envs import OffScreenRenderEnv; import libero.libero.envs.bddl_utils as BU
C = {'KITCHEN_SCENE2': [('put the black bowl at the front on top of the cabinet', 'on akita_black_bowl_1 wooden_cabinet_1_top_side'), ('put the black bowl at the back on top of the cabinet', 'on akita_black_bowl_3 wooden_cabinet_1_top_side'), ('open the middle drawer of the cabinet', 'open wooden_cabinet_1_middle_region'), ('open the bottom drawer of the cabinet', 'open wooden_cabinet_1_bottom_region')],
 'KITCHEN_SCENE4': [('put the wine bottle on top of the cabinet', 'on wine_bottle_1 white_cabinet_1_top_side'), ('put the black bowl on the wine rack', 'on akita_black_bowl_1 wine_rack_1_top_region'), ('open the middle drawer of the cabinet', 'open white_cabinet_1_middle_region')],
 'KITCHEN_SCENE5': [('put the ketchup on the plate', 'on ketchup_1 plate_1'), ('put the ketchup on top of the cabinet', 'on ketchup_1 white_cabinet_1_top_side'), ('open the bottom drawer of the cabinet', 'open white_cabinet_1_bottom_region'), ('put the plate on top of the cabinet', 'on plate_1 white_cabinet_1_top_side')],
 'KITCHEN_SCENE9': [('put the white bowl on the cabinet shelf', 'in white_bowl_1 wooden_two_layer_shelf_1_top_region'), ('put the white bowl under the cabinet shelf', 'in white_bowl_1 wooden_two_layer_shelf_1_bottom_region'), ('put the white bowl on the stove', 'on white_bowl_1 flat_stove_1_cook_region'), ('put the white bowl in the frying pan', 'on white_bowl_1 chefmate_8_frypan_1')],
 'LIVING_ROOM_SCENE2': [('pick up the cream cheese and put it in the basket', 'in cream_cheese_1 basket_1_contain_region'), ('pick up the ketchup and put it in the basket', 'in ketchup_1 basket_1_contain_region')],
 'LIVING_ROOM_SCENE3': [('put the butter on the cream cheese', 'on butter_1 cream_cheese_1'), ('put the cream cheese on the butter', 'on cream_cheese_1 butter_1')]}
F = sorted((base/'bddl_files/libero_90').glob(SC+'_*.bddl')); G = {f.stem[len(SC)+1:]: BU.robosuite_parse_problem(str(f))['goal_state'] for f in F}; out = []; start = {}
for hi, f in enumerate(F[:1]):
    done = []
    env = OffScreenRenderEnv(bddl_file_name=str(f), camera_heights=64, camera_widths=64, ignore_done=True, horizon=100000); I = env.env; init = np.asarray(torch.load(base/'init_files/libero_90'/(f.stem+'.pruned_init'), weights_only=False)); stay = np.array([0, 0, 0, 0, 0, 0, -1.])
    def fresh(s):
        (env.seed(0), env.reset()) if not done else None; done.append(1); env.set_init_state(init[s]); [env.step(stay) for _ in range(10)]
    fresh(0); start[f.stem] = [k for k, g in G.items() if all(I._eval_predicate(x) for x in g)]
    if hi: env.close(); continue
    for text, goal in C[SC]:
        g = goal.split(); r = dict(text=text, goal=g, trained_anywhere=any((SC2 := p.stem.split('_', 2 if 'KITCHEN' in p.stem or 'STUDY' in p.stem else 3)[-1].replace('_', ' ')) == text for p in (base/'bddl_files/libero_90').glob('*.bddl')), true_at_start=0, held=0, tries=0)
        for s in range(2):
            fresh(s); r['true_at_start'] += bool(I._eval_predicate(g)); r['tries'] += 1
            if g[0] == 'open':
                q = [j for j in I.get_object(g[1].rsplit('_', 2)[0]).joints if g[1].split('_')[-2] in j]; r['joints'] = q; lo, hi_ = I.sim.model.jnt_range[I.sim.model.joint_name2id(q[0])]; v = lo if abs(lo) > abs(hi_) else hi_; I.sim.data.set_joint_qpos(q[0], .95*v)
            else:
                name = g[1]; j = I.get_object(name).joints[-1]; q0 = I.sim.data.get_joint_qpos(j).copy(); T = g[2]; P = I.sim.data.get_site_xpos(T).copy() if T in I.sim.model.site_names else I.sim.data.body_xpos[I.obj_body_id[T]].copy(); best = False
                for dz in (.02, .06, .1, .16, .24):
                    fresh(s); q = q0.copy(); q[:3] = P+[0, 0, dz]; I.sim.data.set_joint_qpos(j, q); I.sim.data.set_joint_qvel(j, np.zeros(6)); I.sim.forward(); [env.step(stay) for _ in range(25)]
                    if I._eval_predicate(g): best = True; r['dz'] = dz; break
                r['held'] += best; continue
            I.sim.forward(); [env.step(stay) for _ in range(25)]; r['held'] += bool(I._eval_predicate(g))
        out.append(r); print(SC, json.dumps(r), flush=True)
    env.close()
print(SC, 'trained tasks already true at the start:', start); (R/('reports/minivla_requests_20261226/feasible_%s.json' % SC)).write_text(json.dumps(dict(requests=out, true_at_start=start), indent=1))

"""Checks of deployment/libero_phrase_test_v2. python this.py plan | same <task> | replay <task> | outputs"""
import sys, json, collections, hashlib
from pathlib import Path
R = Path(__file__).resolve().parents[1]; N = R/'deployment/libero_phrase_test_v2'; T10 = R/'deployment/libero_ten_seeds_eval_v1'; O = R/'reports/phrase_test_20261225'; M = R/'reports/libero_four_conditions_smoke_20261112/chunk_v2/straight'
sys.dont_write_bytecode = True; mode = sys.argv[1]
if mode == 'same':     # the verified ten-seed program in a second process: same original instruction, state 25, 40 steps
    import subprocess
    t = sys.argv[2]; P = O/('check_same_pkg2_%s' % t); code = '''import sys; sys.dont_write_bytecode = True; sys.path[:0] = [r"%s", r"%s", r"%s"]
import %s as ev
%s
sys.argv = ["x", "--runs-root", r"%s", "--output-root", r"%s", "--names", "libero_goal_none_s42", "--parallel", "1", "--tasks", "%s", "--smoke"]; ev.main()'''
    G = {r['task_id']: r for r in json.loads((N/'eval_texts.json').read_text(encoding='utf-8'))['tasks'] if r['suite'] == 'libero_goal'}; g = G[int(t)]
    a = 'ev.episode_plan = lambda s, k, m: [{"kind": "original", "text": x, "init_state": 25, "episode": x, "seed": ev.four.SEED_BASE+1000*(20+k)+25} for x in (0, 3)]\n_s = ev.summarize_run; ev.summarize_run = lambda *a: dict(original_rate=0, original_rate_states_0_24=0, paraphrase_rate=0, tasks_done=1)'
    # the "sentences" are the 240 old texts in the old order, so the text encoder sees the same batch; only two of them belong to the task
    b = '''_r = ev.four.read; T = _r(r"%s"); w = {k: i for i, k in enumerate(%r)}
Q = [dict(id=k, part="plain", version="v%%d" %% k, phrase="", task=%s if k in w else -1, carrier=0, text=(%r)[w[k]] if k in w else "", predicted=[], ids=a[:sum(m)]) for k, (a, m) in enumerate(zip(T["input_ids"], T["attention_mask"]))]
ev.four.read = lambda p: {"sentences": Q} if str(p).endswith("phrase_ids.json") else _r(p)''' % (N/'eval_texts.json', [g['text_rows'][k] for k in (0, 3)], t, [g['texts'][k] for k in (0, 3)])
    for d, mod, patch, out in ((T10, 'evaluate_ten_seeds', a, P/'old'), (N, 'evaluate_phrases', b, P/'new')): out.mkdir(parents=True, exist_ok=True); subprocess.run([sys.executable, '-X', 'utf8', '-c', code % (d, d/'code', d/'vendor', mod, patch, M, out, t)], check=True, stdout=subprocess.DEVNULL)
    x, y = ([e for e in json.loads((P/w/'libero_goal_none_s42'/('task_%s.json' % t)).read_text(encoding='utf-8'))['episodes']] for w in ('old', 'new'))
    for e, f in zip(x, y): print('task', t, repr(f['instruction']), 'seed equal', e['seed'] == f['seed'], '| old path %.9f new path %.9f' % (e['eef_path'], f['eef_path']), '| identical', all(e[k] == f[k] for k in ('eef_path', 'eef_displacement', 'ticks', 'calls', 'success', 'first_tick', 'true_at_end', 'gripper_switches')))
    sys.exit()
sys.path[:0] = [str(N), str(N/'code'), str(N/'vendor')]
if mode == 'plan':
    import evaluate_phrases as ev
    S = json.loads((N/'phrase_ids.json').read_text(encoding='utf-8'))['sentences']; F = json.loads((O/'sentences_v2.json').read_text(encoding='utf-8')); A = [dict(e, task=t) for t in range(10) for e in ev.episode_plan('libero_goal', t, False, S)]
    print('episodes', len(A), '| sentences', len({e['sentence'] for e in A}), '| states', sorted({e['init_state'] for e in A})); assert len(A) == 2535
    f = {q['id']: q for q in F}; assert all(f[e['sentence']]['text'] == e['instruction'] and f[e['sentence']]['task'] == e['task'] and f[e['sentence']]['predicted'] == e['predicted'] for e in A)
    c = collections.Counter((e['part'], e['phrase'], e['version']) for e in A); [print('  ', *k, v) for k, v in sorted(c.items())]
    pair = collections.defaultdict(set)
    for e in A:
        if e['version'] in ('owned', 'control'): pair[e['phrase'], e['part'], e['task'], e['carrier'], e['init_state'], e['seed']].add(e['version'])
    print('pairs with the same state and seed', sum(v == {'owned', 'control'} for v in pair.values()), 'of', sum('owned' in v for v in pair.values()))
elif mode == 'replay':
    import os, h5py, numpy as np, torch, evaluate_phrases as ev, native_data
    t = int(sys.argv[2]); OUT = O/('check_replay_pkg2_%d' % t); row = {r['task_id']: r for r in ev.four.read(N/'eval_texts.json')['tasks'] if r['suite'] == 'libero_goal'}[t]
    with h5py.File('F:/LIBERO/libero_goal/%s_demo.hdf5' % row['task'], 'r') as h: act, st0 = h['data/demo_0/actions'][()], h['data/demo_0/states'][0]
    call = [0]; plan0 = ev.episode_plan; ev.episode_plan = lambda *a: plan0(*a)[:1]; ev.four.sample_with_noise = lambda m, c, n: torch.zeros(len(c), 16, 7)
    def decode(x, norm):
        k = call[0]*4; call[0] += 1; a = act[k:k+16]; return np.concatenate((a, np.tile([0, 0, 0, 0, 0, 0, act[-1, 6]], (16-len(a), 1)))).astype(np.float32)[None]
    native_data.decode_actions = decode; b = R/'training_cache/libero_author_8f1084e/libero/libero'; sys.path.insert(0, str(b.parents[1])); cfg = OUT/'_libero_config/libero_goal_none_s42'; cfg.mkdir(parents=True, exist_ok=True); os.environ['LIBERO_CONFIG_PATH'] = str(cfg); os.environ.setdefault('MUJOCO_GL', 'glfw')
    (cfg/'config.yaml').write_text('\n'.join('%s: %s' % (k, v.as_posix()) for k, v in dict(benchmark_root=b, bddl_files=b/'bddl_files', init_states=b/'init_files', assets=b/'assets', datasets=cfg).items()))
    from libero.libero.envs import OffScreenRenderEnv
    old = OffScreenRenderEnv.set_init_state; OffScreenRenderEnv.set_init_state = lambda self, s: old(self, st0)
    sys.argv = ['x', '--runs-root', str(M), '--output-root', str(OUT), '--names', 'libero_goal_none_s42', '--parallel', '1', '--tasks', str(t)]; ev.main()
    d = json.loads((OUT/'libero_goal_none_s42'/('task_%d.json' % t)).read_text(encoding='utf-8')); e = d['episodes'][0]; print('REPLAY', t, row['task'], '| success', e['success'], 'ticks', e['ticks'], 'of demo', len(act), '| first_tick', e['first_tick'], '| moved', e['first_moved_tick'], '| mismatches', d['goal_check_mismatches'])
elif mode == 'outputs':   # adapter products of the smoke against sentences encoded here one at a time, without padding, from the frozen sentence file
    import os, numpy as np, torch; os.environ.update(HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1')
    import evaluate_four_conditions as four; from native_policy import NativeActionPolicy; from native_data import prepare_pixels; from frozen_encoders import check_assets, restore_text; from frozen_visual_backbone import FrozenDinoVision, dino_config; from transformers import CLIPTextModel, CLIPTextConfig, CLIPTokenizer
    z = four.read(N/'protocol.json'); w = check_assets(Path(z['local_dino_assets']), Path(z['local_clip_assets']), z['text_binding']); c = CLIPTextConfig.from_dict(four.read(N/'text_config.json')); c._attn_implementation = 'eager'; tok = CLIPTokenizer.from_pretrained(z['local_clip_assets'], local_files_only=True)
    tx = restore_text(CLIPTextModel(c), w).cuda().eval(); vis = FrozenDinoVision(dino_config(Path(z['local_dino_assets']))).cuda().eval(); S = O/'smoke_pkg2'; a = np.load(S/'libero_goal_paraphrase_s42/outputs_3.npz'); f = np.load(S/'_frames/scene_3_smoke.npz')
    p = torch.load(M/'libero_goal_paraphrase_s42/policy_final.pt', map_location='cpu', weights_only=False); m = NativeActionPolicy(p['model_config']); m.load_state_dict(p['state']); m = m.cuda().eval(); F = {q['id']: q for q in json.loads((O/'sentences_v2.json').read_text(encoding='utf-8'))}
    texts = [r['texts'][0] for r in sorted((r for r in four.read(N/'eval_texts.json')['tasks'] if r['suite'] == 'libero_goal'), key=lambda r: r['task_id'])]+[F[int(k)]['text'] for k in a['sentence']]
    with torch.no_grad():
        v = vis(pixel_values=prepare_pixels(f['images'][1:2]).cuda()).last_hidden_state.half().float(); X = []
        for t in texts: i = torch.tensor([tok(t)['input_ids']]).cuda(); X.append(m.adapter(v, tx(input_ids=i).last_hidden_state.float(), torch.ones_like(i))[0].double())
        X = torch.stack(X); g = (X@X.T).cpu().numpy(); b = a['gram'][1]
    near = lambda G: [int(np.argmin([G[i, i]-2*G[i, j]+G[j, j] for j in range(len(G))])) for i in range(len(G))]
    d2 = lambda G: np.sqrt(np.maximum(np.diag(G)[:, None]-2*G+np.diag(G), 0)); print('sentences', len(a['sentence']), 'shapes', a['gram'].shape, a['chunk'].shape, '| relative difference of the products %.1e' % (abs(g-b).max()/abs(g).max()), '| distances: max difference %.1e, smallest distance between two sentences %.1e' % (abs(d2(g)-d2(b)).max(), d2(g)[np.triu_indices(len(g), 1)].min()))

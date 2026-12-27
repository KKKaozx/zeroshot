"""Checks of deployment/libero_clause_test_v1. python this.py plan | same <task> | outputs"""
import sys, json, collections, subprocess
from pathlib import Path
R = Path(__file__).resolve().parents[1]; N = R/'deployment/libero_clause_test_v1'; V2 = R/'deployment/libero_phrase_test_v2'; O = R/'reports/clause_test_20261227'; M = R/'reports/libero_four_conditions_smoke_20261112/chunk_v2/straight'
sys.dont_write_bytecode = True; mode = sys.argv[1]
if mode == 'same':     # the finished phrase-test program and the new one, each in its own process: two old sentences, state 25, 40 steps
    t = sys.argv[2]; P = O/('check_same_%s' % t)
    code = '''import sys; sys.dont_write_bytecode = True; sys.path[:0] = [r"%s", r"%s", r"%s"]
import %s as ev
_r = ev.four.read; Q = [q for q in _r(r"%s")["sentences"] if q["part"] == "A place phrase" and q["version"] in ("owned", "control") and q["carrier"] == 0]
ev.four.read = lambda p: {"sentences": Q} if str(p).endswith("_ids.json") else _r(p)
sys.argv = ["x", "--runs-root", r"%s", "--output-root", r"%s", "--names", "libero_goal_none_s42", "--parallel", "1", "--tasks", "%s", "--smoke"]; ev.main()'''
    for d, mod, w in ((V2, 'evaluate_phrases', 'old'), (N, 'evaluate_clause', 'new')): (P/w).mkdir(parents=True); subprocess.run([sys.executable, '-X', 'utf8', '-c', code % (d, d/'code', d/'vendor', mod, V2/'phrase_ids.json', M, P/w, t)], check=True, stdout=subprocess.DEVNULL)
    x, y = (json.loads((P/w/'libero_goal_none_s42'/('task_%s.json' % t)).read_text(encoding='utf-8'))['episodes'] for w in ('old', 'new')); assert len(x) == len(y) == 2
    for e, f in zip(x, y): print('task', t, repr(f['instruction']), '| old path %.9f new path %.9f' % (e['eef_path'], f['eef_path']), '| identical', e == f)
    sys.exit()
sys.path[:0] = [str(N), str(N/'code'), str(N/'vendor')]
import evaluate_clause as ev
F = {q['id']: q for q in json.loads((O/'sentences.json').read_text(encoding='utf-8'))}
if mode == 'plan':
    S = json.loads((N/'clause_ids.json').read_text(encoding='utf-8'))['sentences']; A = [dict(e, task=t) for t in range(10) for e in ev.episode_plan('libero_goal', t, False, S)]
    print('episodes', len(A), '| sentences', len({e['sentence'] for e in A}), '| states', sorted({e['init_state'] for e in A}), '| tasks', collections.Counter(e['task'] for e in A)); assert len(A) == 900 and {e['task'] for e in A} == set(ev.RUN_TASKS)
    assert all(F[e['sentence']]['text'] == e['instruction'] and F[e['sentence']]['task'] == e['task'] and F[e['sentence']]['predicted'] == e['predicted'] and F[e['sentence']]['order'] == e['part'] and F[e['sentence']]['version'] == e['version'] for e in A)
    g = collections.defaultdict(list); [g[e['task'], e['carrier'], e['part'], e['init_state']].append((e['version'], e['seed'])) for e in A]; print('triples with the same state and seed', sum(len({x[1] for x in v}) == 1 and sorted(x[0] for x in v) == ['clause', 'command', 'control'] for v in g.values()), 'of', len(g))
    old = {(t, e['init_state'], e['seed']) for t in (3, 4, 7) for e in json.loads((R/('reports/phrase_test_own_20261227/libero_goal_none_s42/task_%d.json' % t)).read_text(encoding='utf-8'))['episodes'] if e['part'][0] == 'A'}; print('same states and seeds as the "on top of" part of the phrase test:', old == {(e['task'], e['init_state'], e['seed']) for e in A})
elif mode == 'outputs':   # smoke files: sentences and settings; adapter products against sentences encoded here one at a time, without padding, from the frozen sentence file
    import os, numpy as np, torch; os.environ.update(HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1')
    import evaluate_four_conditions as four; from native_policy import NativeActionPolicy; from native_data import prepare_pixels; from frozen_encoders import check_assets, restore_text; from frozen_visual_backbone import FrozenDinoVision, dino_config; from transformers import CLIPTextModel, CLIPTextConfig, CLIPTokenizer
    S = O/'smoke'; r = 'libero_goal_paraphrase_s42'; J = json.loads((S/r/'task_3.json').read_text(encoding='utf-8')); print('episodes', len(J['episodes']), 'mismatches', J['goal_check_mismatches'], 'frame', J['max_frame_diff'], [(e['part'], e['version'], F[e['sentence']]['text'] == e['instruction']) for e in J['episodes']])
    z = four.read(N/'protocol.json'); w = check_assets(Path(z['local_dino_assets']), Path(z['local_clip_assets']), z['text_binding']); c = CLIPTextConfig.from_dict(four.read(N/'text_config.json')); c._attn_implementation = 'eager'; tok = CLIPTokenizer.from_pretrained(z['local_clip_assets'], local_files_only=True)
    tx = restore_text(CLIPTextModel(c), w).cuda().eval(); vis = FrozenDinoVision(dino_config(Path(z['local_dino_assets']))).cuda().eval(); a = np.load(S/r/'outputs_3.npz'); f = np.load(S/'_frames/scene_3_smoke.npz')
    p = torch.load(M/r/'policy_final.pt', map_location='cpu', weights_only=False); m = NativeActionPolicy(p['model_config']); m.load_state_dict(p['state']); m = m.cuda().eval()
    texts = [q['texts'][0] for q in sorted((q for q in four.read(N/'eval_texts.json')['tasks'] if q['suite'] == 'libero_goal'), key=lambda q: q['task_id'])]+[F[int(k)]['text'] for k in a['sentence']]
    with torch.no_grad():
        v = vis(pixel_values=prepare_pixels(f['images'][1:2]).cuda()).last_hidden_state.half().float(); X = []
        for t in texts: i = torch.tensor([tok(t)['input_ids']]).cuda(); X.append(m.adapter(v, tx(input_ids=i).last_hidden_state.float(), torch.ones_like(i))[0].double())
        X = torch.stack(X); g = (X@X.T).cpu().numpy(); b = a['gram'][1]
    print('sentences', len(a['sentence']), '| relative difference of the products %.1e' % (abs(g-b).max()/abs(g).max()))

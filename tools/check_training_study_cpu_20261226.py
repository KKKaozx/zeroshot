"""CPU: 4 updates of the old script's 'none'/'paraphrase' and of the new script on the same tiny data; weights must be identical where the study says so. Usage: script old|new cond [cond2]. Everything 'cuda' is sent to the CPU; image features are random (frozen encoder, identical for both)."""
import sys, os, json, hashlib, types, numpy as np, torch; from pathlib import Path; from torch.overrides import TorchFunctionMode
R = Path(__file__).resolve().parents[1]; which, conds = sys.argv[1], sys.argv[2:]; H = R/('deployment/libero_ten_seeds_v1' if which == 'old' else 'deployment/libero_training_study_v1'); sys.path[:0] = [str(H), str(H/'code'), str(H/'vendor')]
class C(TorchFunctionMode):
    def __torch_function__(s, f, t, a=(), k=None):
        k = dict(k or {}); k.update({'device': 'cpu'} if str(k.get('device')) == 'cuda' else {}); return f(*a, **k)
torch.Tensor.cuda = lambda s, *a, **k: s; torch.nn.Module.cuda = lambda s, *a, **k: s
for f in ('manual_seed_all', 'empty_cache', 'reset_peak_memory_stats'): setattr(torch.cuda, f, lambda *a: None)
torch.cuda.memory_reserved = torch.cuda.max_memory_reserved = lambda *a: 0
M = __import__('train_four_conditions' if which == 'old' else 'train_study'); src = Path(M.__file__).read_text(encoding='utf-8')
g = np.random.default_rng(1); real = np.load
def small(p, **k):                       # 12 frames per task of the real file, without unpacking the images
    z = real(p, **k)
    if 'inputs_libero_goal' not in str(p): return z
    t = z['task_id']; keep = np.concatenate([np.flatnonzero(t == q)[::60][:40] for q in range(10)]); d = {q: (z[q] if q.startswith('text_') else z[q][keep]) for q in z.files if q != 'images'}; d['images'] = np.zeros((len(keep), 1), np.uint8)
    class Z(dict):
        files = property(list)
        def __enter__(s): return s
        def __exit__(s, *a): return False
    return Z(d)
src = src.replace('updates, resume_every = 60, 30', 'updates, resume_every = 4, 30').replace("a = {k: (v[keep] if not k.startswith('text_') else v) for k, v in a.items()}", 'pass'); assert 'updates, resume_every = 4, 30' in src
code = compile(src, M.__file__, 'exec'); exec(code, M.__dict__); np.load = small
from frozen_encoders import check_assets; p = M.read(H/'protocol.json'); dino, clip = Path(p['local_dino_assets']), Path(p['local_clip_assets']); rec = M.read(H/'inputs_receipt.json')
M.admit = lambda root, run, smoke: ({'passed': True, 'dino_assets': str(dino), 'clip_assets': str(clip)}, check_assets(dino, clip, rec))
import frozen_visual_backbone as B; B.FrozenDinoVision = lambda c: torch.nn.Identity(); B.dino_config = lambda c: None
M.encode_bank = lambda im, v, log: torch.randn((len(im), 257, 1024), generator=torch.Generator().manual_seed(3)).half()
runs = M.read(H/'runs.json')['runs']; out = R/'reports/training_study_20261226/cpu_check'/(which+'_'+conds[0]+os.environ['TAG']); extra = [dict(index=len(runs)+i, suite='libero_goal', condition=c, seed=45, name='chk_'+c) for i, c in enumerate(conds)]
rd = M.read
def read(q):
    if Path(q).name == 'runs.json': return {'runs': runs+extra}
    v = rd(q)
    if Path(q).name == 'wording_texts.json' and os.environ.get('OLD_SENTENCES'):   # same sentences as the old paraphrase condition -> must give the same weights
        T = rd(H/'tasks_libero_goal.json'); z = real(R/'deployment/libero_ten_seeds_v1/inputs_libero_goal.npz'); pick = [t['original_text'] for t in T['tasks']]+[k for t in T['tasks'] for k in t['paraphrase_texts']]
        v = dict(v, texts=[T['texts'][k] for k in pick], input_ids=z['text_input_ids'][pick].tolist(), attention_mask=z['text_attention_mask'][pick].tolist(), sets={c: [[t]+list(range(10+5*t, 15+5*t)) for t in range(10)] for c in v['sets']})
    return v
M.read = read
with C(): sys.argv = ['x', '--root', str(R), '--runs', *[str(e['index']) for e in extra], '--output-root', str(out), '--smoke']; M.main()
for c in conds:
    q = torch.load(out/('chk_'+c)/'policy_final.pt', map_location='cpu', weights_only=False); h = hashlib.sha256()
    for k in sorted(q['state']): h.update(q['state'][k].numpy().tobytes())
    h2 = hashlib.sha256(q['language'].numpy().tobytes()).hexdigest()[:12]; print('RESULT', which, c, h.hexdigest()[:16], 'language', h2, tuple(q['language'].shape), 'sentences', (q.get('training_sentences') or [[]]*10)[3][:3], q.get('sampling_weights'))

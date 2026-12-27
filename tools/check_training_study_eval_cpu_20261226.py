"""Runs an evaluator on the CPU (GPU busy) with one of the tiny test policies. Usage: script <package> <script.py> <TICKS> <force|-> evaluator args..."""
import sys, os; from pathlib import Path; import torch; from torch.overrides import TorchFunctionMode
R = Path(__file__).resolve().parents[1]; pkg, name, ticks, force = sys.argv[1:5]; H = R/'deployment'/pkg; torch.set_num_threads(3); sys.path[:0] = [str(H), str(H/'code'), str(H/'vendor')]
class C(TorchFunctionMode):
    def __torch_function__(s, f, t, a=(), k=None):
        k = dict(k or {}); k.update({'device': 'cpu'} if str(k.get('device')) == 'cuda' else {}); return f(*a, **k)
torch.Tensor.cuda = lambda s, *a, **k: s; torch.nn.Module.cuda = lambda s, *a, **k: s; torch.cuda.is_available = lambda: True; torch.cuda.empty_cache = lambda: None
src = (H/name).read_text(encoding='utf-8'); a = 'max_ticks = 40 if args.smoke'; assert a in src; src = src.replace(a, 'max_ticks = %s if args.smoke' % ticks)
if force == 'force':
    b = "s['success'] = bool(s['env'].check_success())"; assert b in src; src = src.replace(b, "s['success'] = s['ticks'] == 8")
sys.argv = [name]+sys.argv[5:]; g = {'__name__': '__main__', '__file__': str(H/name)}
if os.environ.get('FAST'): import evaluate_four_conditions as four; four.sample_with_noise = lambda m, c, z: z[:, 0].clamp(-1, 1)   # stopping rules and records only
with C(): exec(compile(src, str(H/name), 'exec'), g)

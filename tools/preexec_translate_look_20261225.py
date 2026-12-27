"""Development look 3 (saved answers, not a test): what if the sentence is simply mapped to a training instruction, by TF-IDF or by Qwen2.5-7B (saved answers of the ambiguity labelling)?"""
import json, numpy as np
from pathlib import Path
R = Path(__file__).resolve().parents[1]; P = R/'deployment/vla_adapter_para_v1'; d = json.loads((P/'ambiguous_llm.json').read_text(encoding='utf-8')); print(type(d).__name__, list(d)[:6] if isinstance(d, dict) else d[:1]); rows = d.get('rows', d.get('labels', d.get('sentences', d))) if isinstance(d, dict) else d
print(str(rows[0] if isinstance(rows, list) else list(rows.items())[0])[:400]); np.random.seed(0)
z = np.load(R/'reports/preexec_look_20261225.npz'); C = np.load(R/'reports/default_explanation_20261223/para_chunks.npz'); S = np.load(R/'reports/para_prediction_20261222/sims.npz'); ix = {k: i for i, k in enumerate(S['key'])}; I = [ix[k] for k in C['key']]; T = C['task']; text = S['text'][I]
orig = [o['text'].lower() for o in json.loads((P/'para_texts.json').read_text(encoding='utf-8'))['originals']]
if isinstance(rows, list): M = {(r.get('task_id', r.get('task')), r['text']): r for r in rows}; g = lambda t, x: M.get((t, ' '.join(x.lower().split())))
else: g = lambda t, x: rows.get('%d|%s' % (t, x))
L = [g(int(t), str(x)) for t, x in zip(T, text)]; print('matched', sum(l is not None for l in L), 'of', len(L))
def ids(l):
    v = l.get('tasks', l.get('llm')); return [orig.index(q.lower()) if isinstance(q, str) else int(q) for q in v]
V = [ids(l) for l in L]; one = np.array([len(v) == 1 for v in V]); right = np.array([v == [t] for v, t in zip(V, T)]); inc = np.array([t in v for v, t in zip(V, T)])
print('Qwen: exactly one task %.0f%%, that task is right %.0f%% of all, wrong %.1f%% of all; none or several %.0f%%' % (100*one.mean(), 100*right.mean(), 100*(one & ~right).mean(), 100*(~one).mean()))
A = S['A'][I]; tf = (A[:, 0]+1e-6*A[:, 2]).argmax(1); print('TF-IDF: right %.0f%%, wrong %.0f%%' % (100*(tf == T).mean(), 100*(tf != T).mean()))
Y = z['Y']; W = Y == 1
for n, m in (('Qwen names exactly one task', one), ('Qwen names none or several', ~one)): print(n, '| the policy with the original sentence: success %.0f%%, another task %.0f%%, nothing %.0f%%' % tuple(100*(Y[m] == i).mean() for i in range(3)))
print('other-task episodes where Qwen names the right task alone: %.0f%%' % (100*np.repeat(right[:, None], 5, 1)[W].mean()))

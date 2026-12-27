"""Development look at saved, already analysed VLA-Adapter data (LIBERO-Para, 3,888 sentences x 5 states). Signals use ONLY what is known before acting:
the sentence, the first image, the ten training instructions. The intended task is used only to score. Not a test."""
import json, re, numpy as np
from pathlib import Path
from scipy.stats import rankdata
R = Path(__file__).resolve().parents[1]; S = np.load(R/'reports/para_prediction_20261222/sims.npz'); C = np.load(R/'reports/default_explanation_20261223/para_chunks.npz'); Z = np.load(R/'reports/default_explanation_20261223/empty_chunks.npz')
ix = {k: i for i, k in enumerate(S['key'])}; k = C['key']; I = np.array([ix[x] for x in k]); task = C['task']; n = len(k); assert (S['task'][I] == task).all()
F = R/'reports/formal_vla_para_20261220'; out = {}
for s in range(5):
    for t in range(10):
        for l in (F/('state%d_task%d.jsonl' % (s, t))).open(encoding='utf-8'):
            r = json.loads(l); g = [int(q) for q, v in r['goal_first_tick'].items() if v is not None and v > 0]; out[r['ids'][0], s] = 0 if r['success'] else 1 if any(q != t for q in g) else 2
Y = np.array([[out[x, s] for s in range(5)] for x in k]); print('episodes: success %.1f%%, another task %.1f%%, nothing %.1f%%' % tuple(100*(Y == i).mean() for i in range(3)))
A, B, E = S['A'][I], S['B'][I][:, -1], S['E'][I]; rep = lambda x: np.repeat(x[:, None], 5, 1); top = lambda x: np.sort(x, -1)[..., -1]; gap = lambda x: np.sort(x, -1)[..., -1]-np.sort(x, -1)[..., -2]
tB, tA, aE = rep(B.argmax(1)), rep((A[:, 0]+1e-6*A[:, 2]).argmax(1)), E.argmax(2); own = rep(task); wrong = Y == 1
print('first chunk points to the own task: success %.2f, another %.2f, nothing %.2f | nearest text (TF-IDF / own language representation) is the own task: %.2f / %.2f' % (*[(aE == own)[Y == i].mean() for i in range(3)], (tA == own).mean(), (tB == own).mean()))
c0 = E.shape; pick = lambda M, t: np.take_along_axis(M, t[..., None], -1)[..., 0]
sig = {'unfamiliar words (TF-IDF, unknown words counted)': rep(-top(A[:, 1])), 'unfamiliar letters (trigram)': rep(-top(A[:, 2])), 'unfamiliar for the model (B)': rep(-top(B)), 'text undecided (B gap)': rep(-gap(B)), 'first chunk far from all ten (E)': -top(E), 'first chunk undecided (E gap)': -gap(E),
       'text and first chunk disagree (TF-IDF, yes/no)': (aE != tA).astype(float), 'text and first chunk disagree (B, yes/no)': (aE != tB).astype(float), 'how much they disagree (TF-IDF)': top(E)-pick(E, tA), 'how much they disagree (B)': top(E)-pick(E, tB)}
e = Z['E'].reshape(len(Z['E']), 3, 56)[C['frame'], 0]; sig['little change against the empty instruction (gate)'] = -np.linalg.norm(C['E'].reshape(n, 5, 56)-e, axis=-1)
def auc(x, y): r = rankdata(x); p = y.sum(); q = (~y).sum(); return (r[y].sum()-p*(p+1)/2)/(p*q)
z = lambda x: (rankdata(x)/x.size).reshape(x.shape)
sig['sum of ranks: B unfamiliar + disagree(B)'] = z(sig['unfamiliar for the model (B)'])+z(sig['how much they disagree (B)']); sig['sum of ranks: trigram + E far + disagree(B)'] = z(sig['unfamiliar letters (trigram)'])+z(sig['first chunk far from all ten (E)'])+z(sig['how much they disagree (B)'])
print('\n%-58s %s' % ('signal', 'AUC another vs success | vs nothing | vs both || nothing vs success || within task (another vs success) || at 50/70/80% executed: another task among the executed'))
for q, x in sig.items():
    a = Y == 0; b = Y == 1; c = Y == 2; w = [auc(x[own == t], b[own == t]) if 0 else auc(np.concatenate([x[(own == t) & a], x[(own == t) & b]]), np.r_[np.zeros(((own == t) & a).sum(), bool), np.ones(((own == t) & b).sum(), bool)]) for t in range(10) if ((own == t) & b).sum() > 20 and ((own == t) & a).sum() > 20]
    o = np.argsort(x.ravel()+1e-9*np.random.default_rng(0).random(x.size)); risk = [100*wrong.ravel()[o[:int(f*x.size)]].mean() for f in (.5, .7, .8)]; v = lambda m: auc(x[m], b[m])
    print('%-58s %.2f | %.2f | %.2f || %.2f || %.2f || %s' % (q, v(a | b), v(b | c), auc(x.ravel(), b.ravel()), auc(x[a | c], c[a | c]), np.mean(w), ' '.join('%.0f%%' % r for r in risk)))
d = aE != tB; print('\ndisagree(B): %.0f%% of episodes; among agreeing: another %.0f%%, success %.0f%%; among disagreeing: another %.0f%%, success %.0f%%, nothing %.0f%%' % (100*d.mean(), 100*wrong[~d].mean(), 100*(Y == 0)[~d].mean(), 100*wrong[d].mean(), 100*(Y == 0)[d].mean(), 100*(Y == 2)[d].mean()))
print('per task: share of another task', [round(float(wrong[own == t].mean()), 2) for t in range(10)])
print('another-task episodes where text(B), first chunk both point to the same wrong task: %.0f%%' % (100*((aE == tB) & (tB != own))[wrong].mean()), '| performed = pointed at by first chunk: see earlier analysis')
np.savez(R/'reports/preexec_look_20261225.npz', Y=Y, task=task, **{re.sub(r'\W+', '_', q): x for q, x in sig.items()})

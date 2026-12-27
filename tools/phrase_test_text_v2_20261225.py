"""Frozen CLIP text features of the phrase-test sentences: nearest training instruction. Text only, no policy."""
import json, os, sys, collections
from pathlib import Path
os.environ.update(CUDA_VISIBLE_DEVICES='', HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1'); sys.dont_write_bytecode = True
R = Path(__file__).resolve().parents[1]; P = R/'deployment/libero_empty_default_v1'; sys.path[:0] = [str(P), str(P/'code')]
import numpy as np
src = (R/'tools/phrase_pairs_text_20261225.py').read_text(encoding='utf-8').split('\nC = [')[0].replace("Path(__file__)", "Path(r'%s')" % __file__); exec(src)      # same loading, centring and scaling as before
S = rd(R/'reports/phrase_test_20261225/sentences_v2.json'); X = []
for i in range(0, len(S), 64):
    b = tok([s['text'] for s in S[i:i+64]], return_tensors='pt', padding=True)
    with torch.no_grad(): h = m(**b).last_hidden_state.numpy()
    X += [h[j, 1:int(b['attention_mask'][j].sum())-1].mean(0) for j in range(len(h))]
assert np.abs(X[7]-vec(S[7]['text'])).max() < 1e-3; X = np.stack(X)-mu; X /= np.linalg.norm(X, axis=1, keepdims=True); C = X@G.T; g = collections.defaultdict(list)
for s, c in zip(S, C): g[s['part'], s['phrase'], s['version'], s['task'] if s['part'][0] in 'AB' else 'all'].append((c[s['task']], max(c[s['predicted']]) if s['predicted'] else np.nan, int(c.argmax()) == s['task'], int(c.argmax()) in s['predicted'], int(c.argmax())))
for k, v in g.items(): v = np.array(v, float); print('%-16s %-30s %-9s task %-4s n %3d | own %.2f predicted %.2f | nearest is own %.2f, predicted %.2f | nearest tasks %s' % (*k, len(v), v[:, 0].mean(), v[:, 1].mean(), v[:, 2].mean(), v[:, 3].mean(), dict(collections.Counter(v[:, 4].astype(int)).most_common(4))))
np.savez(R/'reports/phrase_test_20261225/clip_text_v2.npz', cos=C)

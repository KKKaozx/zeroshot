"""Frozen CLIP text features of the clause-test sentences: nearest training instruction. Text only, no policy. Same loading and averaging as for the phrase test."""
import json, os, sys, collections
from pathlib import Path
os.environ.update(CUDA_VISIBLE_DEVICES='', HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1'); sys.dont_write_bytecode = True
R = Path(__file__).resolve().parents[1]; P = R/'deployment/libero_empty_default_v1'; sys.path[:0] = [str(P), str(P/'code')]
import numpy as np
src = (R/'tools/phrase_pairs_text_20261225.py').read_text(encoding='utf-8').split('\nC = [')[0].replace("Path(__file__)", "Path(r'%s')" % __file__); exec(src)
S = rd(R/'reports/clause_test_20261227/sentences.json'); X = np.stack([vec(q['text']) for q in S])-mu; X /= np.linalg.norm(X, axis=1, keepdims=True); C = X@G.T; g = collections.defaultdict(list)
for q, c in zip(S, C): g[q['order'], q['version']].append((c[q['task']], c[q['predicted'][0]], int(c.argmax()) == q['task'], int(c.argmax()) == q['predicted'][0], int(c.argmax())))
for k, v in g.items(): v = np.array(v, float); print('%-13s %-8s n %2d | own %.2f cabinet %.2f | nearest own %2d, cabinet %2d | nearest tasks %s' % (*k, len(v), v[:, 0].mean(), v[:, 1].mean(), v[:, 2].sum(), v[:, 3].sum(), dict(collections.Counter(v[:, 4].astype(int)).most_common(5))))
np.savez(R/'reports/clause_test_20261227/clip_text.npz', cos=C)

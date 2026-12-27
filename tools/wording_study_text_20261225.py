"""Frozen CLIP text features: nearest training sentence of every test sentence in each of the four training sets. No policy."""
import json, collections, numpy as np, torch; from pathlib import Path; from transformers import CLIPTextModel, CLIPTokenizer
R = Path(__file__).resolve().parents[1]; O = R/'reports/wording_study_20261225'; D = json.loads((O/'sentences.json').read_text(encoding='utf-8'))
p = str(next(Path('D:/ntu_related/dissertation/hf_cache/models--openai--clip-vit-large-patch14/snapshots').iterdir())); tok = CLIPTokenizer.from_pretrained(p, local_files_only=True); m = CLIPTextModel.from_pretrained(p, local_files_only=True).eval()
def enc(T):
    with torch.no_grad(): b = tok(T, padding=True, return_tensors='pt'); h = m(**b).last_hidden_state; w = b['attention_mask'][..., None].float(); x = (h*w).sum(1)/w.sum(1)
    return x.numpy()
T = D['test']; X = enc([q['text'] for q in T])
for s, L in D['training'].items():
    Y = [(t, q) for t in range(10) for q in [D['original'][t]]+L[t]]; Z = enc([q for _, q in Y]); lab = np.array([t for t, _ in Y]); mu = Z.mean(0); u = lambda v: (v-mu)/np.linalg.norm(v-mu, axis=1, keepdims=True); C = u(X)@u(Z).T; near = lab[C.argmax(1)]
    r = collections.defaultdict(list)
    for q, k in zip(T, near): r[q['kind'], q['version']].append((k == q['task'], k == q['predicted']))
    print(s, {'%s %s' % k: 'own %d pred %d of %d' % (sum(x[0] for x in v), sum(x[1] for x in v), len(v)) for k, v in r.items() if 'sharer' not in k[0]})

"""All 120 test sentences: does the nearest task in the frozen CLIP text features depend on the training set? Raw and centred cosine, nearest single training sentence and nearest task mean, nearest original. CPU, no policy."""
import json, itertools, collections, numpy as np, torch; from pathlib import Path; from transformers import CLIPTextModel, CLIPTokenizer
torch.set_num_threads(4); R = Path(__file__).resolve().parents[1]; D = json.loads((R/'reports/wording_study_20261225/sentences.json').read_text(encoding='utf-8'))
p = str(next(Path('D:/ntu_related/dissertation/hf_cache/models--openai--clip-vit-large-patch14/snapshots').iterdir())); tok = CLIPTokenizer.from_pretrained(p, local_files_only=True); m = CLIPTextModel.from_pretrained(p, local_files_only=True).eval()
def enc(T):
    with torch.no_grad(): b = tok(T, padding=True, return_tensors='pt'); h = m(**b).last_hidden_state; w = b['attention_mask'][..., None].float(); return ((h*w).sum(1)/w.sum(1)).numpy()
T = D['test']; X = enc([q['text'] for q in T]); O = enc(D['original']); nz = lambda v: v/np.linalg.norm(v, axis=1, keepdims=True); N = {}; out = {}
for s, L in D['training'].items():
    Y = [(t, q) for t in range(10) for q in [D['original'][t]]+L[t]]; Z = enc([q for _, q in Y]); lab = np.array([t for t, _ in Y])
    for cen in ('raw', 'centred'):
        mu = Z.mean(0) if cen == 'centred' else 0; C = nz(X-mu)@nz(Z-mu).T; N[s, cen, 'sentence'] = lab[C.argmax(1)]; N[s, cen, 'task mean'] = (nz(X-mu)@nz(np.stack([Z[lab == t].mean(0) for t in range(10)])-mu).T).argmax(1)
for cen in ('raw', 'centred'):
    for how in ('sentence', 'task mean'):
        for b in ('same', 'own'):
            x, y = N['exclusive_'+b, cen, how], N['shared_'+b, cen, how]; diff = [i for i in range(len(T)) if x[i] != y[i]]
            print('%-8s nearest %-9s openings %-4s: exclusive and shared give a different nearest task for %d of %d'%(cen, how, b, len(diff), len(T)), dict(collections.Counter(T[i]['kind']+' '+T[i]['version'] for i in diff)), [(T[i]['text'], int(x[i]), int(y[i])) for i in diff[:3]])

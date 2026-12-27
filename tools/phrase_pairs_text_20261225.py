"""Candidate minimal pairs for the "on top of" test: duplicates with known sentences, and nearest task in the frozen CLIP text features. No policy is run."""
import json, os, re, sys, itertools
from pathlib import Path
os.environ.update(CUDA_VISIBLE_DEVICES='', HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1'); sys.dont_write_bytecode = True
R = Path(__file__).resolve().parents[1]; P = R/'deployment/libero_empty_default_v1'; sys.path[:0] = [str(P), str(P/'code')]
import numpy as np, torch
from transformers import CLIPTextConfig, CLIPTextModel, CLIPTokenizer; from frozen_encoders import restore_text, text_weights
rd = lambda q: json.loads(Path(q).read_text(encoding='utf-8')); z = rd(P/'protocol.json')['local_clip_assets']; cfg = CLIPTextConfig.from_dict(rd(P/'text_config.json')); cfg._attn_implementation = 'eager'; m = restore_text(CLIPTextModel(cfg), text_weights(Path(z))).eval(); tok = CLIPTokenizer.from_pretrained(z, local_files_only=True)
B = [t for t in rd(R/'reports/libero_paraphrase_bank_20261112/libero_paraphrase_bank_v1.json')['tasks'] if t['suite'] == 'libero_goal']; O = [t['instruction'] for t in sorted(B, key=lambda t: t['task_index'])]
n = lambda t: re.sub(r'[^a-z ]', '', t.lower()).strip(); known = {n(q): k for t in B for k in ('train_paraphrases', 'test_paraphrases') for q in t[k]} | {n(q): 'original' for q in O}
def vec(t):
    with torch.no_grad(): return m(**tok(t, return_tensors='pt')).last_hidden_state[0, 1:-1].mean(0).numpy()
G = np.stack([vec(t) for t in O]); mu = G.mean(0); G = G-mu; G /= np.linalg.norm(G, axis=1, keepdims=True); short = ['drawer', 'top drawer', 'push', 'plate', 'stove', 'CABINET', 'cheese', 'rack', 'wine cabinet', 'knob']
C = [(3, 'the bowl', 'the plate'), (4, 'the bowl', 'the stove'), (7, 'the wine bottle', 'the rack'), (5, 'the bowl', 'the cabinet'), (8, 'the wine bottle', 'the cabinet')]
for t, x, y in C:
    for v in ('put', 'place'):
        for w in ('on', 'on top of', 'down on', 'onto', 'on the surface of'):
            s = '%s %s %s %s' % (v, x, w, y); q = vec(s)-mu; q /= np.linalg.norm(q); c = G@q; o = np.argsort(-c); print('%-52s own %.2f | nearest %s %.2f, second %s %.2f | %s' % (s, c[t], short[o[0]], c[o[0]], short[o[1]], c[o[1]], known.get(n(s), '')))

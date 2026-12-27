"""把 3,888 句换说法 x 5 个状态的第一段动作收集到一个文件。只读动作，不读成败。"""
import json, sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
R = Path(__file__).resolve().parents[1]; F = R/'reports/formal_vla_para_20261220/repr'; O = R/'reports/default_explanation_20261223'
def read(ps): return np.stack([np.load(F/p)['E'] for p in ps])
if __name__ == '__main__':
    z = np.load(R/'reports/para_prediction_20261222/per_sentence.npz'); J = json.loads((R/'reports/para_prediction_20261222/frames.json').read_text(encoding='utf-8'))['index']
    P, I = [], []
    for k, t in zip(z['key'], z['task']):
        for s in range(5): P.append('state%d_task%d/%s.npz' % (s, t, k)); I.append(J['%d_%d/%s' % (s, t, k)])
    with ProcessPoolExecutor(4) as e: E = np.concatenate(list(e.map(read, [P[i:i+300] for i in range(0, len(P), 300)])))
    np.savez(O/'para_chunks.npz', E=E.reshape(len(z['key']), 5, 8, 7).astype(np.float32), frame=np.array(I).reshape(-1, 5), key=z['key'], task=z['task']); print('CHUNKS', E.shape, np.isfinite(E).all())

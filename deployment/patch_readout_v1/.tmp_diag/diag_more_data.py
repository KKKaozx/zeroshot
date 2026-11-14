"""临时诊断（不属于正式包）：同一合成任务，只把训练样本从192增加到1536，看patch能否在开发集上学会位置规律。"""
import json
import sys
from pathlib import Path

import numpy as np

DIAG = Path(__file__).resolve().parent
HERE = DIAG.parent
sys.path.insert(0, str(HERE))
import cpu_tests  # noqa: E402

cpu_tests.TMP = DIAG / 'work'


def make_cache_chunked(path, n_train, n_dev=48, seed=0, noise=0.5):
    """与cpu_tests.make_cache相同的任务定义，分块写视觉token以控制内存。"""
    rng = np.random.default_rng(seed)
    n = n_train + n_dev
    path.mkdir(parents=True)
    cells = rng.integers(0, 8, size=(n, 2))
    direction = rng.normal(size=1024).astype(np.float32)
    direction /= np.linalg.norm(direction)
    vis = np.lib.format.open_memmap(path / 'visual_tokens.npy', mode='w+', dtype=np.float16, shape=(n, 257, 1024))
    for lo in range(0, n, 128):
        hi = min(n, lo + 128)
        block = (rng.normal(size=(hi - lo, 257, 1024)).astype(np.float32) * noise)
        for i in range(lo, hi):
            r, c = cells[i]
            for dr in (0, 1):
                for dc in (0, 1):
                    block[i - lo, 1 + (2 * r + dr) * 16 + (2 * c + dc)] += 4.0 * direction
        vis[lo:hi] = block.astype(np.float16)
    vis.flush()
    del vis
    np.save(path / 'text_tokens.npy', rng.normal(size=(2, 77, 768)).astype(np.float16))
    tm = np.zeros((2, 77), bool)
    tm[:, :6] = True
    np.save(path / 'text_mask.npy', tm)
    tgt = np.zeros((n, 16, 8), np.float32)
    tgt[..., 0] = ((cells[:, 1] - 3.5) / 3.5 * 0.3)[:, None]
    tgt[..., 1] = ((cells[:, 0] - 3.5) / 3.5 * 0.3)[:, None]
    tgt[..., 2] = rng.normal(size=(n, 16)) * 0.02
    tgt[..., 6] = 1.0
    tgt[..., 7] = np.where(cells[:, :1] > 3, 1.0, -1.0)
    mask = np.ones_like(tgt)
    role = np.r_[np.zeros(n_train), np.ones(n_dev)].astype(np.int8)
    eval_flag = np.zeros(n, bool)
    eval_flag[:32] = True
    eval_flag[role == 1] = True
    np.savez(path / 'numeric.npz', command8_targets=tgt, command8_masks=mask, future_targets=tgt, future_masks=mask,
             pose18=np.zeros((n, 18), np.float32), current2=np.zeros((n, 2), np.float32),
             state_delta=rng.normal(size=(n, 6)).astype(np.float32), state_delta_mask=np.ones(n, np.float32),
             prev_command=tgt[:, 0].copy(), prev_command_mask=np.zeros(n, np.float32),
             role=role, window_index=np.arange(n), eval_flag=eval_flag,
             train_mean_command=tgt[role == 0].mean((0, 1)), text_index=(np.arange(n) % 2).astype(np.int32))
    (path / 'manifest.json').write_text(json.dumps({'format': 'synthetic-test'}), encoding='utf-8')


if __name__ == '__main__':
    cpu_tests.TMP.mkdir(parents=True)
    cache = cpu_tests.TMP / 'cache'
    make_cache_chunked(cache, n_train=1536)
    out = {}
    for name in ('patch', 'cls'):
        cpu_tests.run_config(cache, name, name)
        rep = json.loads((cpu_tests.TMP / 'runs' / name / 'report.json').read_text(encoding='utf-8'))
        out[name] = {role: {k: rep['results'][role]['metrics'][k]['first_position_normalized']
                            for k in ('point', 'zero')} for role in ('train', 'validation')}
    print('DIAG_RESULT', json.dumps(out))

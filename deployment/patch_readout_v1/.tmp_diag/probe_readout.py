"""临时诊断：去掉扩散后端，只用 Adapter+读出 -> 线性层 直接回归 (x,y)，看读出结构本身能否学会亮块位置。
复用 diag_more_data.py 已生成的 1536 训练样本缓存。"""
import math
import sys
from pathlib import Path

import numpy as np
import torch

DIAG = Path(__file__).resolve().parent
sys.path.insert(0, str(DIAG.parent / 'code'))
from cached_data import CachedBridge  # noqa: E402
from patch_policy import PatchPolicy  # noqa: E402

steps = int(sys.argv[1]) if len(sys.argv) > 1 else 400
pos_std = float(sys.argv[2]) if len(sys.argv) > 2 and sys.argv[2] != '-' else None   # 覆盖读出位置编码的初始化尺度
adapter_layers = int(sys.argv[3]) if len(sys.argv) > 3 else 1
readouts = sys.argv[4].split(',') if len(sys.argv) > 4 else ['patch', 'cls']
torch.manual_seed(int(sys.argv[6]) if len(sys.argv) > 6 else 42)
cache_dir = Path(sys.argv[5]) if len(sys.argv) > 5 else DIAG / 'work' / 'cache'
data = CachedBridge(cache_dir, target='command8', grid=8, device='cpu')
for readout in readouts:
    cfg = {'readout': readout, 'grid': 8, 'num_adapter_layers': adapter_layers, 'history': [], 'down_dims': [64, 128, 256],
           'readout_layers': 1, 'dropout': 0.0}
    pol = PatchPolicy(cfg, n_tokens=data.visual.shape[1])
    if pos_std is not None and readout == 'patch':
        torch.nn.init.normal_(pol.readout.pos, std=pos_std)
    head = torch.nn.Linear(pol.cfg['context_dim'], 2)
    params = list(pol.fusion.parameters()) + list(pol.readout.parameters()) + list(pol.proprio.parameters()) + list(head.parameters())
    opt = torch.optim.AdamW(params, lr=3e-4, weight_decay=1e-6)
    rng = np.random.default_rng(42)
    y_all = torch.from_numpy(data.targets8[:, 0, :2])

    def err(ids):
        with torch.no_grad():
            p = head(pol.context(data.batch(ids)))
        return float((p - y_all[ids]).norm(dim=-1).mean())

    for step in range(steps):
        lr = 3e-4 * (step + 1) / 50 if step < 50 else 3e-4 * 0.5 * (1 + math.cos(math.pi * (step - 50) / (steps - 50)))
        for g in opt.param_groups:
            g['lr'] = lr
        ids = rng.choice(data.train_ids, size=32)
        loss = ((head(pol.context(data.batch(ids), training=True)) - y_all[ids]) ** 2).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
        if (step + 1) % 100 == 0:
            print(f'{readout} step {step + 1}: train_xy_err={err(data.eval_ids["train"]):.3f} '
                  f'dev_xy_err={err(data.eval_ids["validation"]):.3f}', flush=True)
    zero = float(y_all[data.eval_ids['validation']].norm(dim=-1).mean())
    print(f'{readout} done; dev zero-prediction err={zero:.3f}', flush=True)

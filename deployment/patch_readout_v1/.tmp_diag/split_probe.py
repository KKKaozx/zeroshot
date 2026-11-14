"""临时诊断：位置信息卡在哪一段？
训练方式 mode=diffusion(完整扩散loss，同train_cached的优化设置) 或 regress(读出->线性层直接回归xy)。
每200步报告：
  attn_bright: 读出注意力落在亮块格子上的比例（均匀为1/64≈0.016）
  ridge_dev:   冻结context，用岭回归读xy，开发集误差（看context里有没有位置信息）
用法: split_probe.py <mode> <steps> <cache_dir>"""
import math
import sys
from pathlib import Path

import numpy as np
import torch

DIAG = Path(__file__).resolve().parent
sys.path.insert(0, str(DIAG.parent / 'code'))
from cached_data import CachedBridge  # noqa: E402
from patch_policy import PatchPolicy  # noqa: E402

mode, steps, cache_dir = sys.argv[1], int(sys.argv[2]), Path(sys.argv[3])
clip = sys.argv[4] != 'noclip' if len(sys.argv) > 4 else True
torch.manual_seed(42)
data = CachedBridge(cache_dir, target='command8', grid=8, device='cpu')
cfg = {'readout': 'patch', 'grid': 8, 'num_adapter_layers': 1, 'history': [], 'down_dims': [64, 128, 256],
       'readout_layers': 1, 'dropout': 0.0}
pol = PatchPolicy(cfg, n_tokens=data.visual.shape[1])
pol.motion_mean.copy_(torch.as_tensor(data.motion_mean))
pol.motion_std.copy_(torch.as_tensor(data.motion_std))
head = torch.nn.Linear(pol.cfg['context_dim'], 2)
params = list(pol.parameters()) + (list(head.parameters()) if mode == 'regress' else [])
opt = torch.optim.AdamW(params, lr=3e-4, weight_decay=1e-6)
rng = np.random.default_rng(42)
xy = torch.from_numpy(data.targets8[:, 0, :2])
# 亮块格子 = 由目标反推
col = np.rint(data.targets8[:, 0, 0] / 0.3 * 3.5 + 3.5).astype(int)
row = np.rint(data.targets8[:, 0, 1] / 0.3 * 3.5 + 3.5).astype(int)
bright = torch.from_numpy(1 + row * 8 + col)          # token序号(0是CLS)


@torch.no_grad()
def attention_on_bright(ids):
    b = data.batch(ids)
    tokens = b['visual']
    for layer in pol.fusion:
        tokens = layer(tokens, b['text'], b['text_mask'])
    r = pol.readout
    kv = r.token_proj(tokens) + r.pos
    m = b['text_mask'].unsqueeze(-1).float()
    pooled = (b['text'] * m).sum(1) / m.sum(1).clamp_min(1.0)
    q = r.queries.expand(tokens.shape[0], -1, -1) + r.text_proj(pooled).unsqueeze(1)
    blk = r.blocks[0]
    _, w = blk['attn'](blk['qn'](q), blk['kn'](kv), blk['kn'](kv), need_weights=True)   # [B,nq,tokens]
    return float(w[torch.arange(len(ids)), :, bright[ids]].mean())


@torch.no_grad()
def ridge_dev(lam=0.01):
    def ctx(ids):
        return pol.context(data.batch(ids)).numpy()
    tr, dv = data.train_ids, data.eval_ids['validation']
    X, Xd = ctx(tr), ctx(dv)
    mu, sd = X.mean(0), X.std(0) + 1e-6
    X, Xd = (X - mu) / sd, (Xd - mu) / sd
    W = np.linalg.solve(X.T @ X + lam * len(X) * np.eye(X.shape[1]), X.T @ xy[tr].numpy())
    return float(np.linalg.norm(Xd @ W - xy[dv].numpy(), axis=-1).mean())


dev = data.eval_ids['validation']
print(f'{mode} step 0: attn_bright={attention_on_bright(dev):.3f} ridge_dev={ridge_dev():.3f} '
      f'(zero={float(xy[dev].norm(dim=-1).mean()):.3f})', flush=True)
for step in range(steps):
    lr = 3e-4 * (step + 1) / 50 if step < 50 else 3e-4 * 0.5 * (1 + math.cos(math.pi * (step - 50) / (steps - 50)))
    for g in opt.param_groups:
        g['lr'] = lr
    ids = rng.choice(data.train_ids, size=32)
    pol.train()
    if mode == 'diffusion':
        loss, _ = pol.loss(data.batch(ids))
    else:
        loss = ((head(pol.context(data.batch(ids), training=True)) - xy[ids]) ** 2).mean()
    opt.zero_grad()
    loss.backward()
    if clip:
        torch.nn.utils.clip_grad_norm_(params, 1.0)
    opt.step()
    if (step + 1) % 200 == 0:
        pol.eval()
        print(f'{mode} step {step + 1}: attn_bright={attention_on_bright(dev):.3f} ridge_dev={ridge_dev():.3f}', flush=True)

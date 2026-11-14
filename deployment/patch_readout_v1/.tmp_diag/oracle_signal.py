"""临时诊断：缓存载入+池化之后，亮块信号是否还在正确的格子上？用“与亮方向点积最大的格子”做oracle。"""
import sys
from pathlib import Path

import numpy as np

DIAG = Path(__file__).resolve().parent
sys.path.insert(0, str(DIAG.parent / 'code'))
from cached_data import CachedBridge  # noqa: E402

data = CachedBridge(DIAG / 'work' / 'cache', target='command8', grid=8, device='cpu')
vis = data.visual.float().numpy()                   # [N,65,1024]
patches = vis[:, 1:]
# 亮方向：所有patch里范数最大的那个token方向的平均（不依赖生成脚本的随机数）
top = patches[np.arange(len(patches)), np.linalg.norm(patches, axis=-1).argmax(1)]
direction = top.mean(0)
direction /= np.linalg.norm(direction)
score = patches @ direction                         # [N,64]
pred_cell = score.argmax(1)
t = data.targets8[:, 0, :2]
col = np.rint(t[:, 0] / 0.3 * 3.5 + 3.5).astype(int)
row = np.rint(t[:, 1] / 0.3 * 3.5 + 3.5).astype(int)
true_cell = row * 8 + col
print('oracle cell accuracy:', float((pred_cell == true_cell).mean()))
s = np.sort(score, axis=1)
print('mean top score:', float(s[:, -1].mean()), ' mean 2nd score:', float(s[:, -2].mean()))

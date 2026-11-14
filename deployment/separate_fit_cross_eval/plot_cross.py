"""画交叉测试结果（ee6483 环境，有 matplotlib）：两张 5x5 热图 + 相似度散点。只读 cross.json。

用法：python deployment/separate_fit_cross_eval/plot_cross.py [reports/separate_fit_cross_20261103]
"""
import json
from pathlib import Path
import sys

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

DATASETS = ('bridge', 'fractal', 'bc_z', 'language_table', 'fanuc')
LABELS = ('Bridge', 'Fractal', 'BC-Z', 'Lang.Table', 'Fanuc')


def main(folder):
    folder = Path(folder); r = json.loads((folder / 'cross.json').read_text(encoding='utf-8')); cells = r['cells']
    fig, axes = plt.subplots(1, 3, figsize=(18, 5.5))
    for ax, key, title in ((axes[0], 'direction_cosine', 'direction cosine (axis-aligned)'),
                           (axes[1], 'centered_direction_cosine', 'centered direction cosine (mean removed)')):
        m = np.array([[cells[f'{a}->{b}'][key] for a in DATASETS] for b in DATASETS])
        im = ax.imshow(m, cmap='RdBu', vmin=-1, vmax=1)
        for i in range(5):
            for j in range(5):
                ax.text(j, i, f'{m[i, j]:+.2f}', ha='center', va='center', fontsize=9)
        ax.set_xticks(range(5), LABELS, rotation=30); ax.set_yticks(range(5), LABELS)
        ax.set_xlabel('trained on (A)'); ax.set_ylabel('tested on (B)'); ax.set_title(title, fontsize=10)
        fig.colorbar(im, ax=ax, fraction=.046)
    ax = axes[2]
    for key, marker, label in (('direction_cosine', 'o', 'direction'), ('centered_direction_cosine', 's', 'centered')):
        off = [c for c in cells.values() if c['source'] != c['target']]
        ax.scatter([c['similarity_target_to_source'] for c in off], [c[key] for c in off], marker=marker, label=label, alpha=.7)
    d = r['decision']
    ax.axhline(0, color='k', lw=.5); ax.set_xlabel('DINO similarity (B images to A train bank)'); ax.set_ylabel('cosine on B held-out')
    ax.set_title(f'20 cross pairs: rho {d["direction_cosine"]["spearman_rho"]:+.2f} (p {d["direction_cosine"]["permutation_p_within_target"]:.3f}) / '
                 f'centered {d["centered_direction_cosine"]["spearman_rho"]:+.2f} (p {d["centered_direction_cosine"]["permutation_p_within_target"]:.3f})',
                 fontsize=9)
    ax.legend()
    fig.suptitle('Separate fit: train on A, test on B' + ('  [SMOKE: untrained models]' if r['smoke'] else ''))
    fig.tight_layout(); fig.savefig(folder / 'cross.png', dpi=90); print('wrote', folder / 'cross.png')


if __name__ == '__main__':
    main(sys.argv[1] if len(sys.argv) > 1 else Path(__file__).resolve().parents[2] / 'reports/separate_fit_cross_20261103')

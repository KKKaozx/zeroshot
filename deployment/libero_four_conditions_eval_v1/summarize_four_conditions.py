"""汇总四条件评测：条件 x 套件的成功率表（种子均值 ± 标准差）和换说法稳健性表。

只用已经评测完整（10 个任务都做完）的模型；没做完的列为缺失。
  python summarize_four_conditions.py --eval-root <runs/libero-4cond-v1-eval 或本机文件夹>
输出：<eval-root>/results.json 和 results.md
"""
import argparse
import json
from pathlib import Path
import statistics

SUITES = ['libero_spatial', 'libero_object', 'libero_goal', 'libero_10']
CONDITIONS = ['none', 'paraphrase', 'counterfactual', 'combined']
SEEDS = [42, 43, 44]
METRICS = {'original_rate': '原指令成功率', 'paraphrase_rate': '测试换说法成功率',
           'paraphrase_gap': '换说法差距（换说法 − 同状态原指令）'}


def fmt(values):
    if not values:
        return '–'
    m = 100 * statistics.mean(values)
    if len(values) == 1:
        return '%.1f（1 个种子）' % m
    return '%.1f ± %.1f%s' % (m, 100 * statistics.stdev(values), '' if len(values) == 3 else '（%d 个种子）' % len(values))


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--eval-root', type=Path, required=True)
    root = ap.parse_args().eval_root
    runs = {}
    for f in root.glob('*/summary.json'):
        s = json.loads(f.read_text(encoding='utf-8'))
        if s.get('complete') and not s.get('smoke'):
            ri = s['run_info']; runs[(ri['suite'], ri['condition'], ri['seed'])] = s
    out = {'runs_complete': len(runs), 'tables': {}}
    lines = ['# 四条件评测结果', '', '已评测完整的模型：%d / 48。数字为百分比，3 个种子的均值 ± 标准差。' % len(runs), '']
    for key, title in METRICS.items():
        table = {}
        lines += ['## ' + title, '', '| 条件 | ' + ' | '.join(s.replace('libero_', '') for s in SUITES) + ' | 4 套件平均 |',
                  '|---' * (len(SUITES) + 2) + '|']
        for c in CONDITIONS:
            cells = []
            for s in SUITES:
                vals = [runs[(s, c, seed)][key] for seed in SEEDS if (s, c, seed) in runs]
                table['%s/%s' % (c, s)] = vals; cells.append(fmt(vals))
            per_seed = [statistics.mean(runs[(s, c, seed)][key] for s in SUITES) for seed in SEEDS
                        if all((s, c, seed) in runs for s in SUITES)]
            table['%s/average' % c] = per_seed; cells.append(fmt(per_seed))
            lines.append('| %s | %s |' % (c, ' | '.join(cells)))
        lines += ['']
        out['tables'][key] = table
    # 配对差：同一种子下，各条件 − 不增强
    lines += ['## 和"不增强"的配对差（同一种子相减，原指令成功率）', '',
              '| 条件 | ' + ' | '.join(s.replace('libero_', '') for s in SUITES) + ' |', '|---' * (len(SUITES) + 1) + '|']
    diffs = {}
    for c in CONDITIONS[1:]:
        cells = []
        for s in SUITES:
            vals = [runs[(s, c, seed)]['original_rate'] - runs[(s, 'none', seed)]['original_rate'] for seed in SEEDS
                    if (s, c, seed) in runs and (s, 'none', seed) in runs]
            diffs['%s/%s' % (c, s)] = vals; cells.append(fmt(vals))
        lines.append('| %s | %s |' % (c, ' | '.join(cells)))
    out['paired_difference_vs_none'] = diffs
    lines += ['', '说明：每个模型每个任务 50 个原指令回合 + 5 条测试换说法 × 5 个回合；换说法差距只用同样的 25 个初始状态比较。',
              '这是 LIBERO 目标域监督训练的结果，不是零样本。']
    (root / 'results.json').write_text(json.dumps(out, indent=1) + '\n', encoding='utf-8')
    (root / 'results.md').write_text('\n'.join(lines) + '\n', encoding='utf-8')
    print('\n'.join(lines))


if __name__ == '__main__':
    main()

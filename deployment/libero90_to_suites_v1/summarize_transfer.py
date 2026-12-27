"""把三种来源放在一张表里（2026-12-15）：
  - LIBERO-90 预实验模型（画面和机器人与正式套件一样，任务不同）——本包的评测结果；
  - VIOLA 模型（画面较像，只有 2 种任务）——viola_results/（本机 2026-12-02/03 的结果，原样复制）；
  - 四条件"不增强"模型（同一套件内训练）——集群 runs/libero-4cond-v1-eval/libero_<套件>_none_s<种子>/。
三者的原指令回合用相同的初始状态和随机数，所以可以按（任务, 初始状态）一一配对。

  python summarize_transfer.py --ours /projects/Zeroshot/runs/libero90-to-suites-v1 \
      --within /projects/Zeroshot/runs/libero-4cond-v1-eval
输出：<ours>/results.md 和 results.json
"""
import argparse
import json
from math import comb
from pathlib import Path

HERE = Path(__file__).resolve().parent
SUITES = ['libero_spatial', 'libero_object', 'libero_goal']


def load(folder):
    """{(task_id, init_state): episode}，只要原指令回合；文件夹不全时返回 None。"""
    folder = Path(folder)
    files = [folder / ('task_%d.json' % t) for t in range(10)]
    if not all(f.exists() for f in files):
        return None
    eps = {}
    for f in files:
        d = json.loads(f.read_text(encoding='utf-8'))
        for e in d['episodes']:
            if e.get('kind', 'original') == 'original':
                eps[(d['task_id'], e['init_state'])] = e
    return eps


def mean(v):
    v = [x for x in v if x is not None]
    return sum(v) / len(v) if v else None


def sign_p(k, n):
    """两侧符号检验（二项分布 p=0.5）。"""
    if n == 0:
        return None
    tail = sum(comb(n, i) for i in range(0, min(k, n - k) + 1)) / 2 ** n
    return min(1.0, 2 * tail)


def describe(eps):
    e = list(eps.values())
    lifted = [x['target_lifted'] for x in e if x.get('target_lifted') is not None]
    return {'episodes': len(e), 'successes': sum(x['success'] for x in e),
            'success_rate': mean([x['success'] for x in e]),
            'target_lifted': sum(lifted) if lifted else None, 'episodes_with_target': len(lifted),
            'mean_initial_dist_m': mean([x.get('initial_dist_target_m') for x in e]),
            'mean_min_dist_m': mean([x.get('min_dist_target_m') for x in e]),
            'closer_than_5cm': sum(1 for x in e if x.get('min_dist_target_m') is not None and x['min_dist_target_m'] < 0.05),
            'mean_drift_m': mean([x['eef_displacement'] for x in e]), 'mean_path_m': mean([x['eef_path'] for x in e]),
            'per_task_successes': [sum(x['success'] for k, x in eps.items() if k[0] == t) for t in range(10)]}


def paired(a, b):
    """a、b 都失败（都跑满步数）的配对回合上比较末端净位移。"""
    keys = [k for k in a if k in b and not a[k]['success'] and not b[k]['success']]
    da = [a[k]['eef_displacement'] for k in keys]; db = [b[k]['eef_displacement'] for k in keys]
    smaller = sum(1 for x, y in zip(da, db) if x < y); ties = sum(1 for x, y in zip(da, db) if x == y)
    return {'pairs_both_failed': len(keys), 'mean_drift_a_m': mean(da), 'mean_drift_b_m': mean(db),
            'a_smaller': smaller, 'sign_test_p': sign_p(smaller, len(keys) - ties)}


def cm(x):
    return '-' if x is None else '%.1f' % (100 * x)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--ours', type=Path, required=True)
    ap.add_argument('--viola', type=Path, default=HERE / 'viola_results')
    ap.add_argument('--within', type=Path, help='四条件评测输出（可选）')
    args = ap.parse_args()
    res = {}
    lines = ['# 零样本迁移对比：LIBERO-90 预实验模型 / VIOLA 模型 / 同套件训练', '',
             '每个套件 10 个任务 × 50 个原指令回合，初始状态和随机数三者相同。距离和位移单位：厘米。"抬起"= 目标物体升高 ≥ 5 cm（不等于抓住）。', '']
    for suite in SUITES:
        src = {'libero90': load(args.ours / suite), 'viola': load(args.viola / ('%s_libero' % suite))}
        if args.within:
            for s in (42, 43, 44):
                src['within_none_s%d' % s] = load(args.within / ('%s_none_s%d' % (suite, s)))
        r = {'sources': {k: describe(v) for k, v in src.items() if v is not None}, 'paired_drift': {}}
        for a, b in (('libero90', 'within_none_s42'), ('viola', 'within_none_s42'), ('libero90', 'viola')):
            if src.get(a) is not None and src.get(b) is not None:
                r['paired_drift']['%s_vs_%s' % (a, b)] = paired(src[a], src[b])
        res[suite] = r
        lines += ['## ' + suite, '', '| 模型 | 成功 | 抬起 | 起始距离 | 最近距离 | <5 cm | 净位移 | 路径 | 每个任务成功数 |', '|---|---|---|---|---|---|---|---|---|']
        for k, d in r['sources'].items():
            lift = '-' if d['target_lifted'] is None else '%d/%d' % (d['target_lifted'], d['episodes_with_target'])
            lines.append('| %s | %d/%d | %s | %s | %s | %d | %s | %s | %s |' % (
                k, d['successes'], d['episodes'], lift, cm(d['mean_initial_dist_m']), cm(d['mean_min_dist_m']),
                d['closer_than_5cm'], cm(d['mean_drift_m']), cm(d['mean_path_m']), ' '.join(map(str, d['per_task_successes']))))
        lines += ['', '配对净位移（两者都失败的回合）：', '']
        for k, p in r['paired_drift'].items():
            lines.append('- %s：%d 对，%s vs %s cm，前者更小 %d 对，符号检验 p = %s' % (
                k, p['pairs_both_failed'], cm(p['mean_drift_a_m']), cm(p['mean_drift_b_m']), p['a_smaller'],
                '-' if p['sign_test_p'] is None else '%.2g' % p['sign_test_p']))
        missing = [k for k, v in src.items() if v is None]
        if missing:
            lines.append('- 缺少（文件不全，没算）：' + ', '.join(missing))
        lines.append('')
    (args.ours / 'results.json').write_text(json.dumps(res, indent=1, ensure_ascii=False) + '\n', encoding='utf-8')
    (args.ours / 'results.md').write_text('\n'.join(lines) + '\n', encoding='utf-8')
    print('\n'.join(lines))


if __name__ == '__main__':
    main()

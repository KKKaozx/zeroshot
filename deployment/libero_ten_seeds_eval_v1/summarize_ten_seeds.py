"""汇总十个种子评测。规则在看结果之前定好：docs/TEN_SEED_PLAN_20261219.md。

  python summarize_ten_seeds.py --eval-root <runs/libero-ten-seeds-eval-v1>     输出 results.md 和 results.json
主要检验（4 个，双侧 Wilcoxon 符号秩，Holm 校正）只在 10 个种子都评测完时才算；另外用 7 个新种子（45-51）单独核对：
只看方向和未校正的 p，因为 n = 7 时 p 最小 0.0156，乘 4 校正后不可能低于 0.05。
只用标准库。
"""
import argparse
from itertools import combinations
import json
from pathlib import Path
import statistics

SUITES = ['libero_goal', 'libero_object']
CONDITIONS = ['none', 'paraphrase']
SEEDS = list(range(42, 52)); NEW = list(range(45, 52))
TESTS = [('T1', 'libero_goal', 'paraphrase_rate'), ('T2', 'libero_goal', 'original_rate_states_0_24'),
         ('T3', 'libero_object', 'paraphrase_rate'), ('T4', 'libero_object', 'original_rate_states_0_24')]
PREDICTED = {'T1': 1, 'T2': 1, 'T3': -1, 'T4': -1}
LABEL = {'paraphrase_rate': '测试换说法（状态 0–24）', 'original_rate_states_0_24': '原指令（状态 0–24）', 'original_rate': '原指令（状态 0–49）'}
T95 = {7: 2.4469, 10: 2.2622}


def wilcoxon(diffs):
    """双侧精确 Wilcoxon 符号秩检验：去掉 0，并列取平均秩，枚举全部符号组合。返回 (W+, n, p)。"""
    d = [round(x, 10) for x in diffs if abs(x) > 1e-9]
    n = len(d)
    if n == 0:
        return 0.0, 0, 1.0
    order = sorted(range(n), key=lambda i: abs(d[i])); rank2 = [0] * n; i = 0   # 秩乘 2，保持整数
    while i < n:
        j = i
        while j + 1 < n and abs(d[order[j + 1]]) == abs(d[order[i]]):
            j += 1
        for k in range(i, j + 1):
            rank2[order[k]] = i + j + 2
        i = j + 1
    total = sum(rank2); w = sum(r for r, x in zip(rank2, d) if x > 0); dist = abs(2 * w - total)
    hit = sum(abs(2 * sum(c) - total) >= dist for m in range(n + 1) for c in combinations(rank2, m))
    return w / 2, n, hit / 2 ** n


def holm(ps):
    order = sorted(range(len(ps)), key=lambda i: ps[i]); out = [0.0] * len(ps); top = 0.0
    for k, i in enumerate(order):
        top = max(top, min(1.0, (len(ps) - k) * ps[i])); out[i] = top
    return out


def analyse(runs, suite, key, seeds):
    if not all((suite, c, s) in runs for c in CONDITIONS for s in seeds):
        return None
    d = [100 * (runs[(suite, 'paraphrase', s)][key] - runs[(suite, 'none', s)][key]) for s in seeds]
    w, n, p = wilcoxon(d); m = statistics.mean(d); h = T95[len(d)] * statistics.stdev(d) / len(d) ** .5
    return {'seeds': seeds, 'differences': d, 'mean': m, 'median': statistics.median(d), 'ci95': [m - h, m + h], 'W_plus': w, 'n_nonzero': n, 'p': p}


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--eval-root', type=Path, required=True)
    root = ap.parse_args().eval_root; runs = {}; smoke = 0
    for f in sorted(root.glob('libero_*/summary.json')):
        s = json.loads(f.read_text(encoding='utf-8'))
        if s.get('smoke'):
            smoke += 1
        elif s.get('complete'):
            runs[(s['suite'], s['run_info']['condition'], s['run_info']['seed'])] = dict(s, folder=str(f.parent))
    L = ['# 十个种子评测结果', '', '评测完整的模型：%d / 40。成功率单位为 %%。这是 LIBERO 目标域监督训练，不是零样本。' % len(runs), '',
         '5 条测试换说法都在相同的状态 0–24 上测。', '']
    out = {'runs_complete': len(runs), 'smoke_ignored': smoke, 'per_seed': {}, 'tests_10_seeds': {}, 'tests_new_7_seeds': {}}
    for suite in SUITES:
        L += ['## ' + suite.replace('libero_', '').capitalize(), '', '| 指标 | 条件 | ' + ' | '.join('s%d' % s for s in SEEDS) + ' | 均值 ± 标准差 |', '|---' * (len(SEEDS) + 3) + '|']
        for key in LABEL:
            for c in CONDITIONS:
                v = {s: 100 * runs[(suite, c, s)][key] for s in SEEDS if (suite, c, s) in runs}
                out['per_seed']['%s/%s/%s' % (suite, c, key)] = v; x = list(v.values())
                tail = '–' if not x else '%.1f' % x[0] if len(x) == 1 else '%.1f ± %.1f（n=%d）' % (statistics.mean(x), statistics.stdev(x), len(x))
                L.append('| %s | %s | %s | %s |' % (LABEL[key], c, ' | '.join('%.1f' % v[s] if s in v else '–' for s in SEEDS), tail))
        L.append('')
    intro = '差值 = 换说法增强 − 不增强（百分点），双侧精确 Wilcoxon 符号秩检验'
    res = [analyse(runs, s, k, SEEDS) for _, s, k in TESTS]
    L += ['## 主要检验：10 个种子', '', intro + '，4 个检验做 Holm 校正。', '']
    if any(r is None for r in res):
        L += ['还没评测完，先不算。', '']
    else:
        L += ['| 编号 | 套件 | 指标 | 平均差 [95% 区间] | 中位数差 | p | Holm p | 预测方向 | 结论 |', '|---' * 9 + '|']
        for (t, s, k), r, hp in zip(TESTS, res, holm([r['p'] for r in res])):
            ok = (r['mean'] > 0) == (PREDICTED[t] > 0)
            verdict = ('有显著差别，方向' + ('和预测一致' if ok else '和预测相反')) if hp < .05 else '没有证据支持有差别'
            r.update(holm_p=hp, predicted=PREDICTED[t], significant=hp < .05); out['tests_10_seeds'][t] = dict(r, suite=s, metric=k)
            L.append('| %s | %s | %s | %+.1f [%+.1f, %+.1f] | %+.1f | %.4f | %.4f | %s | %s |' % (
                t, s[7:].capitalize(), LABEL[k], r['mean'], *r['ci95'], r['median'], r['p'], hp, '正' if PREDICTED[t] > 0 else '负', verdict))
        L.append('')
    res = [analyse(runs, s, k, NEW) for _, s, k in TESTS]
    L += ['## 核对：只用 7 个新种子（45–51）', '', intro + '，p 未校正；只用来核对方向，不单独下结论。', '']
    if any(r is None for r in res):
        L += ['还没评测完，先不算。', '']
    else:
        L += ['| 编号 | 套件 | 指标 | 平均差 [95% 区间] | 和预测同方向的种子 | 未校正 p |', '|---' * 6 + '|']
        for (t, s, k), r in zip(TESTS, res):
            same = sum(x * PREDICTED[t] > 0 for x in r['differences'])
            r.update(predicted=PREDICTED[t], same_direction_as_predicted=same); out['tests_new_7_seeds'][t] = dict(r, suite=s, metric=k)
            L.append('| %s | %s | %s | %+.1f [%+.1f, %+.1f] | %d/7 | %.4f |' % (t, s[7:].capitalize(), LABEL[k], r['mean'], *r['ci95'], same, r['p']))
        L.append('')
    # 换说法失败时做了什么
    names = {}; conf = {c: {} for c in CONDITIONS}; goal_n = {c: 0 for c in CONDITIONS}
    L += ['## Goal：换说法失败的回合里，机器人完成了别的任务吗', '', '| 条件 | 模型数 | 换说法回合 | 失败 | 失败但完成了另一个任务 | 占失败的比例 |', '|---' * 6 + '|']
    for c in CONDITIONS:
        n = fail = other = 0
        for (s, cc, sd), r in runs.items():
            if s != 'libero_goal' or cc != c:
                continue
            goal_n[c] += 1
            for f in sorted(Path(r['folder']).glob('task_*.json')):
                d = json.loads(f.read_text(encoding='utf-8')); names[d['task_id']] = d['texts'][0]
                for e in d['episodes']:
                    if e['kind'] != 'paraphrase':
                        continue
                    n += 1
                    if e['success']:
                        continue
                    fail += 1; done = [int(w) for w in e['first_tick'] if w != d['own']]; other += bool(done)
                    for w in done:
                        conf[c][(d['task_id'], w)] = conf[c].get((d['task_id'], w), 0) + 1
        out['goal_other_task/' + c] = {'models': goal_n[c], 'episodes': n, 'failed': fail, 'did_another': other,
                                       'pairs': {'%d->%d' % k: v for k, v in sorted(conf[c].items())}}
        L.append('| %s | %d | %d | %d | %d | %s |' % (c, goal_n[c], n, fail, other, '%.1f%%' % (100 * other / fail) if fail else '–'))
    L += ['']
    for c in CONDITIONS:
        top = sorted(conf[c].items(), key=lambda kv: -kv[1])[:10]
        if top:
            L += ['最常见的混淆（%s）：' % c, ''] + ['- %d 次：%s → %s' % (v, names[a], names.get(b, 'task %d' % b)) for (a, b), v in top] + ['']
    L += ['注：同一任务、同一初始状态的回合在各模型之间共用随机数；统计检验以种子为单位，不以回合为单位。']
    bad = sum(r['goal_check_mismatches'] for r in runs.values())
    L += ['目标判定内部核对不一致的步数：%d（应为 0）。' % bad]; out['goal_check_mismatches'] = bad
    (root / 'results.json').write_text(json.dumps(out, indent=1, ensure_ascii=False) + '\n', encoding='utf-8')
    (root / 'results.md').write_text('\n'.join(L) + '\n', encoding='utf-8')
    print('\n'.join(L))


if __name__ == '__main__':
    main()

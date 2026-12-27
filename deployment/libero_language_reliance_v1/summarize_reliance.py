"""汇总语言依赖度评测，并检验事先写下的预测（docs/LANGUAGE_RELIANCE_PLAN_20261216.md 第 4 节）。

  python summarize_reliance.py --ours <runs/libero-language-reliance-v1> --original <runs/libero-4cond-v1-eval>
原指令结果取自四条件评测（同样的初始状态 0..49 和随机数），逐回合配对。写 <ours>/results.md 和 results.json。
"""
import argparse
import json
import random
from pathlib import Path

SUITES = ['libero_spatial', 'libero_object', 'libero_goal']
SEEDS = [42, 43, 44]
CONDS = ['none', 'paraphrase']


def read(p):
    return json.loads(Path(p).read_text(encoding='utf-8'))


def mean(v):
    v = [x for x in v if x is not None]
    return sum(v) / len(v) if v else None


def sd(v):
    v = [x for x in v if x is not None]
    if len(v) < 2:
        return None
    m = sum(v) / len(v)
    return (sum((x - m) ** 2 for x in v) / (len(v) - 1)) ** 0.5


def load_model(ours, original, name):
    """{task_id: {'original': [..50], 'paraphrase': [..25], 'wrong': [..50], 'empty': [..50], 'instructed': [...]}}；不完整返回 None。"""
    out = {}
    for tid in range(10):
        a, b = ours / name / ('task_%d.json' % tid), original / name / ('task_%d.json' % tid)
        if not a.exists() or not b.exists():
            return None
        da, db = read(a), read(b)
        orig = {e['init_state']: e['success'] for e in db['episodes'] if e['kind'] == 'original'}
        d = {'original': [orig[s] for s in range(50)],
             'paraphrase': [e['success'] for e in db['episodes'] if e['kind'] == 'paraphrase']}
        for m in ('wrong', 'empty'):
            eps = sorted((e for e in da['episodes'] if e['kind'] == m), key=lambda e: e['init_state'])
            assert [e['init_state'] for e in eps] == list(range(50)), (name, tid, m)
            d[m] = [e['success'] for e in eps]
        d['instructed'] = [e['instructed_task_done'] for e in da['episodes'] if e['kind'] == 'wrong' and e.get('instructed_task_done') is not None]
        d['wrong_instruction'] = da['wrong_instruction']
        out[tid] = d
    return out


def rate(x):
    return sum(x) / len(x) if x else None


def ranks(v):
    order = sorted(range(len(v)), key=lambda i: v[i]); r = [0.0] * len(v); i = 0
    while i < len(v):
        j = i
        while j + 1 < len(v) and v[order[j + 1]] == v[order[i]]:
            j += 1
        for k in range(i, j + 1):
            r[order[k]] = (i + j) / 2 + 1
        i = j + 1
    return r


def spearman(x, y):
    rx, ry = ranks(x), ranks(y); mx, my = mean(rx), mean(ry)
    num = sum((a - mx) * (b - my) for a, b in zip(rx, ry))
    den = (sum((a - mx) ** 2 for a in rx) * sum((b - my) ** 2 for b in ry)) ** 0.5
    return num / den if den else None


def perm_p(x, y, n=10000, seed=0):
    rho = spearman(x, y)
    if rho is None:
        return None, None
    rng = random.Random(seed); y2 = list(y); hits = 0
    for _ in range(n):
        rng.shuffle(y2)
        r = spearman(x, y2)
        if r is not None and abs(r) >= abs(rho) - 1e-12:
            hits += 1
    return rho, (hits + 1) / (n + 1)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--ours', type=Path, required=True); ap.add_argument('--original', type=Path, required=True)
    a = ap.parse_args()
    data = {}
    for suite in SUITES:
        for c in CONDS:
            for s in SEEDS:
                n = '%s_%s_s%d' % (suite, c, s)
                data[n] = load_model(a.ours, a.original, n)
    lines = ['# 语言依赖度评测结果', '',
             '每个模型每个任务 50 个回合（初始状态 0–49），原指令、错指令、空指令三种情况的初始状态和随机数完全相同。',
             '依赖度 = 原指令成功率 − 错指令（或空指令）成功率，单位：百分点。', '']
    res = {'models': {}, 'suites': {}, 'predictions': {}}
    lines += ['## 每个模型', '', '| 模型 | 原指令 | 错指令 | 空指令 | 依赖度（错） | 依赖度（空） | 做了被要求的任务（Goal） |', '|---|---|---|---|---|---|---|']
    for n, d in data.items():
        if d is None:
            lines.append('| %s | 未完成 | | | | | |' % n); continue
        o = rate([x for t in d.values() for x in t['original']]); w = rate([x for t in d.values() for x in t['wrong']])
        e = rate([x for t in d.values() for x in t['empty']]); inst = [x for t in d.values() for x in t['instructed']]
        res['models'][n] = {'original': o, 'wrong': w, 'empty': e, 'reliance_wrong': o - w, 'reliance_empty': o - e,
                            'instructed_task_done': rate(inst) if inst else None}
        lines.append('| %s | %.1f | %.1f | %.1f | %+.1f | %+.1f | %s |' % (n, 100 * o, 100 * w, 100 * e, 100 * (o - w), 100 * (o - e),
                     '%d/%d' % (sum(inst), len(inst)) if inst else '–'))
    lines += ['', '## 三个种子的均值（± 样本标准差）', '', '| 套件 | 条件 | 原指令 | 错指令 | 空指令 | 依赖度（错） | 依赖度（空） |', '|---|---|---|---|---|---|---|']
    for suite in SUITES:
        for c in CONDS:
            ms = [res['models'].get('%s_%s_s%d' % (suite, c, s)) for s in SEEDS]
            if any(m is None for m in ms):
                lines.append('| %s | %s | 未完成 | | | | |' % (suite[7:], c)); continue
            row = {k: (mean([m[k] for m in ms]), sd([m[k] for m in ms])) for k in ('original', 'wrong', 'empty', 'reliance_wrong', 'reliance_empty')}
            res['suites']['%s_%s' % (suite, c)] = row
            lines.append('| %s | %s | %s |' % (suite[7:], c, ' | '.join('%.1f ± %.1f' % (100 * row[k][0], 100 * row[k][1])
                                                                        for k in ('original', 'wrong', 'empty', 'reliance_wrong', 'reliance_empty'))))
    # 预测 1：不增强模型的依赖度 Goal 最高
    lines += ['', '## 事先写下的预测', '']
    rel = {s: res['suites'].get('%s_none' % s, {}).get('reliance_wrong', (None,))[0] for s in SUITES}
    if all(v is not None for v in rel.values()):
        ok = rel['libero_goal'] > max(rel['libero_spatial'], rel['libero_object'])
        res['predictions']['P1_goal_highest'] = ok
        lines.append('- P1（不增强模型的依赖度 Goal 最高）：%s。Spatial %.1f，Object %.1f，Goal %.1f。' % (
            '成立' if ok else '不成立', 100 * rel['libero_spatial'], 100 * rel['libero_object'], 100 * rel['libero_goal']))
    lines.append('- P2（VLA-Adapter 同样的顺序）：VLA-Adapter 在本地另外评测，见 VLA-Adapter 的结果文件。')
    # 预测 3：按任务，换说法收益 与 依赖度 正相关（30 个任务，三种子平均）
    xs, ys, ys2, tasks = [], [], [], []
    for suite in SUITES:
        if any(data['%s_%s_s%d' % (suite, c, s)] is None for c in CONDS for s in SEEDS):
            continue
        for tid in range(10):
            none = [data['%s_none_s%d' % (suite, s)][tid] for s in SEEDS]; para = [data['%s_paraphrase_s%d' % (suite, s)][tid] for s in SEEDS]
            xs.append(mean([rate(d['original']) - rate(d['wrong']) for d in none]))
            ys.append(mean([rate(p['original']) - rate(n['original']) for p, n in zip(para, none)]))
            ys2.append(mean([rate(p['paraphrase']) - rate(n['paraphrase']) for p, n in zip(para, none)]))
            tasks.append({'suite': suite, 'task_id': tid, 'reliance_none': xs[-1], 'gain_original': ys[-1], 'gain_heldout_paraphrase': ys2[-1]})
    res['per_task'] = tasks
    if len(xs) >= 5:
        rho, p = perm_p(xs, ys); rho2, p2 = perm_p(xs, ys2)
        res['predictions']['P3_spearman_original'] = {'rho': rho, 'p_permutation': p, 'tasks': len(xs)}
        res['predictions']['P3_spearman_heldout_secondary'] = {'rho': rho2, 'p_permutation': p2, 'tasks': len(xs)}
        lines.append('- P3（按任务：换说法收益和依赖度正相关，主要检验用原指令收益）：%d 个任务，Spearman ρ = %.2f，置换检验 p = %.3f（%s）。'
                     '次要：用留出换说法的收益，ρ = %.2f，p = %.3f。' % (len(xs), rho, p, '成立' if rho > 0 and p < 0.05 else '不成立', rho2, p2))
    # 预测 4：Goal 上换说法模型依赖度高于不增强（逐种子）
    pairs = [(res['models'].get('libero_goal_paraphrase_s%d' % s), res['models'].get('libero_goal_none_s%d' % s)) for s in SEEDS]
    if all(p and n for p, n in pairs):
        diffs = [p['reliance_wrong'] - n['reliance_wrong'] for p, n in pairs]
        res['predictions']['P4_goal_paraphrase_more_reliant'] = diffs
        lines.append('- P4（Goal 上换说法模型比不增强模型更依赖指令）：三个种子的差 %s 个百分点（%d/3 为正）。' % (
            ', '.join('%+.1f' % (100 * x) for x in diffs), sum(x > 0 for x in diffs)))
    if tasks:
        lines += ['', '## 每个任务（三种子平均，百分点）', '', '| 套件 | 任务 | 依赖度（不增强） | 换说法收益（原指令） | 换说法收益（留出换说法） |', '|---|---|---|---|---|']
        for t in tasks:
            lines.append('| %s | %d | %+.1f | %+.1f | %+.1f |' % (t['suite'][7:], t['task_id'], 100 * t['reliance_none'], 100 * t['gain_original'], 100 * t['gain_heldout_paraphrase']))
    (a.ours / 'results.md').write_text('\n'.join(lines) + '\n', encoding='utf-8')
    (a.ours / 'results.json').write_text(json.dumps(res, indent=1, ensure_ascii=False) + '\n', encoding='utf-8')
    print('\n'.join(lines))


if __name__ == '__main__':
    main()

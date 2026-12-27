"""汇总消融结果：适配器层数、CLIP 对 DINOv2、学习曲线。只用标准库。规则见 docs/LIBERO_ABLATION_PLAN_20261220.md。
8 层 DINOv2 的数字来自旧的四条件评测（同样的回合和随机数），不重新评测。"""
import argparse
import json
from pathlib import Path
import statistics as st

HERE = Path(__file__).resolve().parent
SEEDS = (42, 43, 44)
UPDATES = (15000, 30000, 45000, 60000)


def load(p):
    return json.loads(p.read_text(encoding='utf-8')) if p.is_file() else None


def full(root, name):
    s = load(root / name / 'summary.json')
    return s if s and s.get('complete') and not s.get('smoke') else None


def pct(s, key):
    return None if s is None or s.get(key) is None else 100 * s[key]


def ms(v):
    return '–' if not v else '%.1f' % v[0] if len(v) == 1 else '%.1f ± %.1f（n=%d）' % (st.mean(v), st.stdev(v), len(v))


def num(x):
    return '–' if x is None else '%.1f' % x


def main():
    ap = argparse.ArgumentParser()
    for n in ('--eval-root', '--train-root', '--old-root'):
        ap.add_argument(n, type=Path, required=True)
    a = ap.parse_args(); runs = load(HERE / 'runs.json')['runs']
    new = {r['name']: full(a.eval_root, r['name']) for r in runs}
    out = {'layers': {}, 'clip': {}, 'curves': {}}
    L = ['# 消融结果', '', '成功率（%）。LIBERO 目标域监督训练，不是零样本。', '',
         '## 适配器层数（不增强，种子 42/43/44）', '', '0 层 = 没有交叉注意力，策略收不到任何文字。', '',
         '| 套件 | 层数 | 可训练参数（百万） | 原指令 | 测试换说法 | 原指令：和 8 层的差（同种子） |', '|---' * 6 + '|']
    for s in ('libero_goal', 'libero_object'):
        base = {k: pct(full(a.old_root, '%s_none_s%d' % (s, k)), 'original_rate') for k in SEEDS}
        for n in (8, 4, 2, 0):
            src = {k: full(a.old_root, '%s_none_s%d' % (s, k)) if n == 8 else new['%s_none_L%d_s%d' % (s, n, k)] for k in SEEDS}
            o = {k: pct(v, 'original_rate') for k, v in src.items() if v}
            q = {k: pct(v, 'paraphrase_rate') for k, v in src.items() if v}
            d = {} if n == 8 else {k: o[k] - base[k] for k in o if base[k] is not None}
            par = (load(a.train_root / ('%s_none_L%d_s42' % (s, n)) / 'report.json') or {}).get('trainable_parameters')
            out['layers']['%s/%d' % (s, n)] = {'original': o, 'paraphrase': q, 'difference_from_8': d, 'parameters': par}
            L.append('| %s | %d | %s | %s | %s | %s |' % (s[7:], n, num(par / 1e6 if par else None), ms(list(o.values())), ms(list(q.values())),
                                                       '、'.join('%+.1f' % x for x in d.values()) or '–'))
    L += ['', '## 图像编码器（8 层，种子 42）', '',
          '| 套件 | 条件 | CLIP 原指令 | DINOv2 原指令 | 差（CLIP − DINOv2） | CLIP 换说法 | DINOv2 换说法 |', '|---' * 7 + '|']
    for s in ('libero_spatial', 'libero_object', 'libero_goal'):
        for c in ('none', 'combined'):
            x, y = new['%s_%s_clip_s42' % (s, c)], full(a.old_root, '%s_%s_s42' % (s, c))
            v = [pct(x, 'original_rate'), pct(y, 'original_rate'), pct(x, 'paraphrase_rate'), pct(y, 'paraphrase_rate')]
            out['clip']['%s/%s' % (s, c)] = dict(zip(('clip_original', 'dino_original', 'clip_paraphrase', 'dino_paraphrase'), v))
            L.append('| %s | %s | %s | %s | %s | %s | %s |' % (s[7:], c, num(v[0]), num(v[1]), '–' if None in v[:2] else '%+.1f' % (v[0] - v[1]), num(v[2]), num(v[3])))
    L += ['', '## 学习曲线（种子 42，原指令，初始状态 0–9，每点 100 个回合）', '', '只用来画曲线，没有用来挑选模型。', '',
          '| 运行 | ' + ' | '.join('%d' % u for u in UPDATES) + ' |', '|---' * 5 + '|']
    for r in runs:
        if not r['curve']:
            continue
        row = []
        for u in UPDATES:
            s = full(a.eval_root, '%s@%d' % (r['name'], u))
            if s:
                row.append(pct(s, 'original_rate')); continue
            e = []
            if u == UPDATES[-1] and new[r['name']]:   # 最终模型：取完整评测里相同的 100 个回合
                e = [x for f in (a.eval_root / r['name']).glob('task_*.json') for x in load(f)['episodes'] if x['kind'] == 'original' and x['init_state'] < 10]
            row.append(100 * sum(x['success'] for x in e) / len(e) if e else None)
        out['curves'][r['name']] = dict(zip(map(str, UPDATES), row))
        L.append('| %s | %s |' % (r['name'], ' | '.join(map(num, row))))
    L += ['', '说明：3 个种子只能看趋势，不做显著性结论；CLIP 只有 1 个种子，属于诊断性比较。']
    (a.eval_root / 'results.md').write_text('\n'.join(L) + '\n', encoding='utf-8')
    (a.eval_root / 'results.json').write_text(json.dumps(out, indent=1) + '\n', encoding='utf-8')
    print('\n'.join(L))


if __name__ == '__main__':
    main()

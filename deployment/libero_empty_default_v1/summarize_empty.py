"""汇总空指令评测：每个模型先做成哪个任务、先动哪个物体。用法：python summarize_empty.py <输出文件夹>"""
import json
from pathlib import Path
import sys
TASK = ['中间抽屉', '上层抽屉放碗', '推盘子', '碗放盘子', '碗放炉子', '碗放柜顶', '奶酪放碗', '酒瓶放架', '酒瓶放柜顶', '开炉子']
out = Path(sys.argv[1]); runs = [json.loads(p.read_text(encoding='utf-8')) for p in sorted(out.glob('libero_goal_*/summary.json'))]
lines = ['# 空指令评测', '', '模型 %d / 26 完成。默认任务 = 先做成次数最多的任务，至少 10 个回合才算。' % sum(r['complete'] for r in runs), '',
         '| 模型 | 回合 | 做成任意任务 | 默认任务 | 先做成的任务（次数） | 先动的东西（次数） |', '|---|---|---|---|---|---|']
for r in runs:
    c = {k: v for k, v in r['first_completed_task'].items() if k != 'none'}; best = max(c, key=c.get) if c else None
    tie = best is not None and sorted(c.values())[-2:].count(c[best]) > 1
    d = '并列' if tie else TASK[int(best)] if best is not None and c[best] >= 10 else '不够 10 次'
    lines.append('| %s%s | %d | %d | %s | %s | %s |' % (r['run'].replace('libero_goal_', ''), '' if r['complete'] else '（未完成）', r['episodes'], sum(c.values()), d,
                 '，'.join('%s %d' % (TASK[int(k)], v) for k, v in c.items()) or '无', '，'.join('%s %d' % x for x in r['first_moved'].items())))
text = '\n'.join(lines) + '\n'
(out / 'results.md').write_text(text, encoding='utf-8'); print(text)

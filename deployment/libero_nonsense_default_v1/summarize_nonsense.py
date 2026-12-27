"""汇总两种非指令的评测：每个模型先做成哪个任务、先动哪个物体。用法：python summarize_nonsense.py <输出文件夹>"""
import json
from pathlib import Path
import sys
TASK = ['中间抽屉', '上层抽屉放碗', '推盘子', '碗放盘子', '碗放炉子', '碗放柜顶', '奶酪放碗', '酒瓶放架', '酒瓶放柜顶', '开炉子']
out = Path(sys.argv[1]); runs = [json.loads(p.read_text(encoding='utf-8')) for p in sorted(out.glob('libero_goal_*/summary.json'))]
lines = ['# 两种非指令的评测', '', '模型 %d / 26 完成。每种非指令只有 100 个回合，默认任务以空指令评测（500 个回合）为准，这里只看是否一致。' % sum(r['complete'] for r in runs), '',
         '| 模型 | 指令 | 做成任意任务 | 先做成的任务（次数） | 先动的东西（次数） |', '|---|---|---|---|---|']
for r in runs:
    for t, a in r['first_completed_task'].items():
        c = {k: v for k, v in a.items() if k != 'none'}
        lines.append('| %s%s | %s | %d / %d | %s | %s |' % (r['run'].replace('libero_goal_', ''), '' if r['complete'] else '（未完成）', t, sum(c.values()), sum(a.values()),
                     '，'.join('%s %d' % (TASK[int(k)], v) for k, v in c.items()) or '无', '，'.join('%s %d' % x for x in r['first_moved'][t].items())))
text = '\n'.join(lines) + '\n'
(out / 'results.md').write_text(text, encoding='utf-8'); print(text)

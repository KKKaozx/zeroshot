"""词组实验的进度表。故意不显示任何结果：全部跑完之后再用事先固定的程序分析。用法：python summarize_phrases.py <输出文件夹>"""
import json
from pathlib import Path
import sys
out = Path(sys.argv[1]); runs = [json.loads(p.read_text(encoding='utf-8')) for p in sorted(out.glob('libero_goal_*/summary.json'))]
lines = ['# 词组实验：进度', '', '模型 %d / 20 完成。这里故意不显示结果，等全部跑完再分析。' % sum(r['complete'] for r in runs), '',
         '| 模型 | 任务 | 回合（应为 1755） | 目标核对不一致 | 第一帧最大差 |', '|---|---|---|---|---|']
lines += ['| %s | %d / 10 | %d | %d | %s |' % (r['run'].replace('libero_goal_', ''), r['tasks_done'], r['episodes'], r['goal_check_mismatches'], r['max_frame_diff']) for r in runs]
text = '\n'.join(lines) + '\n'
(out / 'results.md').write_text(text, encoding='utf-8'); print(text)

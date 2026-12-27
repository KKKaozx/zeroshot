"""New evaluator vs the old one on the same instruction and state: success, ticks, eef path and gripper switches must be identical."""
import json, glob, sys
from pathlib import Path
R = Path(__file__).resolve().parents[1]; old = {}
for t in range(10):
    for e in json.load(open(R/('reports/vla_adapter_eval_local/vla_adapter_LIBERO-Goal-Pro/task_%d.json' % t), encoding='utf-8'))['episodes']:
        old[t, 0 if e['kind'] == 'original' else e['text'], e['init_state']] = e
n = bad = 0
for f in sorted(glob.glob(str(R/sys.argv[1]/'state*_task*.jsonl'))):
    for l in open(f, encoding='utf-8'):
        r = json.loads(l); k = r['ids'][0]; txt = int(k.split('text')[1]) if 'text' in k else 0
        o = old[r['task_id'], txt, r['state']]; same = all(o[x] == r[x] for x in ('success', 'ticks', 'eef_path', 'gripper_switches')); n += 1; bad += not same
        if not same or '-v' in sys.argv: print('SAME' if same else 'DIFF', k, r['state'], (o['success'], o['ticks'], o['eef_path']), (r['success'], r['ticks'], r['eef_path']), r['goal_first_tick'], r['moved_m'], r['fixture_moved'])
print(n, 'compared,', bad, 'different')

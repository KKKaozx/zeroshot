"""把 trace 记录的每个回合分到失败环节：碗没被拿起 / 拿起没送到盘子 / 送到盘子旁边没放成 / 成功。
用法：python tools/libero_failure_stages_20261108.py reports/libero_history_check_20261107/B/rollouts_trace
"""
import json, sys
from pathlib import Path
import numpy as np

folder = Path(sys.argv[1]); report = json.loads((folder / 'report.json').read_text())
rows = []
for e in report['episodes']:
    t = np.load(folder / f"trace_{e['demo_id']}.npz")
    bowl, plate, eef = t['bowl'], t['plate'], t['eef']
    z0 = bowl[0, 2]
    reach = float(np.linalg.norm(eef - bowl, axis=1).min())
    lift = float(bowl[:, 2].max() - z0)
    lifted = bowl[:, 2] > z0 + 0.02
    over_plate = float(np.linalg.norm((bowl - plate)[lifted, :2], axis=1).min()) if lifted.any() else None
    final_bp = float(np.linalg.norm((bowl[-1] - plate[-1])[:2]))
    first_lift = int(np.argmax(lifted)) if lifted.any() else None
    grasp_tries = int(((t['gripper_cmd'][1:] > 0) & (t['gripper_cmd'][:-1] <= 0)).sum())
    if e['success']: stage = '5_success'
    elif lift < 0.03: stage = '1_bowl_never_lifted'      # 以碗是否被拿起为准；末端点在碗上方，成功回合最近距离也有 4-6 cm
    elif over_plate is None or over_plate > 0.06: stage = '2_lifted_not_brought_to_plate'
    else: stage = '3_brought_near_plate_not_placed'
    rows.append({'demo': e['demo_id'], 'stage': stage, 'min_eef_bowl_m': round(reach, 3), 'max_lift_m': round(lift, 3),
                 'lifted_min_bowl_plate_xy_m': None if over_plate is None else round(over_plate, 3),
                 'final_bowl_plate_xy_m': round(final_bp, 3), 'final_bowl_z_above_start_m': round(float(bowl[-1, 2] - z0), 3),
                 'first_lift_tick': first_lift, 'close_commands': grasp_tries, 'ticks': e['ticks']})
counts = {}
for r in rows: counts[r['stage']] = counts.get(r['stage'], 0) + 1
out = {'thresholds': {'lift_m': 0.03, 'lifted_flag_m': 0.02, 'over_plate_xy_m': 0.06}, 'counts': dict(sorted(counts.items())), 'episodes': rows}
(folder / 'failure_stages.json').write_text(json.dumps(out, indent=2))
print(json.dumps(out['counts']))
for r in rows: print(r)

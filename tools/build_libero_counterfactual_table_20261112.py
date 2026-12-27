"""四条件实验的反事实指令表（决定 1 = 方案 a，2026-11-12 用户选定）。

对 4 个正式套件的 40 个任务，每个任务列出"在这个场景里做不到"的别的指令（donor）：
- 候选来自全部 40 个任务（不限同一套件）。
- 做不到的判定：donor 任务要动的物体（BDDL :goal 里每个谓词的第一个参数，例如 In milk_1 basket 里的 milk、
  Open wooden_cabinet_1_middle_region 里的 cabinet、Turnon flat_stove_1 里的 stove），在当前场景的 :objects 和 :fixtures 里
  **一个都没有**。只要有一个在，就算"可能做到一部分"，不用。
- 物体按语言里的叫法归类：wooden_cabinet 和 white_cabinet 都算 cabinet，其余按 BDDL 类型（white mug、yellow and white mug 分开）。
- 只看物体是否存在，不看位置关系等更细的情况（计划第 6 节已写明这个限制）。

donor 的文字用原指令（hdf5 里的 language_instruction）。

用法：training_cache/libero_native_env_v1/Scripts/python.exe tools/build_libero_counterfactual_table_20261112.py
输出：reports/libero_counterfactual_table_20261112/counterfactual_table_v1.json 和 table.md
"""
import collections
import glob
import json
from pathlib import Path
import re

import h5py

ROOT = Path(__file__).resolve().parents[1]
BDDL = ROOT / 'training_cache/libero_author_8f1084e/libero/libero/bddl_files'
OUT = ROOT / 'reports/libero_counterfactual_table_20261112'
SUITES = ['libero_spatial', 'libero_object', 'libero_goal', 'libero_10']
CATEGORY = {'wooden_cabinet': 'cabinet', 'white_cabinet': 'cabinet'}


def section(text, name):
    m = re.search(r'\(:' + name + r'\b(.*?)\n\s*\)', text, re.S)
    return m.group(1) if m else ''


def parse(path):
    text = path.read_text(encoding='utf-8')
    inst = {}
    for sec in ('fixtures', 'objects'):
        for line in section(text, sec).splitlines():
            if ' - ' in line:
                left, typ = [x.strip() for x in line.split(' - ')]
                for name in left.split():   # 一行可以有多个同类物体，例如 akita_black_bowl_1 akita_black_bowl_2 - akita_black_bowl
                    inst[name] = typ
    goal = re.search(r'\(:goal(.*)', text, re.S).group(1)
    preds = re.findall(r'\((On|In|Open|Close|Turnon|Turnoff)\s+([^\s\)]+)', goal)
    names = sorted(inst, key=len, reverse=True)

    def typ_of(token):
        for n in names:
            if token == n or token.startswith(n + '_'):
                return inst[n]
        raise ValueError('unknown goal token %s in %s' % (token, path.name))
    moved = sorted({CATEGORY.get(typ_of(arg), typ_of(arg)) for _, arg in preds})
    present = sorted({CATEGORY.get(t, t) for t in inst.values()})
    return {'present': present, 'moved': moved, 'goal_predicates': [' '.join(p) for p in preds]}


def main():
    tasks = []
    for suite in SUITES:
        for i, f in enumerate(sorted(glob.glob('F:/LIBERO/%s/*.hdf5' % suite))):
            with h5py.File(f, 'r') as h:
                instr = json.loads(h['data'].attrs['problem_info'])['language_instruction'].strip()
            stem = Path(f).name[:-len('_demo.hdf5')]
            info = parse(BDDL / suite / (stem + '.bddl'))
            tasks.append(dict(suite=suite, task_index=i, key='%s/%d' % (suite, i), instruction=instr,
                              bddl='bddl_files/%s/%s.bddl' % (suite, stem), **info))
    assert len(tasks) == 40
    for t in tasks:
        assert set(t['moved']) <= set(t['present']), t['key']   # 自己的任务一定做得到
    lines = ['| 任务 | 原指令 | 场景里的物体 | 可用 donor 数（Spatial/Object/Goal/10） |', '|---|---|---|---|']
    for t in tasks:
        donors = [d for d in tasks if d is not t and not set(d['moved']) & set(t['present'])]
        t['donors'] = [{'key': d['key'], 'instruction': d['instruction'], 'moved': d['moved']} for d in donors]
        by = collections.Counter(d['suite'] for d in donors)
        t['donor_count'] = len(donors)
        lines.append('| %s | %s | %s | %d（%s） |' % (t['key'].replace('libero_', ''), t['instruction'], ', '.join(t['present']),
                     len(donors), '/'.join(str(by[s]) for s in SUITES)))
    counts = [t['donor_count'] for t in tasks]
    out = {'format': 'libero-counterfactual-table-v1', 'date': '2026-11-12', 'decision_1': 'scheme a (user, 2026-11-12)',
           'rule': 'donor usable iff none of its moved-object categories (first argument of each BDDL goal predicate) is present in the scene',
           'category_merge': CATEGORY, 'donor_count_min': min(counts), 'donor_count_max': max(counts), 'tasks': tasks}
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / 'counterfactual_table_v1.json').write_text(json.dumps(out, indent=1, ensure_ascii=False) + '\n', encoding='utf-8')
    (OUT / 'table.md').write_text('\n'.join(lines) + '\n', encoding='utf-8')
    print('\n'.join(lines))
    print('donors per task: min %d, max %d' % (min(counts), max(counts)))


if __name__ == '__main__':
    main()

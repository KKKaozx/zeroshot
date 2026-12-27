"""Scene selection rule for the second setting, applied to task definitions only (no policy result):
1. drop a task whose instruction in the BDDL file does not describe its goal (listed by hand below, with the reason);
2. drop a task whose goal contains the complete goal of another task of the scene (doing it would also complete the other one);
3. keep every scene with at least five remaining tasks."""
import json, re, h5py
from pathlib import Path
R = Path(__file__).resolve().parents[1]; S = json.load(open(R/'reports/competing_task_design_20261220/libero90_scenes.json', encoding='utf-8'))
BAD = {('KITCHEN_SCENE2', 'stack the black bowl in the middle on the black bowl at the front'): 'goal stacks it on the bowl at the back',
       ('STUDY_SCENE3', 'pick up the red mug and place it to the right compartment of the caddy'): 'goal is the table area right of the caddy',
       ('STUDY_SCENE3', 'pick up the white mug and place it to the right compartment of the caddy'): 'goal is the table area right of the caddy'}
atoms = lambda g: frozenset(re.findall(r'\((?!And)[^()]+\)', g)); out = {}
used = set()
for s, d in S.items():
    v = [t for t in d['tasks'] if (s, t['lang']) not in BAD]; used |= {k for k in BAD if k[0] == s and any(t['lang'] == k[1] for t in d['tasks'])}
    k = [t for t in v if not any(atoms(u['goal']) < atoms(t['goal']) for u in v)]
    print('%-20s %d -> %d%s' % (s, d['n'], len(k), '   SELECTED' if len(k) >= 5 else ''), '| dropped:', [t['lang'] for t in d['tasks'] if t not in k])
    if len(k) >= 5: out[s] = k
assert used == set(BAD)
F = Path('F:/LIBERO/libero_90'); T = 0
for s, k in out.items():
    n = 0
    for f in F.glob(s+'_*.hdf5'):
        with h5py.File(f, 'r') as h:
            lang = json.loads(h['data'].attrs['problem_info'])['language_instruction'].strip().strip('"')
            stem = f.name[len(s)+1:].replace('_demo.hdf5', '').replace('_', ' ')
            m = [t for t in k if t['lang'] in (lang, stem) or (stem == 'put the middle black bowl on the plate' and t['lang'] == 'put the black bowl in the middle on the plate')]
            if m: assert 'file' not in m[0]; m[0].update(file=f.name, training_instruction=lang, demos=len(h['data']), frames=sum(h['data'][d]['actions'].shape[0] for d in h['data'])); n += m[0]['frames']
    print(s, len(k), 'tasks,', n, 'frames,', [(t['lang'], t.get('demos')) for t in k]); T += len(k)
assert all('file' in t for k in out.values() for t in k)
print('tasks', T, '| demo text differs from BDDL text:', [(t['lang'], t['training_instruction']) for k in out.values() for t in k if t['lang'] != t['training_instruction']]); (R/'reports/competing_task_design_20261220/libero90_selected.json').write_text(json.dumps(out, indent=1), encoding='utf-8')

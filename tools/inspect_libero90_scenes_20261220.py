"""Which LIBERO-90 scenes have several tasks with the same objects and the same initial layout? Text only, no simulation, no policy."""
import collections, re, sys
from pathlib import Path
import json
B = Path(sys.argv[1]); S = collections.defaultdict(list)
def sec(t, name):
    i = t.lower().index('(:'+name); d = 0
    for j in range(i, len(t)):
        d += (t[j] == '(') - (t[j] == ')')
        if d == 0: return ' '.join(t[i:j+1].split())
for f in sorted(B.glob('*.bddl')):
    m = re.match(r'(.*SCENE\d+)_(.*)', f.stem); t = f.read_text(encoding='utf-8')
    S[m[1]].append({'task': m[2].replace('_', ' '), 'lang': re.search(r'\(:language (.*?)\)', t, re.I)[1].strip(), 'goal': sec(t, 'goal'), 'world': tuple(sec(t, s) for s in ('regions', 'fixtures', 'objects')), 'init': sec(t, 'init')})
out = {}
for s, v in S.items():
    worlds = len({x['world'] for x in v}); inits = collections.Counter(x['init'] for x in v)
    print('\n%s: %d tasks, distinct worlds %d, distinct init sections %d' % (s, len(v), worlds, len(inits)))
    for x in v: print('   ', x['lang'], '| init', list(inits).index(x['init']), '|', x['goal'][7:])
    if len(inits) > 1:
        sets = [set(re.findall(r'\([A-Za-z][^()]*\)', i)) for i in inits]; c = set.intersection(*sets); print('    init differences:', [sorted(z-c) for z in sets])
    out[s] = {'n': len(v), 'worlds': worlds, 'inits': len(inits), 'tasks': [{k: x[k] for k in ('lang', 'goal')} for x in v]}
p = Path(__file__).resolve().parents[1]/'reports/competing_task_design_20261220/libero90_scenes.json'; p.parent.mkdir(exist_ok=True); p.write_text(json.dumps(out, indent=1), encoding='utf-8')

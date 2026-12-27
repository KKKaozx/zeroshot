"""Development look, continued: exact trained nouns only; grouped by the task that was meant and by whether the trained VERB is also there. Saved data, not a test."""
import json, glob, re, sys
from collections import Counter, defaultdict
sys.path.insert(0,'tools'); from noun_test_look_20261226 import nouns
part=re.compile(r'\b(cheese|wine|bottle|cream|hot plate|pot|bowls)\b')
g=defaultdict(lambda: defaultdict(list))
for src in ('formal_vla_para_20261220','formal_vla_phrase_v2_20261225'):
    for f in glob.glob(f'reports/{src}/state*_task*.jsonl'):
        for l in open(f,encoding='utf-8'):
            e=json.loads(l); t=e['text'].lower(); k=nouns(t)
            if len(k)!=1: continue
            rest=t.replace(k[0],'')
            if re.search(r'\b(cheese|wine|bottle|cream|hot)\b',rest): continue          # a second noun is half recognisable
            verb='Q' if t.strip().endswith('?') else 'put' if re.search(r'\bput\b',rest) else 'open' if re.search(r'\bopen\b',rest) else 'push' if re.search(r'\bpush\b',rest) else 'turn on' if 'turn on' in rest else 'other'
            o=sorted((x,int(a)) for a,x in e['goal_first_tick'].items() if x and x>0); did=e['task_id'] if e['success'] else (o[0][1] if o else -1)
            g[k[0]][verb,e['task_id']].append((t,did))
for k,v in g.items():
    print('\n##',k,Counter(d for x in v.values() for _,d in x).most_common())
    for c,x in sorted(v.items()): print('   verb %-8s meant %d | sentences %3d |'%(c+()  if 0 else (c[0],c[1],len({t for t,_ in x}))),dict(Counter(d for _,d in x).most_common()),sorted({t for t,_ in x})[:3])

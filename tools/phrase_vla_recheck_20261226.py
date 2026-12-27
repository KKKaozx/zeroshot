"""Independent recheck and description (exploratory, after the frozen analysis) of the VLA-Adapter phrase test."""
import json, glob
from collections import Counter, defaultdict
S={q['id']:q for q in json.load(open('reports/phrase_test_20261225/sentences_v2.json',encoding='utf-8'))}
R=[]
for f in glob.glob('reports/formal_vla_phrase_v2_20261225/state*_task*.jsonl'):
    for l in open(f,encoding='utf-8'):
        e=json.loads(l); q=S[int(e['ids'][0][1:])]
        o=sorted((t,int(k)) for k,t in e['goal_first_tick'].items() if t and t>0 and int(k)!=q['task'])
        did=q['task'] if e['success'] else (o[0][1] if o else -1)
        R.append(dict(q,ok=e['success'],did=did,state=e['state'],pred=did in q['predicted'],d5=did==5))
print(len(R),len({r['id'] for r in R}))
def tab(title,rows,keys,vals,dids=False):
    print('\n'+title); g=defaultdict(list)
    for r in rows: g[tuple(str(r[k]) for k in keys)].append(r)
    for k in sorted(g): print('  ',' | '.join(k),' n=%d '%len(g[k]),'  '.join('%s %.0f%%'%(v,100*sum(r[v] for r in g[k])/len(g[k])) for v in vals), dict(Counter(r['did'] for r in g[k]).most_common()) if dids else '')
p=lambda c:[r for r in R if r['part'].startswith(c)]
tab('A/C predicted, own success',p('A')+p('C'),['part','phrase','version'],['pred','ok'])
tab('plain',p('plain'),['task'],['ok','d5'])
tab('A by task',p('A'),['task','version'],['pred','ok'],1)
tab('A owned sentences',[r for r in p('A') if r['version']=='owned'],['task','text'],['pred','ok'],1)
tab('B',p('B'),['task','version','text'],['ok','d5'],1)
tab('D by task',p('D'),['task','version'],['d5','ok'],1)
tab('D sentences',p('D'),['task','version','text'],['d5','ok'],1)
tab('C by task',p('C'),['task','part'],['ok','d5'],1)
tab('C total',p('C'),['part'],['ok','d5'],1)

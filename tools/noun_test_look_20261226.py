"""Development look (saved data, all seen before): sentences in which EXACTLY ONE scene noun of LIBERO-Goal appears. What did VLA-Adapter do? Not a test."""
import json, glob, re
from collections import Counter, defaultdict
N={'bowl':r'bowls?','plate':r'plates?','stove':r'stove','cabinet':r'cabinet','cream cheese':r'cream cheese','wine bottle':r'wine bottle','rack':r'rack','drawer':r'drawers?'}
def nouns(t): return [k for k,p in N.items() if re.search(r'\b(?:%s)\b'%p,t.lower())]
if __name__=='__main__':
    g=defaultdict(lambda: defaultdict(list)); two=defaultdict(Counter)
    for src in ('formal_vla_para_20261220','formal_vla_phrase_v2_20261225'):
        for f in glob.glob(f'reports/{src}/state*_task*.jsonl'):
            for l in open(f,encoding='utf-8'):
                e=json.loads(l); k=nouns(e['text']); o=sorted((t,int(a)) for a,t in e['goal_first_tick'].items() if t and t>0)
                did=e['task_id'] if e['success'] else (o[0][1] if o else -1)
                if len(k)<2: g[src[11:15],k[0] if k else 'none'][e['task_id'],e['text']].append(did)
    for (s,k),v in sorted(g.items(),key=lambda x:(x[0][1],x[0][0])):
        c=Counter(d for x in v.values() for d in x); print('\n##',k,s,'sentences',len(v),'episodes',sum(c.values()),'did',c.most_common())
        by=defaultdict(Counter); [by[t].update(x) for (t,_),x in v.items()]; [print('   meant',t,dict(c.most_common()),'e.g.',[x for (tt,x) in v if tt==t][:3]) for t,c in sorted(by.items())]

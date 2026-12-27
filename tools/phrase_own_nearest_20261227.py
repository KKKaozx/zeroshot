"""Exploratory: own policy, is the task that is nearest in the frozen CLIP text features the one that is performed? By sentence part."""
import json,collections,numpy as np,runpy,io,contextlib
from pathlib import Path
R=Path(__file__).resolve().parents[1]; C=np.load(R/'reports/phrase_test_20261225/clip_text_v2.npz')['cos']
S={q['id']:q for q in json.load(open(R/'reports/phrase_test_20261225/sentences_v2.json',encoding='utf-8'))}; ids=sorted(S); assert ids==list(range(705))
with contextlib.redirect_stdout(io.StringIO()): D=runpy.run_path(str(R/'tools/phrase_own_recheck_20261227.py'))['D']
for c in('none','paraphrase'):
    w=collections.defaultdict(list)
    for s in range(42,52):
        for i,t,ok,did in D[c,s]: w[i].append((ok,did))
    print('\n',c); g=collections.defaultdict(list)
    for i in w:
        q=S[i]; n=int(C[i].argmax()); own=n==q['task']; g[q['part'],q['phrase'],q['version'],'nearest own' if own else 'nearest PREDICTED' if n in q['predicted'] else 'nearest other'].append((np.mean([x[0] for x in w[i]]),np.mean([x[1]==n and not own for x in w[i]]),C[i,n]-C[i,q['task']],i))
    for k,v in sorted(g.items()): print('  %-70s %3d sentences  own success %4.1f%%  does the nearest other task %4.1f%%  lead of the nearest %.3f'%(' | '.join(k),len(v),100*np.mean([x[0] for x in v]),100*np.mean([x[1] for x in v]),np.mean([x[2] for x in v])))
    if c=='none':
        for k,v in g.items():
            if k[3]!='nearest own' and k[0][0]=='C': [print('     ',S[x[3]]['text'],'->',int(C[x[3]].argmax()),'lead %.3f'%x[2],'goes there %.0f%%'%(100*x[1])) for x in v[:6]]
    # controls of part A whose nearest is the cabinet
    [print('   A:',S[i]['text'],'lead %.3f'%(C[i].max()-C[i,S[i]['task']]),'goes there %.0f%%'%(100*np.mean([x[1]==int(C[i].argmax()) for x in w[i]]))) for i in w if S[i]['part'][0]=='A' and S[i]['version']!='owned' and int(C[i].argmax())!=S[i]['task']]

"""Labeller 1 (word rules), fixed BEFORE any LIBERO-Para rollout or margin.
Definition used by both labellers: a paraphrase is ambiguous if it can reasonably be read as asking for more than one of the ten Goal tasks,
or if it does not identify any one of them.
Rule 1 generic_object : in the two "on top of the cabinet" tasks (bowl, wine bottle) the object is named only by container / vessel / receptacle.
Rule 2 storage_unit   : in the two wine bottle tasks the destination is called "storage unit", a phrase used for both the rack and the cabinet.
Rule 3 part_missing   : the sentence does not name the object, or does not name the destination (word lists below)."""
import json, re, collections, hashlib
from pathlib import Path
P = Path(__file__).resolve().parents[1]/'deployment/vla_adapter_para_v1'
D = json.load(open(P/'para_texts.json', encoding='utf-8'))
BOWL = r'bowl|basin|pot|pan|cup'; GEN = r'container|vessel|receptacle'; CAB = r'cabinet|cupboard|sideboard|locker|closet|pantry|storage|hutch|console|dresser|chest'
WINE = r'wine|bottle|liquor|liquo|beverage|drink|carafe|decanter|jug|flask|alcohol|sake|alhocol'
STOVE = r'stove|stovetop|cooktop|cooker|range|burner|hotplate|hob|cooking|hot plate|heating|appliance'
RACK = r'rack|stand|holder|shelf|support|storage|display'
OBJ = {0: r'middle', 1: BOWL+'|'+GEN, 2: r'plate|platter|saucer|dinnerware|tray', 3: BOWL+'|'+GEN, 4: BOWL+'|'+GEN, 5: BOWL+'|'+GEN,
       6: r'cheese|spread|dairy|ingredient', 7: WINE+'|'+GEN, 8: WINE+'|'+GEN, 9: STOVE}
DST = {0: r'middle', 1: r'top', 2: r'front', 3: r'plate|platter|tray|dish', 4: STOVE, 5: CAB, 6: BOWL+'|'+GEN, 7: RACK, 8: CAB, 9: STOVE}
has = lambda rx, s: re.search(r'\b(%s)s?\b' % rx, s) is not None
out = {}
for p in D['paraphrases']:
    s = p['text'].lower(); t = p['task_id']; f = []
    o = re.sub(r'top receptacle', 'top', s) if t == 1 else s
    if t == 5 and has(GEN, o) and not has(BOWL, o): f.append('generic_object')
    if t == 8 and has(GEN, s) and not has(WINE, s): f.append('generic_object')
    if t in (7, 8) and 'storage unit' in s: f.append('storage_unit')
    if not has(OBJ[t], o) or not has(DST[t], s): f.append('part_missing')
    if f: out[p['id']] = f
T = {p['id']: p for p in D['paraphrases']}
c = collections.Counter(x for v in out.values() for x in v); print(len(out), 'flagged', dict(c)); print('per task', sorted(collections.Counter(T[k]['task_id'] for k in out).items()))
import random; random.seed(0)
for r in c:
    for t in range(10):
        a = sorted({T[k]['text'] for k, v in out.items() if r in v and T[k]['task_id'] == t})
        if a: print(r, t, len(a), ' | '.join(a if r == 'part_missing' else random.sample(a, min(4, len(a)))))
(P/'ambiguous_list.json').write_text(json.dumps({'rules': __doc__, 'fixed_on': '2026-12-20, before any LIBERO-Para rollout or margin', 'flags': out}, indent=0, ensure_ascii=False), encoding='utf-8')
print(hashlib.sha256((P/'ambiguous_list.json').read_bytes()).hexdigest())

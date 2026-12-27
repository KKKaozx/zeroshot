"""Saved LIBERO-Para data of VLA-Adapter, looked at AFTER the results were known (teacher email 18): is the default task (bowl on the cabinet) tied to the WORD bowl?"""
import collections, importlib.util, json, re, sys
from pathlib import Path
import numpy as np
sys.dont_write_bytecode = True
R = Path(__file__).resolve().parents[1]; src = (R/'tools/shared_object_look_20261225.py').read_text(encoding='utf-8').split("T = np.array([r['task'] for r in rows])")[0]; exec(src.replace('Path(__file__)', "Path(r'%s')" % __file__))
T = np.array([r['task'] for r in rows]); K = np.array([r['kind'] for r in rows]); bowl = np.array([bool(re.search(r'\bbowls?\b', r['text'].lower())) for r in rows]); ko = np.array([bool(r['ko']) for r in rows]); kp = np.array([bool(r['kp']) for r in rows]); d5 = dest == 5; n = K != 'act'
print('nouns changed or both changed; cells: default / failed / sentences'); out = {}
for t in (1, 2, 3, 4, 6, 7, 8):
    for o, p in ((1, 1), (1, 0), (0, 1), (0, 0)):
        for b in (True, False):
            m = (T == t) & n & (ko == bool(o)) & (kp == bool(p)) & (bowl == b)
            if m.sum(): out['%d|object %s|place %s|word bowl %s' % (t, 'kept' if o else 'new', 'kept' if p else 'new', b)] = [int((m & d5).sum()), int((m & fail).sum()), int(m.sum())]; print('task %d  object %-4s place %-4s  word bowl %-5s  %3d / %3d / %3d   default among failed %3.0f%%  among all %3.0f%%' % (t, 'kept' if o else 'new', 'kept' if p else 'new', b, (m & d5).sum(), (m & fail).sum(), m.sum(), 100*(m & d5).sum()/max(1, (m & fail).sum()), 100*(m & d5).sum()/m.sum()))
(R/'reports/phrase_test_20261225/bowl_word_saved_data.json').write_text(json.dumps(out, indent=1))

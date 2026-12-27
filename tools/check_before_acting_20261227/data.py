"""Sentences, trained instructions and folders for the check before acting. Reads no outcome."""
import collections, json, re
from pathlib import Path
import numpy as np
R = Path(__file__).resolve().parents[2]; O = R/'reports/check_before_acting_20261227'; read = lambda p: json.loads((R/p).read_text(encoding='utf-8'))
clean = lambda s: ' '.join(s.lower().split())      # both models change the sentence to small letters
def vla():
    """[(id, task, text)], the ten instructions, first image of each (sentence, state), saved first chunks [n, 5, 8, 7]"""
    S = np.load(R/'reports/para_prediction_20261222/sims.npz'); C = np.load(R/'reports/default_explanation_20261223/para_chunks.npz'); ix = {k: i for i, k in enumerate(S['key'])}
    return [(str(k), int(t), str(S['text'][ix[k]])) for k, t in zip(C['key'], C['task'])], [o['text'] for o in read('deployment/vla_adapter_para_v1/para_texts.json')['originals']], C['frame'], C['E']
def mini():
    """tasks (31), trained instructions of each scene {scene: [(goal number, text)]}, sentences of C, U and X with their environment and states"""
    sel = read('reports/competing_task_design_20261220/libero90_selected.json'); tasks = [dict(scene=s, name=t['file'].replace('_demo.hdf5', ''), text=t['training_instruction']) for s, v in sel.items() for t in v]; first = {}; TR = collections.defaultdict(list)
    for i, t in enumerate(tasks): first.setdefault(t['scene'], i); TR[t['scene']].append((i, t['text']))
    n = 31      # the three other trained tasks of these scenes, numbered as in deployment/minivla_test_v1/run_test.py
    for s in sel:
        for f in sorted((R/'training_cache/libero_author_8f1084e/libero/libero/bddl_files/libero_90').glob(s+'_*.bddl')):
            if f.stem not in {t['name'] for t in tasks}: TR[s].append((n, f.stem[len(s)+1:].replace('_', ' '))); tasks.append(dict(scene=s, name=f.stem, text=TR[s][-1][1])); n += 1
    assert n == 34; Q = [dict(id=q['id'], part='C', scene=q['scene'], task=q['task'], unit=q['task'], env=q['task'], states=[0, 1, 2], text=q['text']) for q in read('reports/minivla_sentences_20261226/sentences_v3.json') if q['part'] == 'C']; new = {}
    X = read('reports/minivla_requests_20261226/requests.json')
    for q in X:
        if q['part'] == 'U': new.setdefault((q['scene'], q['request']), 100+len(new))
    un = {}
    for q in X:
        if q['part'] in 'UX': k = (q['scene'], q['request']); Q.append(dict(id=q['id'], part=q['part'], scene=q['scene'], task=new.get(k) if q['part'] == 'U' else None, unit=un.setdefault((q['part'], *k), len(un)), env=first[q['scene']], states=list(range(5)), text=q['text']))
    return tasks, dict(TR), Q
def rows(name):
    f = O/name; return [json.loads(l) for l in f.read_text(encoding='utf-8').splitlines()] if f.exists() else []

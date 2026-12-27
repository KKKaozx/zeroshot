"""Main ambiguity list after the human labels (rules fixed in human_labels_20261221.py). Uses no outcome and no predictor.
Word rules, plus all 'storage unit' sentences of tasks 7 and 8. Writes human/result.json and human/main_ambiguous_list.json"""
import collections, hashlib, json, sys
import human_labels_20261221 as h
F = h.H/'answers_human.txt'; out = h.score(F); g = h.read(F)
cells = collections.defaultdict(list); [cells['rules %s, qwen %s' % (r['rules'], r['qwen'])].append(len(g[r['n']]) != 1) for r in h.K['rows']]
cells = {k: [sum(v), len(v)] for k, v in sorted(cells.items())}; print(cells)
assert out['rules'][0] > out['qwen'][0] and out['rules'][0] >= .40 and out['storage_unit_T7'][2] and out['storage_unit_T8'][2]
flags = json.load(open(h.A/'ambiguous_list.json', encoding='utf-8'))['flags']; P = {}
for p in json.load(open(h.A/'para_texts.json', encoding='utf-8'))['paraphrases']:
    k = (p['task_id'], ' '.join(p['text'].lower().split())); P.setdefault(k, [False, False]); P[k][0] |= p['id'] in flags; P[k][1] |= k[0] in (7, 8) and 'storage unit' in k[1]
print('distinct', len(P), 'word rules', sum(a for a, b in P.values()), 'storage unit', sum(b for a, b in P.values()), 'added by it', sum(b and not a for a, b in P.values()))
for t in range(10): v = [x for k, x in P.items() if k[0] == t]; print('task', t, 'all', len(v), 'left after exclusion', sum(not (a or b) for a, b in v))
(h.H/'result.json').write_text(json.dumps({'date': '2026-12-21', 'answers_sha256': hashlib.sha256(F.read_bytes()).hexdigest(), 'kappa_and_storage': out, 'cells_person_ambiguous': cells}, indent=1), encoding='utf-8')
(h.H/'main_ambiguous_list.json').write_text(json.dumps([{'task_id': k[0], 'text': k[1], 'word_rules': a, 'storage_unit': b} for k, (a, b) in sorted(P.items()) if a or b], indent=0), encoding='utf-8')

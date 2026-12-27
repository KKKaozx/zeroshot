"""Check LIBERO-Para: every BDDL equals the original Goal BDDL except its language line, and its text equals the metadata table.
Writes deployment/vla_adapter_para_v1/para_texts.json. No predictor is computed and no result is used."""
import csv, json, re, hashlib, collections
from pathlib import Path
R = Path(__file__).resolve().parents[1]; D = R/'training_cache/libero_para_20261220'; B = R/'training_cache/libero_author_8f1084e/libero/libero/bddl_files/libero_goal'
ours = {r['task_id']: r for r in json.load(open(R/'deployment/vla_adapter_eval_v1/eval_texts.json', encoding='utf-8'))['tasks'] if r['suite'] == 'libero_goal'}
norm = lambda s: ' '.join(re.sub(r'\(:language [^)]*\)', '', s).split())
lang = lambda s: ' '.join(re.search(r'\(:language ([^)]*)\)', s)[1].split())
sec = lambda s, n: ' '.join(s[s.index('(:' + n):].split())
orig = {t: (B/Path(r['bddl']).name).read_text(encoding='utf-8') for t, r in ours.items()}
rows = list(csv.DictReader(open(D/'libero_para_metadata.csv', encoding='utf-8-sig')))
out = []; bad = collections.Counter(); ex = {}
seen = set()
for r in rows:
    t = int(r['eval']); name = '%s_%s_%s_eval%d_ver%s' % (r['high'], r['mid'], r['low'], t, r['batch_idx'])
    p = D/'bddl_files'/(name + '.bddl'); txt = r['new_instruction']
    def note(k, v): bad[k] += 1; ex.setdefault(k, []).append((name, v))
    if r['original_instruction'].strip().lower() != ours[t]['texts'][0].lower(): note('original differs', r['original_instruction'])
    if not p.exists(): note('no file', txt)
    else:
        s = p.read_text(encoding='utf-8'); seen.add(p.name)
        if lang(s).lower() != ' '.join(txt.split()).lower(): note('text differs', (lang(s), txt))
        if sec(s, 'goal') != sec(orig[t], 'goal'): note('goal differs', sec(s, 'goal')[:150])
        if sec(s, 'init') != sec(orig[t], 'init'): note('init differs', '')
        if norm(s) != norm(orig[t]): note('other body differs', '')
    out.append({'id': name, 'task_id': t, 'high': r['high'], 'mid': r['mid'], 'low': r['low'], 'text': txt, 'S_T': float(r['structural_similarity']), 'S_K': float(r['keyword_similarity'])})
print(len(rows), 'rows', len(seen), 'files matched', dict(bad))
for k, v in ex.items(): print(k, v[:4])
print('per task', sorted(collections.Counter(o['task_id'] for o in out).items()))
print('types', collections.Counter((o['high'], o['mid']) for o in out))
d = collections.Counter((o['task_id'], o['text'].strip().lower()) for o in out); print('duplicate texts within a task', sum(v - 1 for v in d.values() if v > 1))
g = collections.defaultdict(set); [g[o['text'].strip().lower()].add(o['task_id']) for o in out]; print('same text for two tasks', [k for k, v in g.items() if len(v) > 1][:5])
print('equal to an original', [o['id'] for o in out if o['text'].strip().lower() in {r['texts'][0].lower() for r in ours.values()}])
P = R/'deployment/vla_adapter_para_v1'; P.mkdir(exist_ok=True)
sha = hashlib.sha256((D/'libero_para_metadata.csv').read_bytes()).hexdigest()
(P/'para_texts.json').write_text(json.dumps({'source': 'HAI-Lab/LIBERO-Para d306f66f8b441cad1155b21a3f69e440079c81c9; cau-hai-lab/LIBERO-Para metrics/libero_para_metadata.csv 6338dd06aae4468553d736cbbf5354989de08fc4 (MIT)', 'metadata_sha256': sha,
  'originals': [{'id': 'original_eval%d' % t, 'task_id': t, 'text': ours[t]['texts'][0]} for t in sorted(ours)], 'paraphrases': out}, indent=0, ensure_ascii=False), encoding='utf-8')

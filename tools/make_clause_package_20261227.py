"""Derive deployment/libero_clause_test_v1 from the finished phrase test package v2. The evaluation program changes only in: which sentences, states and tasks are run, which films are saved, names and comments."""
import json, shutil, hashlib, difflib
from pathlib import Path
A = Path('deployment/libero_phrase_test_v2'); D = Path('deployment/libero_clause_test_v1'); assert not D.exists(), 'exists'
shutil.copytree(A, D, ignore=shutil.ignore_patterns('__pycache__', '.*', 'SHA256SUMS')); (D/'evaluate_phrases.py').rename(D/'evaluate_clause.py'); (D/'summarize_phrases.py').rename(D/'summarize_clause.py'); (D/'phrase_ids.json').unlink(); (D/'README.md').unlink()
def edit(f, reps):
    t = (D/f).read_text(encoding='utf-8')
    for a, b in reps: assert a in t, (f, a); t = t.replace(a, b)
    (D/f).write_bytes(t.encode())
t = (D/'evaluate_clause.py').read_text(encoding='utf-8'); i = t.index('1. 回合：'); j = t.index('   随机种子只由'); k = t.index('"""词组实验'); 
t = '"""从句检验（2026-12-27）：docs/CLAUSE_TEST_PROTOCOL_20261227_en.md。只评测，不训练。由词组实验 v2 的评测程序改来，只改了跑哪些句子、状态和任务，以及存哪些动图。\n\n1. 回合：clause_ids.json 里的 90 句，任务 3、4、7，每句用初始状态 25..34，每个模型 900 个回合。\n'+t[j:]
(D/'evaluate_clause.py').write_bytes(t.encode())
edit('evaluate_clause.py', [
    ("LONG_TASKS = (3, 4, 5, 7, 8)\nRULE = 'phrase test: parts A, B and plain sentences of tasks 3, 4, 5, 7, 8 on states 25-34; other sentences on states 25-27'", "RUN_TASKS = (3, 4, 7)\nRULE = 'clause test: 90 sentences of tasks 3, 4, 7 on states 25-34'"),
    ("    return STATES_LONG if q['part'][0] in 'AB' or (q['part'] == 'plain' and q['task'] in LONG_TASKS) else STATES_SHORT", "    return STATES_LONG"),
    ("# 每个词组、每个版本只留一句", "# 每种顺序、每个版本只留一句"), ("phrase_ids", "clause_ids"), ("'EVAL phrase test'", "'EVAL clause test'"),
    ("                raise ValueError('原指令的文字编码和训练时不同（差 %.2g）: %s' % (diff, t['instruction']))\n", "                raise ValueError('原指令的文字编码和训练时不同（差 %.2g）: %s' % (diff, t['instruction']))\n        tasks_meta = [t for t in tasks_meta if t['task_id'] in RUN_TASKS]   # 十条原指令都核对过，只跑有句子的任务\n"),
    ("ep['version'] == 'owned'", "ep['version'] != 'control'")])
edit('summarize_clause.py', [('词组实验的进度表', '从句检验的进度表'), ('summarize_phrases.py', 'summarize_clause.py'), ('# 词组实验：进度', '# 从句检验：进度'), ('应为 2535', '应为 900'), ('%d / 10 |', '%d / 3 |')])
N = [('libero_phrase_test_v2', 'libero_clause_test_v1')]; M = [('libero-phrase-test-v2', 'libero-clause-test-v1')]
edit('check.sh', N+[('evaluate_phrases.py', 'evaluate_clause.py')])
edit('job.sh', N+M+[('evaluate_phrases.py', 'evaluate_clause.py'), ('summarize_phrases.py', 'summarize_clause.py'), ('PHRASE TEST GROUP', 'CLAUSE TEST GROUP'), ('--time=11:00:00', '--time=06:00:00'), ('--max-seconds 36000', '--max-seconds 14400'), ('10 小时后', '4 小时后')])
edit('submit_next.sh', N+M+[('词组实验', '从句检验'), ('phr-g', 'cls-g'), ('phrase-test-v2-g', 'clause-test-v1-g')])
(D/'README.md').write_bytes('''# 从句检验（2026-12-27）

方案和预测：`docs/CLAUSE_TEST_PROTOCOL_20261227_en.md`。只评测，不训练。

- 20 个 LIBERO-Goal 模型 = 不增强 / 换说法 x 种子 42-51。每个模型 90 句、900 个回合（任务 3、4、7，状态 25-34）。
- 10 个作业，每个作业一个种子的两个模型，两个进程同时跑，约 2 小时（按词组实验的实测速度估计）。
- 输出：`runs/libero-clause-test-v1/`。`results.md` 只有进度，不显示结果。

用法：`bash check.sh`（看到 CHECK OK）-> `bash submit_next.sh`（要运行两次以上：每人最多 5 个作业）。
'''.encode())
from transformers import CLIPTokenizer
tok = CLIPTokenizer.from_pretrained(str(next(Path('D:/ntu_related/dissertation/hf_cache/models--openai--clip-vit-large-patch14/snapshots').iterdir())), local_files_only=True)
src = Path('reports/clause_test_20261227/sentences.json'); h = hashlib.sha256(src.read_bytes()).hexdigest(); assert h in Path('reports/clause_test_20261227/frozen_protocol.txt').read_text(encoding='utf-8')
P = [dict(id=q['id'], part=q['order'], version=q['version'], phrase='on top of', task=q['task'], carrier=q['carrier'], text=q['text'], predicted=q['predicted'], ids=tok(q['text'])['input_ids']) for q in json.loads(src.read_text(encoding='utf-8'))]; assert len(P) == 90 and max(len(q['ids']) for q in P) <= 77
old = {q['text']: q['ids'] for q in json.loads((A/'phrase_ids.json').read_text(encoding='utf-8'))['sentences']}; x = 'now put the bowl onto the plate'; assert tok(x)['input_ids'] == old[x]
(D/'clause_ids.json').write_text(json.dumps({'source': src.as_posix(), 'source_sha256': h, 'sentences': P}, ensure_ascii=False), encoding='utf-8', newline='\n')
for p in D.rglob('*'):
    if p.is_file() and p.suffix in ('.sh', '.py', '.md') and 'vendor' not in p.parts:
        for w in ('phrase_test', 'phrase-test', 'phrases.py', 'phr-g', 'LONG_TASKS'): assert w not in p.read_text(encoding='utf-8'), (p, w)
for a, b in (('evaluate_phrases.py', 'evaluate_clause.py'), ('job.sh', 'job.sh'), ('submit_next.sh', 'submit_next.sh')): print('\n'.join(l for l in difflib.unified_diff((A/a).read_text(encoding='utf-8').splitlines(), (D/b).read_text(encoding='utf-8').splitlines(), a, b, lineterm='', n=0)))
print('built; longest sentence', max(len(q['ids']) for q in P), 'tokens')

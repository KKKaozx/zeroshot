"""Derive deployment/libero_phrase_test_v2 from version 1 (never run): plus the 260 sentences with the clause before the command. The evaluation program changes only in its comments, counts and names."""
import json, shutil, hashlib
from pathlib import Path
A = Path('deployment/libero_phrase_test_v1'); D = Path('deployment/libero_phrase_test_v2'); assert not D.exists(), 'exists'
shutil.copytree(A, D, ignore=shutil.ignore_patterns('__pycache__', '.*', 'SHA256SUMS'))
def edit(f, reps):
    t = (D/f).read_text(encoding='utf-8')
    for a, b in reps: assert a in t, (f, a); t = t.replace(a, b)
    (D/f).write_bytes(t.encode())
edit('evaluate_phrases.py', [('docs/PHRASE_TEST_PROTOCOL_20261225_en.md。', 'docs/PHRASE_TEST_PROTOCOL_20261225_en.md，修改见 docs/PHRASE_TEST_NOTE_20261225_zh.md。'), ('里的 375 句（普通句、A 位置词组、B 反方向、C 动作词组；', '里的 635 句（普通句、A 位置词组、B 反方向、C 动作词组、C2 从句在前；'), ('每个模型 1,755 个回合', '每个模型 2,535 个回合')])
for f in ('job.sh', 'check.sh', 'submit_next.sh'): edit(f, [('libero_phrase_test_v1', 'libero_phrase_test_v2')]+([] if f == 'check.sh' else [('libero-phrase-test-v1', 'libero-phrase-test-v2')])+([('phrase-test-g', 'phrase-test-v2-g')] if f == 'submit_next.sh' else []))
edit('summarize_phrases.py', [('应为 1755', '应为 2535')])
edit('README.md', [('# 词组实验（2026-12-25）', '# 词组实验，第二版（2026-12-25，按第 18 封邮件修改；第一版没有运行过，不再使用）'), ('PROTOCOL_20261225_en.md`。', 'PROTOCOL_20261225_en.md`；修改：`docs/PHRASE_TEST_NOTE_20261225_zh.md`。'), ('375 句、1,755 个回合', '635 句、2,535 个回合'), ('约 5-6 小时', '约 7-8 小时'), ('libero-phrase-test-v1', 'libero-phrase-test-v2')])
from transformers import CLIPTokenizer
tok = CLIPTokenizer.from_pretrained(str(next(Path('D:/ntu_related/dissertation/hf_cache/models--openai--clip-vit-large-patch14/snapshots').iterdir())), local_files_only=True)
src = Path('reports/phrase_test_20261225/sentences_v2.json'); h = hashlib.sha256(src.read_bytes()).hexdigest(); old = json.loads((A/'phrase_ids.json').read_text(encoding='utf-8'))['sentences']
P = [dict({k: q[k] for k in ('id', 'part', 'version', 'phrase', 'task', 'carrier', 'text', 'predicted')}, ids=tok(q['text'])['input_ids']) for q in json.loads(src.read_text(encoding='utf-8')) if q['part'][0] != 'D']; assert len(P) == 635 and P[:375] == old and max(len(q['ids']) for q in P) <= 77
(D/'phrase_ids.json').write_text(json.dumps({'source': src.as_posix(), 'source_sha256': h, 'sentences': P}, ensure_ascii=False), encoding='utf-8', newline='\n')
for p in D.rglob('*'):
    if p.is_file() and p.suffix in ('.sh', '.py', '.md') and 'vendor' not in p.parts: assert 'phrase_test_v1' not in p.read_text(encoding='utf-8') and 'phrase-test-v1' not in p.read_text(encoding='utf-8'), p
print('built; first 375 sentences identical; longest', max(len(q['ids']) for q in P))

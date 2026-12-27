"""Derive deployment/libero_phrase_test_v1 from the verified non-instruction package: the 375 sentences of parts plain, A, B, C on states not used with paraphrases."""
import json, shutil, hashlib
from pathlib import Path
S = Path('deployment/libero_nonsense_default_v1'); T10 = Path('deployment/libero_ten_seeds_eval_v1'); D = Path('deployment/libero_phrase_test_v1'); assert not D.exists(), 'exists'
shutil.copytree(S, D, ignore=shutil.ignore_patterns('__pycache__', '.*', 'SHA256SUMS', 'evaluate_nonsense.py', 'summarize_nonsense.py', 'README.md', 'groups.json', 'para_ids.json'))
s = (S/'evaluate_nonsense.py').read_text(encoding='utf-8')
def r(a, b, n=1):
    global s
    assert s.count(a) == n, (s.count(a), a); s = s.replace(a, b)
def cut(a, b, new):
    global s
    assert s.count(a) == 1, a; i = s.index(a); j = s.index(b, i); s = s[:i]+new+s[j:]
i = s.index('"""'); j = s.index('"""', i+3)
s = s[:i]+'''"""词组实验（2026-12-25）：docs/PHRASE_TEST_PROTOCOL_20261225_en.md。只评测，不训练。

1. 回合：phrase_ids.json 里的 375 句（普通句、A 位置词组、B 反方向、C 动作词组；D 组只在 VLA-Adapter 上测）。
   每句在自己任务的场景里跑。A、B 和任务 3、4、5、7、8 的普通句用初始状态 25..34，其余用 25..27，每个模型 1,755 个回合。
   随机种子只由任务和初始状态决定，所以同一状态上所有句子、所有模型都用同样的随机数。
   和十个种子的评测一样：自己的任务成功或满 300 步时结束。记录十个目标各自第一次成立的步数、哪个物体在第几步动了。
2. 不跑回合的部分（outputs_<任务>.npz，只作补充，不做检验）：状态 25..27 的第一帧上，十条原指令 + 本任务的句子：
   gram = 适配器输出两两内积；chunk = 第一段动作。
每个任务的结果单独存，中断后重跑会跳过已完成的任务。

本机小测：--runs-root <模型文件夹> --output-root reports/<新文件夹> --names libero_goal_none_s42 --tasks 3 --smoke
集群：由 job.sh 调用。
"""'''+s[j+3:]
cut("STATES = list(range(10))\n", "MOVABLE = ", "STATES_LONG = list(range(25, 35))\nSTATES_SHORT = [25, 26, 27]\nLONG_TASKS = (3, 4, 5, 7, 8)\nRULE = 'phrase test: parts A, B and plain sentences of tasks 3, 4, 5, 7, 8 on states 25-34; other sentences on states 25-27'\n")
cut("def episode_plan(", "def joints(", '''def states_of(q):
    return STATES_LONG if q['part'][0] in 'AB' or (q['part'] == 'plain' and q['task'] in LONG_TASKS) else STATES_SHORT


def episode_plan(suite, task_id, smoke, sentences):
    g = four.SUITES.index(suite) * 10 + task_id; mine = [q for q in sentences if q['task'] == task_id]
    if smoke:   # 每个词组、每个版本只留一句
        first = {}
        for q in mine: first.setdefault((q['part'], q['version'], q['phrase']), q)
        mine = list(first.values())
    pairs = [(q, i) for q in mine for i in (states_of(q)[:1] if smoke else states_of(q))]
    return [{'sentence': q['id'], 'part': q['part'], 'version': q['version'], 'phrase': q['phrase'], 'carrier': q['carrier'], 'predicted': q['predicted'],
             'instruction': q['text'], 'init_state': i, 'episode': k, 'seed': four.SEED_BASE + 1000 * g + i} for k, (q, i) in enumerate(pairs)]


''')
cut("    eps = [e for d in done for e in d['episodes']]\n", "    four.write(out / 'summary.json', s)", '''    # 只写进度和完整性，不写任何结果：全部跑完之后再用事先固定的程序分析
    s = dict(settings, run=name, tasks_done=len(done), complete=len(done) == len(tasks_meta), episodes=sum(len(d['episodes']) for d in done),
             goal_check_mismatches=sum(d['goal_check_mismatches'] for d in done), max_frame_diff=max((d['max_frame_diff'] for d in done), default=None))
''')
cut("    para = four.read(HERE / 'para_ids.json')", "    with torch.no_grad():", '''    sentences = four.read(HERE / 'phrase_ids.json')['sentences']; N0 = len(texts['input_ids']); row_of = {q['id']: N0 + k for k, q in enumerate(sentences)}
    width = max(len(texts['input_ids'][0]), max(len(q['ids']) for q in sentences))   # 填充 49407、mask 0，和 eval_texts.json 相同
    pad = lambda q, m: (q + [49407] * (width - len(q)), m + [0] * (width - len(m)))
    both = [pad(q, m) for q, m in zip(texts['input_ids'], texts['attention_mask'])] + [pad(q['ids'], [1] * len(q['ids'])) for q in sentences]
    ids = torch.tensor([b[0] for b in both]); amask = torch.tensor([b[1] for b in both], device='cuda')
''')
cut("        all_language = text_model(", "    del text_model", "        all_language = torch.cat([text_model(input_ids=ids[k].cuda(), attention_mask=amask[k]).last_hidden_state.float() for k in (slice(0, N0), slice(N0, None))])   # 前 N0 行和旧评测同一批，编码逐位相同\n")
r("print('EVAL two non-instructions'", "print('EVAL phrase test'")
r("        ref_rows = [N0, N0 + 1, N0 + 2] + [rows[(suite, k)]['text_rows'][0] for k in range(10)]\n", "        ref_rows = [rows[(suite, k)]['text_rows'][0] for k in range(10)]\n")
r("'eval_texts_sha256': four.sha(HERE / 'eval_texts.json'), 'mujoco_gl'", "'eval_texts_sha256': four.sha(HERE / 'eval_texts.json'), 'phrase_ids_sha256': four.sha(HERE / 'phrase_ids.json'), 'mujoco_gl'")
r("'max_ticks', 'eval_texts_sha256', 'smoke')", "'max_ticks', 'eval_texts_sha256', 'phrase_ids_sha256', 'smoke')")
r("            own = rows[(suite, tid)]['text_rows'][1:]; mine = [i for i, p in enumerate(para['paraphrases']) if p['task_id'] == tid]; mine = mine[:64] if args.smoke else mine\n            got = {'gram': [], 'chunk': [], 'dots': [], 'norm2': [], 'para_chunk': []}\n", "            mine = [q['id'] for q in sentences if q['task'] == tid]; use = ref_rows + [row_of[q] for q in mine]; got = {'gram': [], 'chunk': []}\n")
cut("                    a, c = run(all_language[ref_rows + own]", "        for t in tasks_meta:\n            tid", '''                    a, c = run(all_language[use], amask[use]); got['gram'].append((a @ a.T).cpu().numpy()); got['chunk'].append(c)
            np.savez_compressed(out / ('outputs_%d.npz' % tid), states=np.array(fstates), sentence=np.array(mine), gram=np.stack(got['gram']), chunk=np.stack(got['chunk']).astype(np.float32))

''')
r("plan = episode_plan(suite, tid, args.smoke)", "plan = episode_plan(suite, tid, args.smoke, sentences)")
r("fstates = [0, 1, 5] if args.smoke else FRAME_STATES;", "fstates = STATES_SHORT;")
r("                frame_diff[0] = max(frame_diff[0], int(np.abs(obs['agentview_image'].astype(int) - fimg[fstates.index(ep['init_state'])].astype(int)).max()))\n", "                if ep['init_state'] in fstates:\n                    frame_diff[0] = max(frame_diff[0], int(np.abs(obs['agentview_image'].astype(int) - fimg[fstates.index(ep['init_state'])].astype(int)).max()))\n")
r("gif = ep['init_state'] == 0; pos0", "gif = ep['init_state'] == 25 and ep['carrier'] == 0 and ep['version'] == 'owned'; pos0")
r("all_language[[N0 + NON.index(s['ep']['kind']) for s in active]], amask[[N0 + NON.index(s['ep']['kind']) for s in active]], state)", "all_language[[row_of[s['ep']['sentence']] for s in active]], amask[[row_of[s['ep']['sentence']] for s in active]], state)")
r("state = torch.from_numpy(proprio_features(proprio, normalizer)).cuda(); n = len(active)\n", "state = torch.from_numpy(proprio_features(proprio, normalizer)).cuda()\n")
r("                        now = bool(s['env'].check_success()); mismatches += now != (own in s['now']); s['success'] |= now\n", "                        s['success'] = bool(s['env'].check_success()); mismatches += s['success'] != (own in s['now'])\n                        if s['success']:\n                            break\n")
r("                    if s['ticks'] < max_ticks:\n", "                    if not s['success'] and s['ticks'] < max_ticks:\n")
r("dict(s['ep'], instruction=s['ep']['kind'], success", "dict(s['ep'], success"); r("('task%d_%s_state0.gif' % (tid, s['ep']['kind'].replace(' ', '_')))", "('sentence%d_state25_%s.gif' % (s['ep']['sentence'], 'ok' if s['success'] else 'fail'))")
cut("            any_ = sum(", "        s = summarize_run(out", '''            print('TASK_DONE %s task %d  %d episodes  %.0f s  %d envs  %.4f s/tick' % (name, tid, len(results),
                time.monotonic() - t0, len(envs), (time.monotonic() - t0) / max(1, sum(e['ticks'] for e in results))), flush=True)
''')
cut("        print('RUN_DONE %s", "        del model", "        print('RUN_DONE %s  %d episodes  (%d/%d tasks)' % (name, s['episodes'], s['tasks_done'], len(tasks_meta)), flush=True)\n")
r("('DINO/CLIP", "('DINO/CLIP", 0); r("每任务 3 个回合，最多 40 步", "每个版本 1 个回合，最多 40 步")
assert not any(w in s for w in ('NON', 'para[', 'pids', "['kind']", 'FRAME_STATES', 'PARA_STATES')); compile(s, 'e', 'exec'); (D/'evaluate_phrases.py').write_text(s, encoding='utf-8', newline='\n')
# sentences and tokens
from transformers import CLIPTokenizer
snap = next(Path('D:/ntu_related/dissertation/hf_cache/models--openai--clip-vit-large-patch14/snapshots').iterdir()); tok = CLIPTokenizer.from_pretrained(str(snap), local_files_only=True)
T = json.loads((D/'eval_texts.json').read_text(encoding='utf-8')); n = 0
for q in T['tasks']:
    for a, k in zip(q['texts'], q['text_rows']): m = sum(T['attention_mask'][k]); assert tok(a)['input_ids'] == T['input_ids'][k][:m], a; n += 1
src = Path('reports/phrase_test_20261225/sentences.json'); h = hashlib.sha256(src.read_bytes()).hexdigest(); assert h in Path('reports/phrase_test_20261225/frozen_before_run.txt').read_text(encoding='utf-8'), 'sentence file changed since it was frozen'
P = [dict({k: q[k] for k in ('id', 'part', 'version', 'phrase', 'task', 'carrier', 'text', 'predicted')}, ids=tok(q['text'])['input_ids']) for q in json.loads(src.read_text(encoding='utf-8')) if q['part'][0] != 'D']; assert len(P) == 375 and max(len(q['ids']) for q in P) <= 77
(D/'phrase_ids.json').write_text(json.dumps({'source': str(src.as_posix()), 'source_sha256': h, 'sentences': P}, ensure_ascii=False), encoding='utf-8', newline='\n'); print('tokeniser reproduces', n, 'texts; sentences', len(P), 'longest', max(len(q['ids']) for q in P))
G = [{'index': i, 'seed': k, 'streams': [['libero_goal_none_s%d' % k], ['libero_goal_paraphrase_s%d' % k]], 'names': ['libero_goal_none_s%d' % k, 'libero_goal_paraphrase_s%d' % k]} for i, k in enumerate(range(42, 52))]
(D/'groups.json').write_text(json.dumps({'format': 'libero-phrase-test-groups-v1', 'note': '一个作业 = 同一个种子的两个模型，两个进程同时跑', 'groups': G}, ensure_ascii=False, indent=1)+'\n', encoding='utf-8', newline='\n')
for f, reps in {'job.sh': [('libero-nonsense-default-v1', 'libero-phrase-test-v1'), ('libero_nonsense_default_v1', 'libero_phrase_test_v1'), ('evaluate_nonsense.py', 'evaluate_phrases.py'), ('summarize_nonsense.py', 'summarize_phrases.py'), ('NON-INSTRUCTION GROUP', 'PHRASE TEST GROUP'), ('两个进程同时跑，每个进程依次评测 6-7 个模型', '同一个种子的两个模型，两个进程同时跑')],
                'check.sh': [('libero_nonsense_default_v1', 'libero_phrase_test_v1'), ('evaluate_nonsense.py', 'evaluate_phrases.py')],
                'submit_next.sh': [('提交两种非指令的补充评测，共 2 组。每人最多 5 个作业；排在空指令评测后面。', '提交词组实验的评测，共 10 组（一组 = 一个种子的两个模型）。每人最多 5 个作业。'), ('ALL 2 GROUPS', 'ALL 10 GROUPS'), ('TOTAL_GROUPS=2\n', 'TOTAL_GROUPS=10\n'), ('libero-nonsense-default-v1', 'libero-phrase-test-v1'), ('libero_nonsense_default_v1', 'libero_phrase_test_v1'), ('non-g', 'phr-g'), ('nonsense-default-g', 'phrase-test-g'), ('of 26', 'of 20')]}.items():
    t = (D/f).read_text(encoding='utf-8')
    for a, b in reps: assert a in t, (f, a); t = t.replace(a, b)
    assert 'nonsense' not in t.lower(), f; (D/f).write_bytes(t.encode())
(D/'summarize_phrases.py').write_text('''"""词组实验的进度表。故意不显示任何结果：全部跑完之后再用事先固定的程序分析。用法：python summarize_phrases.py <输出文件夹>"""
import json
from pathlib import Path
import sys
out = Path(sys.argv[1]); runs = [json.loads(p.read_text(encoding='utf-8')) for p in sorted(out.glob('libero_goal_*/summary.json'))]
lines = ['# 词组实验：进度', '', '模型 %d / 20 完成。这里故意不显示结果，等全部跑完再分析。' % sum(r['complete'] for r in runs), '',
         '| 模型 | 任务 | 回合（应为 1755） | 目标核对不一致 | 第一帧最大差 |', '|---|---|---|---|---|']
lines += ['| %s | %d / 10 | %d | %d | %s |' % (r['run'].replace('libero_goal_', ''), r['tasks_done'], r['episodes'], r['goal_check_mismatches'], r['max_frame_diff']) for r in runs]
text = '\\n'.join(lines) + '\\n'
(out / 'results.md').write_text(text, encoding='utf-8'); print(text)
''', encoding='utf-8', newline='\n')
(D/'README.md').write_text('''# 词组实验（2026-12-25）

方案和预测：`docs/PHRASE_TEST_PROTOCOL_20261225_en.md`。只评测，不训练。

- 20 个 LIBERO-Goal 模型 = 不增强 / 换说法 x 种子 42-51。每个模型 375 句、1,755 个回合。
- 10 个作业，每个作业一个种子的两个模型，两个进程同时跑，约 5-6 小时（十个种子的评测每个模型 1,750 个回合，实测 4.3-5.5 小时）。
- 输出：`runs/libero-phrase-test-v1/`。`results.md` 只有进度，不显示结果。

用法：`bash check.sh`（看到 CHECK OK）-> `bash submit_next.sh`（要运行两次以上：每人最多 5 个作业）。
''', encoding='utf-8', newline='\n')
print('built', sorted(p.name for p in D.iterdir()))

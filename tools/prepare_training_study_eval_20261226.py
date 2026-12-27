"""Builds deployment/libero_training_study_eval_v1 from the phrase test package by exact replacements. CPU."""
import json, shutil, hashlib, stat; from pathlib import Path; from transformers import CLIPTokenizer
R = Path(__file__).resolve().parents[1]; S = R/'deployment/libero_phrase_test_v2'; P = R/'deployment/libero_training_study_eval_v1'; (P/'code').mkdir(parents=True, exist_ok=True); (P/'vendor').mkdir(exist_ok=True); sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()
for f in ('evaluate_four_conditions.py', 'eval_texts.json', 'protocol.json', 'text_config.json', 'frozen_encoders.py', 'native_data.py', 'native_policy.py', 'code/frozen_visual_backbone.py', 'vendor/adapter.py', 'vendor/diffusion_decoder.py'): shutil.copyfile(S/f, P/f)
def put(n, t): (P/n).write_text(t, encoding='utf-8', newline='\n')
# --- sentences
SF = R/'reports/wording_study_20261225/sentences.json'; assert sha(SF) == '857a8027a4fc4e678787edacd9559682e4d64017704c138eca4ff8e8bdbc8f00'; D = json.loads(SF.read_text(encoding='utf-8'))
tok = CLIPTokenizer.from_pretrained(str(next(Path('D:/ntu_related/dissertation/hf_cache/models--openai--clip-vit-large-patch14/snapshots').iterdir())), local_files_only=True)
Q = [dict(id=q['id'], arm='wording', part=q['kind'], version=q['version'], task=q['task'], opening=q['opening'], predicted=q['predicted'], text=q['text'], states=list(range(25, 25+q['states'])), full=False) for q in D['test']]
Q += [dict(id=200+t, arm='bowl', part='empty', version='empty', task=t, opening=None, predicted=None, text='', states=list(range(50)), full=True) for t in range(10)]
Q += [dict(id=300+t, arm='bowl', part='original', version='original', task=t, opening=None, predicted=None, text=D['original'][t], states=list(range(10)), full=False) for t in range(10)]
for q in Q: q['ids'] = tok(q['text'])['input_ids']
assert Q[120]['ids'] == [49406, 49407] and len({q['id'] for q in Q}) == 140; n = {a: sum(len(q['states']) for q in Q if q['arm'] == a) for a in ('wording', 'bowl')}; assert n == {'wording': 1380, 'bowl': 600}
put('study_sentences.json', json.dumps(dict(source='reports/wording_study_20261225/sentences.json', source_sha256=sha(SF), episodes_per_model=n, sentences=Q), ensure_ascii=False, indent=1)+'\n')
# --- groups: same numbers as the training jobs; the bowl groups also evaluate the old none models
C = json.loads((R/'deployment/libero_training_study_v1/chunks.json').read_text(encoding='utf-8'))['chunks']; G = []
for c in C:
    N = list(c['names'])
    if c['stage'] == 'stage1' and 'bowl_less' in N[0]:
        ref = ['libero_goal_none_s'+x.split('_s')[1] for x in N]; streams = [[y for p in zip(N[k::2], ref[k::2]) for y in p] for k in (0, 1)]
    else: streams = [N[0::2], N[1::2]]
    G.append(dict(index=c['index'], stage=c['stage'], streams=streams, names=[x for s in streams for x in s]))
assert sum(len(g['names']) for g in G if g['stage'] == 'stage1') == 40; put('groups.json', json.dumps(dict(format='libero-training-study-eval-groups-v1', groups=G), indent=1)+'\n')
# --- evaluator
s = (S/'evaluate_phrases.py').read_text(encoding='utf-8')
def rep(a, b, n=1):
    global s; assert s.count(a) == n, (s.count(a), a); s = s.replace(a, b)
s = '''"""训练研究的评测（2026-12-26）：措辞研究和碗条件。只评测，不训练。方案：docs/TRAINING_STUDY_PROTOCOL_20261225_en.md 和 docs/TRAINING_STUDY_NOTE_20261226_zh.md。

由词组实验的 evaluate_phrases.py 改成。回合表在 study_sentences.json：
  措辞研究的模型：120 句 x 10 或 20 个初始状态（从 25 开始），每个模型 1,380 个回合；自己的任务成功或满 300 步时结束。
  碗少、炉子多和旧的不增强模型：空指令 10 个场景 x 状态 0..49（跑满 300 步，和以前的空指令评测一样）+ 原指令 x 状态 0..9，共 600 个回合。
随机种子只由任务和初始状态决定，所有句子、所有模型相同。除了原来的记录，另存 hand48：手在开始时和前 48 步每一步的位置（米）。
每个任务的结果单独存，中断后重跑会跳过已完成的任务。日志和进度表不显示任何结果。

本机小测：--names libero_goal_none_s42 --tasks 3 --smoke；集群：由 job.sh 调用。
"""
'''+s[s.index('import argparse'):]
i, j = s.index('STATES_LONG'), s.index('MOVABLE'); s = s[:i]+"RULE = 'training study: see study_sentences.json'\nHAND_STEPS = 48\n"+s[j:]
i, j = s.index('def states_of'), s.index('def joints'); s = s[:i]+'''def arm_of(condition):
    return 'bowl' if condition in ('none', 'bowl_less', 'stove_more') else 'wording'


def model_folder(root, name):
    """旧的不增强模型在 libero-4cond-v1，新模型在 libero-training-study-v1。"""
    return root / ('libero-4cond-v1' if name.startswith('libero_goal_none_') else 'libero-training-study-v1') / name


def episode_plan(suite, task_id, smoke, sentences):
    g = four.SUITES.index(suite) * 10 + task_id; mine = [q for q in sentences if q['task'] == task_id]
    if smoke:   # 每种句子只留一句、一个状态
        first = {}
        for q in mine: first.setdefault((q['part'], q['version']), q)
        mine = list(first.values())
    pairs = [(q, i) for q in mine for i in (q['states'][:1] if smoke else q['states'])]
    return [{'sentence': q['id'], 'part': q['part'], 'version': q['version'], 'opening': q['opening'], 'predicted': q['predicted'], 'full': q['full'],
             'instruction': q['text'], 'init_state': i, 'episode': k, 'seed': four.SEED_BASE + 1000 * g + i} for k, (q, i) in enumerate(pairs)]


'''+s[j:]
rep("help='<runs-root>/<运行名>/policy_final.pt'", "help='放 libero-4cond-v1 和 libero-training-study-v1 的文件夹'")
rep("(args.runs_root / n / 'policy_final.pt')", "(model_folder(args.runs_root, n) / 'policy_final.pt')"); rep("(args.runs_root / n / 'report.json')", "(model_folder(args.runs_root, n) / 'report.json')", 2)
rep("for g in four.read(HERE / 'groups.json')['groups'] for n", "for g in four.read(HERE / 'groups.json')['groups'] if g['stage'] == 'stage1' for n")
rep("policy = args.runs_root / name / 'policy_final.pt'; report = args.runs_root / name / 'report.json'", "policy = model_folder(args.runs_root, name) / 'policy_final.pt'; report = policy.with_name('report.json')")
rep("sentences = four.read(HERE / 'phrase_ids.json')['sentences']", "sentences = four.read(HERE / 'study_sentences.json')['sentences']"); rep("phrase_ids.json", "study_sentences.json"); rep("phrase_ids_sha256", "sentences_sha256", 2); rep("print('EVAL phrase test'", "print('EVAL training study'")
rep("        ref_rows = [", "        arm = arm_of(payload['run']['condition']); use_sentences = [q for q in sentences if q['arm'] == arm]; fstates = [25, 26, 27] if arm == 'wording' else [0, 1, 2]\n        ref_rows = [")
rep("mine = [q['id'] for q in sentences if q['task'] == tid]", "mine = [q['id'] for q in use_sentences if q['task'] == tid]"); rep("episode_plan(suite, tid, args.smoke, sentences)", "episode_plan(suite, tid, args.smoke, use_sentences)"); rep("fstates = STATES_SHORT; seed_of", "seed_of"); rep("'scene_%d%s.npz' % (tid,", "'%s_scene_%d%s.npz' % (arm, tid,")
rep("gif = ep['init_state'] == 25 and ep['carrier'] == 0 and ep['version'] == 'owned'; pos0", "gif = False; pos0"); rep("'path': 0.0,\n", "'path': 0.0, 'hand': [obs['robot0_eef_pos'].copy()],\n")
rep("                        s['now'] = holds(s['env'])\n", "                        if len(s['hand']) <= HAND_STEPS:\n                            s['hand'].append(s['obs']['robot0_eef_pos'].copy())\n                        s['now'] = holds(s['env'])\n")
rep("                        if s['success']:\n                            break", "                        if s['success'] and not s['ep']['full']:\n                            break"); rep("if not s['success'] and s['ticks'] < max_ticks:", "if (s['ep']['full'] or not s['success']) and s['ticks'] < max_ticks:")
rep("results.append(dict(s['ep'], success=s['success'],", "results.append(dict(s['ep'], success=s['first'].get(own, 0) > 0 or s['success'],"); rep("first_moved_tick=s['moved']))", "first_moved_tick=s['moved'], hand48=np.round(np.array(s['hand']), 4).tolist()))"); rep("'sentence%d_state25_%s.gif'", "'sentence%d_%s.gif'")
put('evaluate_study.py', s); compile(s, 'evaluate_study.py', 'exec')
# --- job, submit, check, progress table
t = (S/'job.sh').read_text(encoding='utf-8')
for a, b in (('同一个种子的两个模型，两个进程同时跑', '两个进程同时跑，每个进程依次评测几个模型'), ('libero-phrase-test-v2', 'libero-training-study-v1-eval'), ('libero_phrase_test_v2', 'libero_training_study_eval_v1'), ('PHRASE TEST GROUP', 'TRAINING STUDY EVAL GROUP'), ('evaluate_phrases.py', 'evaluate_study.py'), ('--runs-root "$ROOT/runs/libero-4cond-v1"', '--runs-root "$ROOT/runs"'), ('summarize_phrases.py', 'summarize_study.py')): assert a in t, a; t = t.replace(a, b)
put('job.sh', t); t = (S/'check.sh').read_text(encoding='utf-8')
for a, b in (('libero_phrase_test_v2', 'libero_training_study_eval_v1'), ('evaluate_phrases.py', 'evaluate_study.py'), ('--runs-root "$ROOT/runs/libero-4cond-v1"', '--runs-root "$ROOT/runs"')): assert a in t, a; t = t.replace(a, b)
put('check.sh', t); t = (S/'submit_next.sh').read_text(encoding='utf-8'); i, j = t.index('#!'), t.index('set -euo')
t = '''#!/usr/bin/env bash
# 提交训练研究的评测。第 K 组评测第 K 个训练作业的模型（第 5-7 组另外包括旧的不增强模型）；训练没完成的组会先跳过。每人最多 5 个作业。
#   bash submit_next.sh                      第一阶段（8 组）
#   bash submit_next.sh wording2 | stove2    第二阶段，对应的训练完成后才用
'''+t[j:]
for a, b in (('libero-phrase-test-v2', 'libero-training-study-v1-eval'), ('libero_phrase_test_v2', 'libero_training_study_eval_v1'), ('TOTAL_GROUPS=10\n', 'STAGE="${1:-stage1}"\n[[ "$STAGE" == stage1 || "$STAGE" == wording2 || "$STAGE" == stove2 ]] || { echo \'Usage: bash submit_next.sh [stage1|wording2|stove2]\'; exit 1; }\n'),
    ('"$PY" -B - "$ROOT/runs/libero-4cond-v1" "$OUT"', '"$PY" -B - "$ROOT/runs" "$OUT" "$STAGE"'), ("    print(g['index'], sum(ok(train / n /", "    if g['stage'] != sys.argv[3]:\n        continue\n    print(g['index'], sum(ok(train / ('libero-4cond-v1' if n.startswith('libero_goal_none_') else 'libero-training-study-v1') / n /"),
    ('SUBMITTED=0; COMPLETE=0;', 'TOTAL_GROUPS=0; ALL_MODELS=0; SUBMITTED=0; COMPLETE=0;'), ('  MODELS=$((MODELS + DONE))\n', '  MODELS=$((MODELS + DONE)); ALL_MODELS=$((ALL_MODELS + TOTAL)); TOTAL_GROUPS=$((TOTAL_GROUPS + 1))\n'), ('phr-g', 'ltev-g'), ('phrase-test-v2-g', 'training-study-eval-g'), ('$MODELS of 20', '$MODELS of $ALL_MODELS'), ('ALL 10 GROUPS COMPLETE', 'ALL EVALUATIONS COMPLETE ($STAGE)')): assert a in t, a; t = t.replace(a, b)
put('submit_next.sh', t); t = (S/'summarize_phrases.py').read_text(encoding='utf-8')
for a, b in (('词组实验的进度表', '训练研究评测的进度表'), ('summarize_phrases.py', 'summarize_study.py'), ("glob('libero_goal_*/summary.json')", "glob('*goal_*/summary.json')"), ('# 词组实验：进度', '# 训练研究的评测：进度'), ('模型 %d / 20 完成', '模型 %d 个完成（第一阶段共 40 个）'), ('回合（应为 2535）', '回合（措辞 1380，其他 600）'), ("r['run'].replace('libero_goal_', '')", "r['run']")): assert a in t, a; t = t.replace(a, b)
put('summarize_study.py', t)
put('README.md', '''# 训练研究的评测包（2026-12-26）

只评测，不训练。第 K 组对应 `libero_training_study_v1` 的第 K 个训练作业。

- 第 0–4 组：措辞研究，每组 4 个模型 × 1,380 个回合。
- 第 5–7 组：碗少的模型和同种子的旧不增强模型，每个 600 个回合（空指令 500，原指令 100），记录手在前 48 步的路线。
- 第 8–12、13–15 组：第二阶段，写好的条件满足、训练完成后才用。

用法：`bash check.sh`（一次，看到 CHECK OK）→ 训练作业完成后 `bash submit_next.sh`，直到 ALL EVALUATIONS COMPLETE。
输出：`runs/libero-training-study-v1-eval/`；`results.md` 只有进度，没有结果。
''')
print('built', len(Q), 'sentences', n, [(g['index'], g['stage'], [len(x) for x in g['streams']]) for g in G]); print(G[5]['streams'])

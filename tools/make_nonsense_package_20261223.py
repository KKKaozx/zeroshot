"""Derive deployment/libero_nonsense_default_v1 from the verified empty-instruction package: two more non-instructions, and adapter outputs + first chunks without rollouts."""
import json, shutil
from pathlib import Path
import numpy as np
S = Path('deployment/libero_empty_default_v1'); D = Path('deployment/libero_nonsense_default_v1'); assert not D.exists(), 'exists'
shutil.copytree(S, D, ignore=shutil.ignore_patterns('__pycache__', 'SHA256SUMS', 'evaluate_empty.py', 'summarize_empty.py', 'README.md', 'groups.json'))
s = (S/'evaluate_empty.py').read_text(encoding='utf-8')
def r(a, b, n=1):
    global s
    assert s.count(a) == n, (s.count(a), a); s = s.replace(a, b)
i = s.index('"""'); j = s.index('"""', i+3)
s = s[:i]+'''"""两种非指令评测 + 适配器输出（2026-12-23）：补充 libero_empty_default_v1。只评测，不训练。

1. 回合："do something" 和 "xxx"，每个模型 10 个场景 x 初始状态 0..9 x 2 句 = 200 个回合。
   设置、随机种子、扩散噪声、记录的内容都和空指令评测相同（同一个程序改出来的）。
2. 不跑回合的部分（outputs_<场景>.npz），用回合开始时的第一帧：
   a) 状态 0..24，18 句：空指令、do something、xxx、十条原指令、本任务的 5 条测试换说法；
      gram  = 适配器输出两两内积 [状态, 18, 18]；chunk = 第一段动作 [状态, 18, 16, 7]
   b) 状态 0..4，本任务的全部 LIBERO-Para 换说法；
      dots  = 适配器输出和前 13 句（三种非指令 + 十条原指令）的内积 [句子, 状态, 13]；norm2 = 自己的内积；para_chunk = 第一段动作
   适配器输出不含本体状态那一项（它对同一帧的所有句子都相同）。有了内积，任何距离和余弦都能算出来，不用下载原始向量。
第一帧只渲染一次，存在 _frames/，所有模型共用；每个回合开始时核对是不是同一帧（frame_diff）。
每个场景的结果单独存，中断后重跑会跳过已完成的场景。

本机小测：--runs-root <模型文件夹> --output-root reports/<新文件夹> --names libero_goal_none_s42 --tasks 3 --smoke
集群：由 job.sh 调用。
"""'''+s[j+3:]
r("STATES = list(range(50))\nCHUNK_STATES = set(range(25))\nRULE = 'empty instruction on states 0-49; every episode runs all ticks'\n", "STATES = list(range(10))\nFRAME_STATES = list(range(25))\nPARA_STATES = 5\nNON = ['', 'do something', 'xxx']\nRULE = 'do something and xxx on states 0-9; every episode runs all ticks; adapter outputs on states 0-24'\n")
r("EMPTY_IDS = [49406, 49407]   # CLIP: 开始 token + 结束 token；其余用 49407 填充、mask 为 0（和 eval_texts.json 的填充方式一致）\n", "")
r("    return [{'kind': 'empty', 'init_state': i, 'episode': k, 'seed': four.SEED_BASE + 1000 * g + i} for k, i in enumerate([0, 5, 30] if smoke else STATES)]", "    pairs = [(t, i) for t in NON[1:] for i in ([0, 5] if smoke else STATES)]\n    return [{'kind': t, 'init_state': i, 'episode': k, 'seed': four.SEED_BASE + 1000 * g + i} for k, (t, i) in enumerate(pairs)]")
r("    earliest = collections.Counter(); moved = collections.Counter()\n", "    earliest = {t: collections.Counter() for t in NON[1:]}; moved = {t: collections.Counter() for t in NON[1:]}\n")
r("earliest[str(min(g)[1]) if g else 'none'] += 1", "earliest[e['kind']][str(min(g)[1]) if g else 'none'] += 1"); r("moved[min(m)[1] if m else 'nothing'] += 1", "moved[e['kind']][min(m)[1] if m else 'nothing'] += 1")
r("first_completed_task=dict(earliest.most_common()), first_moved=dict(moved.most_common())", "first_completed_task={t: dict(c.most_common()) for t, c in earliest.items()}, first_moved={t: dict(c.most_common()) for t, c in moved.items()},\n             max_frame_diff=max((d['max_frame_diff'] for d in done), default=None)")
r("    width = len(texts['input_ids'][0]); EMPTY = len(texts['input_ids'])   # 空指令放在最后一行\n    amask = torch.tensor(texts['attention_mask'] + [[1] * len(EMPTY_IDS) + [0] * (width - len(EMPTY_IDS))], device='cuda')\n    ids = torch.tensor(texts['input_ids'] + [EMPTY_IDS + [49407] * (width - len(EMPTY_IDS))], device='cuda')\n",
  "    para = four.read(HERE / 'para_ids.json'); non = [para['non_instructions'][t] for t in NON]\n    width = len(texts['input_ids'][0]); N0 = len(texts['input_ids'])   # 三种非指令放在最后三行\n    pad = lambda q, w: (q + [49407] * (w - len(q)), [1] * len(q) + [0] * (w - len(q)))\n    amask = torch.tensor(texts['attention_mask'] + [pad(q, width)[1] for q in non], device='cuda')\n    ids = torch.tensor(texts['input_ids'] + [pad(q, width)[0] for q in non], device='cuda')\n    pw = max(len(p['ids']) for p in para['paraphrases']); pids = torch.tensor([pad(p['ids'], pw)[0] for p in para['paraphrases']]); pmask = torch.tensor([pad(p['ids'], pw)[1] for p in para['paraphrases']])\n")
r("        all_language = text_model(input_ids=ids, attention_mask=amask).last_hidden_state.float()\n", "        all_language = text_model(input_ids=ids, attention_mask=amask).last_hidden_state.float()\n        para_language = torch.cat([text_model(input_ids=pids[i:i + 256].cuda(), attention_mask=pmask[i:i + 256].cuda()).last_hidden_state.float().cpu() for i in range(0, len(pids), 256)])\n")
r("print('EVAL empty instruction'", "print('EVAL two non-instructions'")
r("        chunk_rows = [EMPTY] + [rows[(suite, k)]['text_rows'][0] for k in range(10)] + [q for k in range(10) for q in rows[(suite, k)]['text_rows'][1:]]\n", "        ref_rows = [N0, N0 + 1, N0 + 2] + [rows[(suite, k)]['text_rows'][0] for k in range(10)]\n")
r("            chunks = {}\n            pending", "            frame_diff = [0]\n            pending")
r("            def start(env, ep):\n                env.seed(ep['seed']); env.reset(); obs = env.set_init_state(init_states[ep['init_state']])\n                for _ in range(four.SETTLE):\n                    obs, _, _, _ = env.step(np.array([0, 0, 0, 0, 0, 0, four.OPEN], dtype=np.float32))\n",
'''            def settle(env, seed, state):
                env.seed(seed); env.reset(); obs = env.set_init_state(init_states[state])
                for _ in range(four.SETTLE):
                    obs, _, _, _ = env.step(np.array([0, 0, 0, 0, 0, 0, four.OPEN], dtype=np.float32))
                return obs

            fstates = [0, 1, 5] if args.smoke else FRAME_STATES; seed_of = lambda i: four.SEED_BASE + 1000 * (four.SUITES.index(suite) * 10 + tid) + i
            ff = args.output_root / '_frames' / ('scene_%d%s.npz' % (tid, '_smoke' if args.smoke else '')); ff.parent.mkdir(exist_ok=True)
            if not ff.exists():   # 第一帧和模型无关，只渲染一次
                shots = [settle(envs[0], seed_of(i), i) for i in fstates]; tmp = ff.with_name('%s.%d.tmp.npz' % (ff.stem, os.getpid()))
                np.savez_compressed(tmp, states=np.array(fstates), images=np.stack([o['agentview_image'] for o in shots]), proprio=np.stack([np.concatenate((o['robot0_joint_pos'], o['robot0_gripper_qpos'])) for o in shots]))
                os.replace(tmp, ff)
            with np.load(ff) as z:
                fimg, fpro = z['images'], z['proprio']; assert z['states'].tolist() == fstates
            offline(tid, fimg, fpro, fstates, seed_of, out)

            def start(env, ep):
                obs = settle(env, ep['seed'], ep['init_state'])
                frame_diff[0] = max(frame_diff[0], int(np.abs(obs['agentview_image'].astype(int) - fimg[fstates.index(ep['init_state'])].astype(int)).max()))
''')
r("        for t in tasks_meta:\n            tid = t['task_id']\n            if args.tasks", '''
        def offline(tid, fimg, fpro, fstates, seed_of, out):
            own = rows[(suite, tid)]['text_rows'][1:]; mine = [i for i, p in enumerate(para['paraphrases']) if p['task_id'] == tid]; mine = mine[:64] if args.smoke else mine
            got = {'gram': [], 'chunk': [], 'dots': [], 'norm2': [], 'para_chunk': []}
            with torch.inference_mode():
                for j, st in enumerate(fstates):
                    v = vision(pixel_values=prepare_pixels(fimg[j:j + 1]).cuda()).last_hidden_state.half().float(); q = torch.from_numpy(proprio_features(fpro[j:j + 1], normalizer)).cuda(); z = four.episode_noise(seed_of(st), 0)[None].cuda()

                    def run(lang, mask):
                        A, C = [], []
                        for i in range(0, len(lang), 128):
                            a = model.adapter(v.expand(len(lang[i:i + 128]), -1, -1), lang[i:i + 128].cuda(), mask[i:i + 128].cuda()); A.append(a.double())
                            C.append(four.sample_with_noise(model, a + model.state_projection(q), z.expand(len(a), -1, -1, -1)).cpu().numpy())
                        return torch.cat(A), np.concatenate(C)
                    a, c = run(all_language[ref_rows + own], amask[ref_rows + own]); got['gram'].append((a @ a.T).cpu().numpy()); got['chunk'].append(c)
                    if st < PARA_STATES:
                        b, c = run(para_language[mine], pmask[mine]); got['dots'].append((b @ a[:13].T).cpu().numpy()); got['norm2'].append((b * b).sum(1).cpu().numpy()); got['para_chunk'].append(c.astype(np.float16))
            np.savez_compressed(out / ('outputs_%d.npz' % tid), states=np.array(fstates), para_index=np.array(mine), gram=np.stack(got['gram']), chunk=np.stack(got['chunk']).astype(np.float32),
                                dots=np.stack(got['dots'], 1), norm2=np.stack(got['norm2'], 1), para_chunk=np.stack(got['para_chunk'], 1))

        for t in tasks_meta:
            tid = t['task_id']
            if args.tasks''')
r("model.context(visual, all_language[[EMPTY] * n], amask[[EMPTY] * n], state)", "model.context(visual, all_language[[N0 + NON.index(s['ep']['kind']) for s in active]], amask[[N0 + NON.index(s['ep']['kind']) for s in active]], state)")
i = s.index("                    for i, s in enumerate(active):   # 第一帧上"); j = s.index("                still = []\n"); s = s[:i]+s[j:]
r("dict(s['ep'], instruction='', success", "dict(s['ep'], instruction=s['ep']['kind'], success"); r("('task%d_state0.gif' % tid)", "('task%d_%s_state0.gif' % (tid, s['ep']['kind'].replace(' ', '_')))")
r("            order = sorted(chunks); np.savez_compressed(out / ('chunks_%d.npz' % tid), states=np.array(order), chunks=np.stack([chunks[k] for k in order]).astype(np.float32))\n", "")
r("'goal_check_mismatches': int(mismatches), ", "'goal_check_mismatches': int(mismatches), 'max_frame_diff': frame_diff[0], ")
assert 'EMPTY' not in s; (D/'evaluate_nonsense.py').write_text(s, encoding='utf-8', newline='\n')
# texts
from transformers import CLIPTokenizer
snap = next(Path('D:/ntu_related/dissertation/hf_cache/models--openai--clip-vit-large-patch14/snapshots').iterdir()); tok = CLIPTokenizer.from_pretrained(str(snap), local_files_only=True)
T = json.loads((D/'eval_texts.json').read_text(encoding='utf-8')); n = 0
for q in T['tasks']:
    for a, k in zip(q['texts'], q['text_rows']): m = sum(T['attention_mask'][k]); assert tok(a)['input_ids'] == T['input_ids'][k][:m], a; n += 1
z = np.load('reports/para_prediction_20261222/per_sentence.npz'); P = [dict(id=str(k), task_id=int(t), text=str(x), ids=tok(str(x))['input_ids']) for k, t, x in zip(z['key'], z['task'], z['text'])]
src = {p['id']: p for p in json.loads(Path('deployment/vla_adapter_para_v1/para_texts.json').read_text(encoding='utf-8'))['paraphrases']}; assert all(src[p['id']]['text'] == p['text'] and src[p['id']]['task_id'] == p['task_id'] for p in P)
non = {t: tok(t)['input_ids'] for t in ('', 'do something', 'xxx')}; assert non[''] == [49406, 49407] and max(len(p['ids']) for p in P) <= 77
(D/'para_ids.json').write_text(json.dumps({'source': 'HAI-Lab/LIBERO-Para (MIT), 3888 sentences used in reports/para_prediction_20261222', 'non_instructions': non, 'paraphrases': P}, ensure_ascii=False), encoding='utf-8', newline='\n'); print('tokeniser reproduces', n, 'texts; paraphrases', len(P), 'longest', max(len(p['ids']) for p in P), non)
# two jobs; the 20 ten-seed models first
q = lambda c, S: ['libero_goal_%s_s%d' % (c, k) for k in S]; G = [[q('none', range(42, 47))+q('counterfactual', [42]), q('paraphrase', range(42, 47))+q('combined', [42])], [q('none', range(47, 52))+q('counterfactual', [43, 44]), q('paraphrase', range(47, 52))+q('combined', [43, 44])]]
g = {'format': 'libero-nonsense-default-groups-v1', 'note': '一个作业 = 一组：两个进程同时跑，每个进程依次评测 6-7 个模型', 'groups': [{'index': i, 'streams': a, 'names': a[0]+a[1]} for i, a in enumerate(G)]}
old = json.loads((S/'groups.json').read_text(encoding='utf-8')); assert sorted(n for a in g['groups'] for n in a['names']) == sorted(n for a in old['groups'] for n in a['names']); (D/'groups.json').write_text(json.dumps(g, ensure_ascii=False, indent=1)+'\n', encoding='utf-8', newline='\n')
for f, reps in {'job.sh': [('libero-empty-default-v1', 'libero-nonsense-default-v1'), ('libero_empty_default_v1', 'libero_nonsense_default_v1'), ('evaluate_empty.py', 'evaluate_nonsense.py'), ('summarize_empty.py', 'summarize_nonsense.py'), ('EMPTY-INSTRUCTION GROUP', 'NON-INSTRUCTION GROUP'), ('3-4 个模型', '6-7 个模型')],
                'check.sh': [('libero_empty_default_v1', 'libero_nonsense_default_v1'), ('evaluate_empty.py', 'evaluate_nonsense.py')],
                'submit_next.sh': [('提交空指令评测，共 4 组。每人最多 5 个作业；这个排在十个种子评测的前面，所以先运行这个，再运行那个。', '提交两种非指令的补充评测，共 2 组。每人最多 5 个作业；排在空指令评测后面。'), ('ALL 4 GROUPS', 'ALL 2 GROUPS'), ('libero-empty-default-v1', 'libero-nonsense-default-v1'), ('libero_empty_default_v1', 'libero_nonsense_default_v1'), ('TOTAL_GROUPS=4', 'TOTAL_GROUPS=2'), ('emp-g', 'non-g'), ('logs/empty-default-g', 'logs/nonsense-default-g')]}.items():
    t = (D/f).read_text(encoding='utf-8')
    for a, b in reps: assert a in t, (f, a); t = t.replace(a, b)
    assert 'empty' not in t.lower(), f; (D/f).write_bytes(t.encode())
(D/'README.md').write_text('''# 两种非指令 + 适配器输出（2026-12-23）

补充 `libero_empty_default_v1`：那边测空指令，这边测 "do something" 和 "xxx"，并记录适配器输出。只评测，不训练。

- 26 个 LIBERO-Goal 模型，和空指令评测相同。
- 回合：10 个场景 x 状态 0-9 x 2 句 = 每个模型 200 个，每个回合跑满 300 步。
- 不跑回合：每个场景的第一帧上，适配器输出的内积和第一段动作（说明见 `evaluate_nonsense.py` 开头）。
- 2 个作业，每个 12-14 个模型。估计每个 5-8 小时，没有在 A40 上实测；超时后重新运行 submit_next.sh 会接着跑。
- 输出：`runs/libero-nonsense-default-v1/`，汇总在 `results.md`。

用法：`bash check.sh`（看到 CHECK OK）-> `bash submit_next.sh`。
''', encoding='utf-8', newline='\n')
u = (S/'summarize_empty.py').read_text(encoding='utf-8')
for a, b in [('汇总空指令评测：', '汇总两种非指令的评测：'), ('summarize_empty.py', 'summarize_nonsense.py'), ("'# 空指令评测', '', '模型 %d / 26 完成。默认任务 = 先做成次数最多的任务，至少 10 个回合才算。'", "'# 两种非指令的评测', '', '模型 %d / 26 完成。每种非指令只有 100 个回合，默认任务以空指令评测（500 个回合）为准，这里只看是否一致。'"),
             ("| 模型 | 回合 | 做成任意任务 | 默认任务 | 先做成的任务（次数） | 先动的东西（次数） |', '|---|---|---|---|---|---|'", "| 模型 | 指令 | 做成任意任务 | 先做成的任务（次数） | 先动的东西（次数） |', '|---|---|---|---|---|'")]: assert u.count(a) == 1, a; u = u.replace(a, b)
k = u.index('for r in runs:\n'); e = u.index("text = '"); u = u[:k]+'''for r in runs:
    for t, a in r['first_completed_task'].items():
        c = {k: v for k, v in a.items() if k != 'none'}
        lines.append('| %s%s | %s | %d / %d | %s | %s |' % (r['run'].replace('libero_goal_', ''), '' if r['complete'] else '（未完成）', t, sum(c.values()), sum(a.values()),
                     '，'.join('%s %d' % (TASK[int(k)], v) for k, v in c.items()) or '无', '，'.join('%s %d' % x for x in r['first_moved'][t].items())))
'''+u[e:]; (D/'summarize_nonsense.py').write_text(u, encoding='utf-8', newline='\n')
print('built', sorted(p.name for p in D.iterdir()))

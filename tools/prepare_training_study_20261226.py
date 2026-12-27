"""Builds deployment/libero_training_study_v1: train_study.py (patched copy of the ten-seed training script), text tokens, run and chunk lists, protocol. CPU, no training."""
import json, hashlib, itertools, re, numpy as np; from pathlib import Path; from transformers import CLIPTokenizer
R = Path(__file__).resolve().parents[1]; S = R/'deployment/libero_ten_seeds_v1'; P = R/'deployment/libero_training_study_v1'; sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()
def w(n, v): (P/n).write_text(json.dumps(v, indent=1, ensure_ascii=False)+'\n', encoding='utf-8', newline='\n')
SF = R/'reports/wording_study_20261225/sentences.json'; assert sha(SF) == '857a8027a4fc4e678787edacd9559682e4d64017704c138eca4ff8e8bdbc8f00'
D = json.loads(SF.read_text(encoding='utf-8')); T = json.loads((S/'tasks_libero_goal.json').read_text(encoding='utf-8')); assert [T['texts'][t['original_text']] for t in T['tasks']] == D['original']
# --- tokens of the wording study: 10 originals first, then every training sentence once
tok = CLIPTokenizer.from_pretrained(str(next(Path('D:/ntu_related/dissertation/hf_cache/models--openai--clip-vit-large-patch14/snapshots').iterdir())), local_files_only=True)
z = np.load(S/'inputs_libero_goal.npz'); old = tok(T['texts'], padding=True, truncation=True, max_length=77, return_tensors='np'); assert (old['input_ids'] == z['text_input_ids']).all() and (old['attention_mask'] == z['text_attention_mask']).all()
texts = list(D['original']); sets = {}
for s, L in D['training'].items():
    sets[s] = []
    for t in range(10):
        row = [t]
        for q in L[t]:
            if q not in texts: texts.append(q)
            row.append(texts.index(q))
        assert len(set(row)) == 6; sets[s].append(row)
k = tok(texts, padding=True, truncation=True, max_length=77, return_tensors='np'); assert k['attention_mask'].sum(1).max() < 77
w('wording_texts.json', dict(source='reports/wording_study_20261225/sentences.json', source_sha256=sha(SF), texts=texts, sets=sets, note='sets[name][task] = [original, 5 training sentences] as positions in texts',
   input_ids=k['input_ids'].tolist(), attention_mask=k['attention_mask'].tolist()))
# --- runs and jobs
WORD = ['exclusive_same', 'exclusive_own', 'shared_same', 'shared_own']; runs = []; chunks = []
def job(stage, cond, seeds):
    ids = []
    for sd, c in itertools.product(seeds, cond): ids.append(len(runs)); runs.append(dict(index=len(runs), suite='libero_goal', condition=c, seed=sd, stage=stage, name='goal_%s_s%d' % (c, sd)))
    chunks.append(dict(index=len(chunks), stage=stage, runs=ids, names=[runs[i]['name'] for i in ids]))
for sd in range(42, 47): job('stage1', WORD, [sd])
for g in ([42, 43, 44, 45], [46, 47, 48, 49], [50, 51]): job('stage1', ['bowl_less'], g)
for sd in range(47, 52): job('wording2', WORD, [sd])
for g in ([42, 43, 44, 45], [46, 47, 48, 49], [50, 51]): job('stove2', ['stove_more'], g)
w('runs.json', dict(format='libero-training-study-runs-v1', runs=runs)); w('chunks.json', dict(format='libero-training-study-chunks-v1', note='stage1 now; wording2 and stove2 only if their written rule is met', chunks=chunks))
p = json.loads((S/'protocol.json').read_text(encoding='utf-8')); p.update(format='libero-training-study-protocol-v1', date='2026-12-26', purpose='Wording study (2x2 training sentences) and bowl arm (sampling frequency); target-supervised, not zero-shot',
   plan='docs/TRAINING_STUDY_PROTOCOL_20261225_en.md + docs/TRAINING_STUDY_NOTE_20261226_zh.md', suites=['libero_goal'], seeds=list(range(42, 52)), output_folder='libero-training-study-v1', updates={'libero_goal': 60000}, online_encoding_suites=[], gpu_bank_frames={},
   conditions={**{c: 'original + 5 training sentences of set %s, uniform choice, original actions' % c for c in WORD}, 'bowl_less': 'original instruction; frames of the four bowl tasks drawn with weight 1/4', 'stove_more': 'original instruction; frames of turn on the stove drawn with weight 4'},
   sampling_weights={'bowl_less': [1, .25, 1, .25, .25, .25, 1, 1, 1, 1], 'stove_more': [1]*9+[4]},
   pairing='same seed = same initial weights, noise and base batch plan as the old none models; wording sets share frames and sentence slot; weighted arms change only the frames that must change (maximal coupling)')
for x in ('p_counterfactual', 'paraphrase_bank', 'counterfactual_table', 'updates_source'): p.pop(x)
w('protocol.json', p)
r = json.loads((P/'inputs_receipt.json').read_text(encoding='utf-8')); r['wording_texts_sha256'] = sha(P/'wording_texts.json'); (P/'inputs_receipt.json').write_text(json.dumps(r, indent=2)+'\n', encoding='utf-8', newline='\n')
# --- training script: the old one with a small number of exact replacements
s = (S/'train_four_conditions.py').read_text(encoding='utf-8')
def rep(a, b, n=1):
    global s; assert s.count(a) == n, (s.count(a), a); s = s.replace(a, b)
s = '''"""训练研究（措辞研究 + 碗条件）的训练程序。LIBERO 目标域监督，不是零样本。
由 libero_ten_seeds_v1/train_four_conditions.py 改成，网络、优化器、训练量、随机数都不变，只改两处：
  1. 措辞研究的四套：指令在"原指令 + 该套的 5 句"里均匀随机选（同一种子下，四套选到的画面和第几句都相同）；
  2. bowl_less / stove_more：只用原指令，改变某些任务的画面被抽到的机会（protocol.json 的 sampling_weights）。
集群：python train_study.py --root /projects/Zeroshot --chunk <K> --output-root /projects/Zeroshot/runs/libero-training-study-v1
"""
'''+s[s.index('import argparse'):]
rep("P_COUNTERFACTUAL = 0.2\n", ""); rep("CONDITIONS = ('none', 'paraphrase', 'counterfactual', 'combined')", "WORDING = ('exclusive_same', 'exclusive_own', 'shared_same', 'shared_own')\nWEIGHTED = ('bowl_less', 'stove_more')\nCONDITIONS = WORDING + WEIGHTED + ('none',)   # none 只用来和旧程序核对")
rep("    dino = root / p['dino_assets']; clip", "    if sha(HERE / 'wording_texts.json') != receipt['wording_texts_sha256']:\n        raise ValueError('训练句子与收据不符')\n    dino = root / p['dino_assets']; clip")
i, j = s.index('def make_plan'), s.index('def save_policy')
s = s[:i]+'''def make_plan(n, updates, run_seed):
    """和旧程序完全相同的随机数（u_cf、u_donor 不用，但保留，这样 index 和 para 与旧模型一致）。"""
    import numpy as np
    rng = np.random.default_rng(run_seed)
    index = rng.choice(n, size=(updates, BATCH), replace=True)
    rng.random((updates, BATCH))
    para = rng.integers(0, 6, (updates, BATCH))       # 0 = 原指令，1-5 = 5 条训练句
    return index, para


def reweight(index, task_of_frame, weights, run_seed):
    """把均匀抽样改成按任务加权，同时尽量少换：每个画面的新概率 q 与旧概率 p=1/n 相比，
    以 min(1, q/p) 的概率保留原来抽到的画面；没保留的，从 q 比 p 多出来的部分里重抽。结果的分布正好是 q。"""
    import numpy as np
    n = len(task_of_frame); q = np.asarray(weights, float)[task_of_frame]; q /= q.sum(); p = 1. / n
    rng = np.random.default_rng([run_seed, 20261226])
    drop = rng.random(index.shape) >= np.minimum(1., q / p)[index]
    extra = np.maximum(q - p, 0.); extra /= extra.sum()
    out = index.copy(); out[drop] = rng.choice(n, size=int(drop.sum()), replace=True, p=extra)
    return out


'''+s[j:]
rep("def save_policy(path, model, p, run, normalizer, language, language_mask, tasks, update):", "def save_policy(path, model, p, run, normalizer, language, language_mask, tasks, update, originals, sentences):"); rep("    originals = [t['original_text'] for t in tasks['tasks']]\n    torch.save({'format': 'libero-four-conditions-policy-v1'", "    torch.save({'format': 'libero-four-conditions-policy-v1', 'training_sentences': sentences,\n                'sampling_weights': p['sampling_weights'].get(run['condition'])")
rep("    admission, text_state = admit", "    wording = selected[0]['condition'] in WORDING\n    if any((r['condition'] in WORDING) != wording for r in selected):\n        raise ValueError('一个作业里不能混用两种指令表')\n    admission, text_state = admit"); rep("LIBERO_FOUR_CONDITIONS_ADMISSION", "TRAINING_STUDY_ADMISSION"); rep("LIBERO_FOUR_CONDITIONS_COMPLETE", "TRAINING_STUDY_COMPLETE")
rep("from native_data import normalize_actions, prepare_pixels", "from native_data import prepare_pixels")
i, j = s.index("    positive_table = [["), s.index("    torch.cuda.reset_peak_memory_stats()"); s = s[:i]+'''    if wording:
        words = read(HERE / 'wording_texts.json'); texts = words['texts']; tables = words['sets']
        ids = np.asarray(words['input_ids'], np.int32); ids_mask = np.asarray(words['attention_mask'], np.int32); originals = list(range(10))
    else:                       # 和旧的不增强模型用同一张指令表
        texts = tasks['texts']; ids, ids_mask = a['text_input_ids'], a['text_attention_mask']
        originals = [t['original_text'] for t in tasks['tasks']]; tables = {}
'''+s[j:]
rep("encode_text(a['text_input_ids'], a['text_attention_mask'], text_state)", "encode_text(ids, ids_mask, text_state)"); rep("torch.from_numpy(a['text_attention_mask']).cuda()", "torch.from_numpy(ids_mask).cuda()"); rep("; cf_target = torch.from_numpy(cf_targets).cuda()", "")
rep('''        index, u_cf, para, u_donor = make_plan(n, updates, run['seed'])
        plan_sha = hashlib.sha256(b''.join(x.tobytes() for x in (index, u_cf, para, u_donor))).hexdigest()''', '''        index, para = make_plan(n, updates, run['seed']); base_index = index
        if condition in WEIGHTED:
            index = reweight(index, task_np, p['sampling_weights'][condition], run['seed'])
        table = np.asarray(tables[condition]) if wording else np.repeat(np.asarray(originals)[:, None], 6, 1)
        plan_sha = hashlib.sha256(index.tobytes() + para.tobytes() + table.tobytes()).hexdigest()
        plan_stats = {'frames_kept_from_base_plan': float((index == base_index).mean()),
                      'task_share': (np.bincount(task_np[index].ravel(), minlength=10) / index.size).tolist()}''')
rep("plan_sha256=plan_sha))\n", "plan_sha256=plan_sha, plan=plan_stats))\n"); rep("counts = {'samples': 0, 'counterfactual': 0, 'paraphrase_choice': [0] * 6}", "counts = {'samples': 0, 'sentence_choice': [0] * 6}")
i, j = s.index("                picks = [choose_language"), s.index("                ix = torch.as_tensor(rows, device='cuda')\n"); s = s[:i]+'''                chosen = table[tasks_i, para[i]]
                text_ix = torch.as_tensor(chosen, device='cuda', dtype=torch.long)
                counts['samples'] += BATCH
                if wording:
                    for c in para[i]:
                        counts['sentence_choice'][int(c)] += 1
'''+s[j:]
rep("                goal = torch.where(is_cf[:, None, None], cf_target[ix], target[ix])\n", ""); rep("model.loss(goal, valid[ix], ctx)", "model.loss(target[ix], valid[ix], ctx)")
rep(",\n                                           'counterfactual_fraction': counts['counterfactual'] / max(1, counts['samples'])}) + ", "}) + "); rep("job elapsed %.0f s  cf %.3f'", "job elapsed %.0f s'"); rep("time.monotonic() - started,\n                        counts['counterfactual'] / max(1, counts['samples'])))", "time.monotonic() - started))")
rep("language, language_mask, tasks, completed)", "language, language_mask, tasks, completed, originals,\n                    [[texts[k] for k in row] for row in table.tolist()] if wording else [[texts[k]] for k in originals])"); rep("'p_counterfactual': P_COUNTERFACTUAL, 'counts': counts,\n                  'counterfactual_fraction': counts['counterfactual'] / max(1, counts['samples']),", "'counts': counts, 'plan': plan_stats,")
(P/'train_study.py').write_text(s, encoding='utf-8', newline='\n'); compile(s, 'train_study.py', 'exec')
print(len(texts), 'texts, max tokens', k['attention_mask'].sum(1).max(), '|', len(runs), 'runs', [(c['index'], c['stage'], len(c['runs'])) for c in chunks]); print([l for l in s.splitlines() if re.search('counterfactual|is_cf|u_cf|donor|picks', l)])

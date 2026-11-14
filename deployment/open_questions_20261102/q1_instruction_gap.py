"""待排除清单第1项：LIBERO 的指令本身是不是 Bridge 没见过的说法？（本机，不训练、不仿真）

比较对象：
  Bridge 训练指令（v2缓存里训练窗口用到的唯一指令）
  Bridge 开发指令（64个开发窗口）——作为"同领域"参照
  LIBERO 全部130个任务指令（各 hdf5 的 problem_info）
指标：
  1. 冻结 CLIP 文本特征（与策略相同的 last_hidden_state，按掩码平均——即读出层看到的文本向量）
     每条指令到最近一条 Bridge 训练指令的余弦；另报 CLIP pooler 输出的同一指标
  2. 完全相同的指令占比
  3. 词汇：指令中的词有多少出现在 Bridge 训练指令词表里，列出没见过的词
"""
import json
import re
import sys
from pathlib import Path

import h5py
import numpy as np
import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
CACHE = ROOT / 'caches/patch_readout_bridge_dinov2_aug4_v2_local'
LIBERO = ROOT.parent / 'dataset/LIBERO'
CLIP = ROOT.parent / 'hf_cache/models--openai--clip-vit-large-patch14/snapshots/32bd64288804d66eefd0ccbe215aa642df71cc41'
OUT = ROOT / 'reports/open_questions_20261102/q1_instruction_gap.json'


def words(text):
    return re.findall(r"[a-z]+", text.lower())


@torch.no_grad()
def embed(texts, tokenizer, model):
    mean, pooled = [], []
    for lo in range(0, len(texts), 128):
        tok = tokenizer(texts[lo:lo + 128], padding='max_length', max_length=77, truncation=True, return_tensors='pt')
        out = model(input_ids=tok['input_ids'].cuda(), attention_mask=tok['attention_mask'].cuda())
        h = out.last_hidden_state.half().float()
        m = tok['attention_mask'].cuda().unsqueeze(-1).float()
        mean.append(((h * m).sum(1) / m.sum(1)).cpu().numpy())
        pooled.append(out.pooler_output.float().cpu().numpy())
    unit = lambda x: x / np.linalg.norm(x, axis=1, keepdims=True)
    return unit(np.concatenate(mean)), unit(np.concatenate(pooled))


def nearest(query, bank, exclude_same=None):
    sim = query @ bank.T
    if exclude_same is not None:
        sim[exclude_same] = -np.inf
    return sim.max(1), sim.argmax(1)


def main():
    if OUT.exists():
        raise FileExistsError(f'{OUT} exists; no overwrite')
    from transformers import CLIPTextModel, CLIPTokenizer
    texts = json.loads((CACHE / 'texts.json').read_text(encoding='utf-8'))
    with np.load(CACHE / 'numeric.npz') as z:
        role, text_index = z['role'], z['text_index']
    train = sorted({texts[i] for i in text_index[role == 0]})
    dev = sorted({texts[i] for i in text_index[role == 1]})
    libero = {}
    for p in sorted(LIBERO.glob('*/*_demo.hdf5')):
        with h5py.File(p, 'r') as f:
            libero[p.parent.name + '/' + p.stem] = json.loads(f['data'].attrs['problem_info'])['language_instruction']
    lib_texts = sorted(set(libero.values()))

    tokenizer = CLIPTokenizer.from_pretrained(str(CLIP), local_files_only=True)
    model = CLIPTextModel.from_pretrained(str(CLIP), local_files_only=True).cuda().eval()
    norm = lambda t: ' '.join(words(t))
    train_norm = {norm(t) for t in train}
    vocab = {w for t in train for w in words(t)}
    out = {'bridge_train_unique': len(train), 'bridge_dev_unique': len(dev), 'libero_unique': len(lib_texts),
           'feature': {'mean': 'masked mean of CLIP last_hidden_state (what the policy readout pools)',
                       'pooled': 'CLIP pooler_output'}}
    banks = dict(zip(('mean', 'pooled'), embed(train, tokenizer, model)))
    for name, group in (('bridge_dev', dev), ('libero', lib_texts)):
        feats = dict(zip(('mean', 'pooled'), embed(group, tokenizer, model)))
        exact = np.array([norm(t) in train_norm for t in group])
        res = {'exact_match_fraction': float(exact.mean())}
        for kind in ('mean', 'pooled'):
            sim, arg = nearest(feats[kind], banks[kind])
            # 去掉完全相同的指令后再找最近邻，看"不同说法"有多近
            same = np.array([[norm(a) == norm(b) for b in train] for a in group])
            sim_x, arg_x = nearest(feats[kind], banks[kind], same)
            res[kind] = {'nearest_cosine_mean': float(sim.mean()), 'nearest_cosine_p10': float(np.percentile(sim, 10)),
                         'nearest_cosine_excluding_identical_mean': float(sim_x.mean())}
            if kind == 'mean':
                order = np.argsort(sim)
                res['examples_lowest'] = [{'instruction': group[i], 'nearest_bridge': train[arg[i]],
                                           'cosine': round(float(sim[i]), 3)} for i in order[:5]]
                res['examples_median'] = [{'instruction': group[i], 'nearest_bridge': train[arg[i]],
                                           'cosine': round(float(sim[i]), 3)} for i in order[len(order) // 2:len(order) // 2 + 3]]
        toks = [w for t in group for w in words(t)]
        unseen = sorted({w for w in toks if w not in vocab})
        res['word_coverage'] = float(np.mean([w in vocab for w in toks]))
        res['unseen_words'] = unseen
        out[name] = res
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding='utf-8')
    for name in ('bridge_dev', 'libero'):
        r = out[name]
        print(name, json.dumps({'exact': round(r['exact_match_fraction'], 3), 'word_coverage': round(r['word_coverage'], 3),
                                'n_unseen_words': len(r['unseen_words']),
                                **{k: {x: round(v, 3) for x, v in r[k].items()} for k in ('mean', 'pooled')}}))
    print('UNSEEN_LIBERO', out['libero']['unseen_words'])
    print('LOWEST', json.dumps(out['libero']['examples_lowest'], ensure_ascii=False))
    print('MEDIAN', json.dumps(out['libero']['examples_median'], ensure_ascii=False))


if __name__ == '__main__':
    main()

"""本机交叉测试：5 个分别训练的模型 × 5 个数据集的留出窗口（计划 docs/SEPARATE_FIT_CROSS_PLAN_20261103.md 第 2 关）。

对每个测试集 B：
- 留出窗口：与训练作业相同的 128 个（split==1 等间隔），每个模型 3 次采样（种子 1101–1103）。
- 对齐用窗口：B 训练部分等间隔 200 个，每个模型 1 次采样（种子 1101）。
- 坐标轴对齐：在对齐用窗口上，从"轴互换+正负号"里选方向余弦最高的一种（3 维 48 种；涉及 Language Table 只用 x,y，8 种），
  再在留出窗口上算分。对角线（A==B）不选，直接用原坐标。同时报告不对齐的原始结果。
- 方向余弦只在真实 3.2 秒终点位移 >= 2 cm 的窗口上算。

判断（事先写定）：20 个非对角格子，相似度（q6，B 的画面到 A 训练库）与方向余弦的 Spearman ρ > 0，且"只在同一测试集内打乱来源"的置换检验 p < 0.05；
并且 5 个测试集里至少 3 个"最像的训练集给出最高分"。

用法（zeroshot-gpu 环境）：
  python deployment/separate_fit_cross_eval/cross_eval.py --run            # 需要 5 个 policy.pt 已下载
  python deployment/separate_fit_cross_eval/cross_eval.py --smoke          # 未训练模型、少量窗口，只测流程，输出到 scratch
"""
import argparse
import itertools
import json
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[2]
PKG = ROOT / 'deployment/separate_fit_v1'
sys.path.insert(0, str(PKG)); sys.dont_write_bytecode = True
DATASETS = ('bridge', 'fractal', 'bc_z', 'language_table', 'fanuc')
JOBS = {'bridge': 243773, 'fractal': 243775, 'bc_z': 243776, 'language_table': 243777, 'fanuc': 243778}
SIMILARITY = ROOT / 'reports/open_questions_20261102/q6_dataset_similarity.json'
DINO = ROOT / 'baselines/dinov2_large_frozen_assets_20261023'
CLIP = ROOT.parent / 'hf_cache/models--openai--clip-vit-large-patch14/snapshots/32bd64288804d66eefd0ccbe215aa642df71cc41'
OUT = ROOT / 'reports/separate_fit_cross_20261103'
HELDOUT, CALIBRATION = 128, 200
PERMUTATIONS = 10000


def policy_path(name):
    return ROOT / f'reports/separate_fit_{name}_{JOBS[name]}/policy.pt'


def signed_maps(dims):
    """所有"轴互换+正负号"矩阵 M（pred_B = pred_A @ M），dims=3 -> 48 个，dims=2 -> 8 个。"""
    maps = []
    for perm in itertools.permutations(range(dims)):
        for signs in itertools.product((1, -1), repeat=dims):
            m = np.zeros((dims, dims)); m[list(range(dims)), list(perm)] = signs; maps.append(m)
    return maps


def cosines(pred, truth):
    """pred[..., N, d]、truth[N, d] -> 每个运动窗口的余弦（pred 可带 draws 维）。"""
    moving = np.linalg.norm(truth, axis=-1) >= sd.MIN_MOTION_M
    p, y = pred[..., moving, :], truth[moving]
    return (p * y).sum(-1) / (np.linalg.norm(p, axis=-1) * np.linalg.norm(y, axis=-1) + 1e-9)


def ranks(x):
    """平均秩（并列取平均），项目环境没有 scipy。"""
    x = np.asarray(x, float); order = np.argsort(x, kind='mergesort'); r = np.empty(len(x)); r[order] = np.arange(len(x))
    for value in np.unique(x):
        tie = x == value; r[tie] = r[tie].mean()
    return r


def spearman(x, y):
    return float(np.corrcoef(ranks(x), ranks(y))[0, 1])


def main():
    global np, sd
    ap = argparse.ArgumentParser(); g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument('--run', action='store_true'); g.add_argument('--smoke', action='store_true')
    ap.add_argument('--output', type=Path); args = ap.parse_args()
    import numpy as np
    import torch
    import separate_fit_data as sd
    import train as T
    from native_policy import NativeActionPolicy
    from frozen_encoders import encode, check_assets
    out = args.output or OUT
    if out.exists(): raise FileExistsError(f'{out} exists; no overwrite')
    heldout_n, calib_n, draws = (64, 64, (1101,)) if args.smoke else (HELDOUT, CALIBRATION, (1101, 1102, 1103))
    started = time.monotonic()
    protocol = T.read(PKG / 'protocol.json')

    # 模型
    models = {}
    for a in DATASETS:
        if args.smoke:
            torch.manual_seed(DATASETS.index(a)); m = NativeActionPolicy(protocol['model'])
            normalizer = T.read(PKG / 'data' / a / 'normalizer.json'); identity = 'untrained smoke model'
        else:
            payload = torch.load(policy_path(a), map_location='cpu', weights_only=False)
            if payload['format'] != 'separate-fit-policy-v1' or payload['dataset'] != a or payload['update'] != protocol['training_updates']:
                raise ValueError(f'{a}: unexpected policy payload')
            m = NativeActionPolicy(payload['model_config']); m.load_state_dict(payload['state'], strict=True)
            normalizer = payload['normalizer']; identity = T.sha(policy_path(a))
        models[a] = (m.cuda().eval(), normalizer, identity)

    sim = json.loads(SIMILARITY.read_text(encoding='utf-8'))['matrix_query_to_bank']
    raw_pred = {}; truth = {}; calib_truth = {}; texts_seen = {}
    # 5 个数据集收据里的 CLIP 文本参数哈希相同，冻结资产只核对一次
    text_state = check_assets(DINO, CLIP, T.read(PKG / 'data' / DATASETS[0] / 'inputs_receipt.json'))
    for b in DATASETS:
        data = PKG / 'data' / b
        if T.read(data / 'inputs_receipt.json')['text_parameters_sha256'] != T.read(PKG / 'data' / DATASETS[0] / 'inputs_receipt.json')['text_parameters_sha256']:
            raise ValueError('Text encoder identity differs between datasets')
        z = np.load(data / 'inputs.npz', allow_pickle=False); split = z['split']
        ho = np.flatnonzero(split == 1)[np.linspace(0, int((split == 1).sum()) - 1, heldout_n).astype(int)]
        ca = np.flatnonzero(split == 0)[np.linspace(0, int((split == 0).sum()) - 1, calib_n).astype(int)]
        rows = np.concatenate([ho, ca])
        visual, language = encode(z['images'][rows], z['input_ids'], z['attention_mask'], DINO, text_state)
        mask = torch.from_numpy(z['attention_mask']).cuda(); text = torch.from_numpy(z['text_index'][rows].astype(np.int64)).cuda()
        truth[b] = z['raw_targets'][ho][:, -1, :3]; calib_truth[b] = z['raw_targets'][ca][:, -1, :3]
        texts_seen[b] = float(np.isin(z['text_index'][ho], z['text_index'][split == 0]).mean())
        for a in DATASETS:
            model, normalizer, _ = models[a]
            ids_ho = np.arange(len(ho)); ids_ca = np.arange(len(ho), len(rows))
            p_ho = sample(T, torch, model, visual, language, mask, text, ids_ho, draws)
            p_ca = sample(T, torch, model, visual, language, mask, text, ids_ca, draws[:1])
            raw_pred[a, b] = (sd.decode_targets(p_ho, normalizer)[..., -1, :3], sd.decode_targets(p_ca, normalizer)[0, :, -1, :3])
            print(f'{a} -> {b} sampled ({time.monotonic() - started:.0f}s)', flush=True)
        del visual, language; torch.cuda.empty_cache()
    out.mkdir(parents=True)
    np.savez_compressed(out / 'endpoints.npz', **{f'{a}->{b}:heldout': raw_pred[a, b][0] for a in DATASETS for b in DATASETS},
                        **{f'{a}->{b}:calibration': raw_pred[a, b][1] for a in DATASETS for b in DATASETS},
                        **{f'truth:{b}': truth[b] for b in DATASETS}, **{f'calibration_truth:{b}': calib_truth[b] for b in DATASETS})

    # 坐标对齐 + 方向余弦
    cells = {}
    for a in DATASETS:
        for b in DATASETS:
            p_ho, p_ca = raw_pred[a, b]; y, yc = truth[b], calib_truth[b]
            two_d = 'language_table' in (a, b)
            d = 2 if two_d else 3
            raw_cos = float(cosines(p_ho[..., :d], y[:, :d]).mean())
            if a == b:
                best = np.eye(d); chosen = None
            else:
                maps = signed_maps(d)
                scores = [float(cosines(p_ca[:, :d] @ m, yc[:, :d]).mean()) for m in maps]
                chosen = int(np.argmax(scores)); best = maps[chosen]
            mapped = cosines(p_ho[..., :d] @ best, y[:, :d])
            # 去均值方向余弦：预测减去它在对齐窗口上的平均、真实减去 B 训练窗口的平均，只看"随场景变化"的部分。
            # 任何输出恒定方向的模型在这里得 0（冒烟测试发现未训练模型靠"平均方向"也能拿到正的余弦）。
            centered = cosines(p_ho[..., :d] @ best - (p_ca[:, :d] @ best).mean(0), y[:, :d] - yc[:, :d].mean(0))
            cells[f'{a}->{b}'] = {'source': a, 'target': b, 'similarity_target_to_source': float(sim[b][a]),
                                  'dims': d, 'direction_cosine': float(mapped.mean()), 'direction_cosine_unaligned': raw_cos,
                                  'centered_direction_cosine': float(centered.mean()),
                                  'constant_target_mean_cosine': float(cosines(np.broadcast_to(yc[:, :d].mean(0), y[:, :d].shape), y[:, :d]).mean()),
                                  'map_index': chosen, 'map': best.astype(int).tolist(), 'moving_windows': int(mapped.shape[-1]),
                                  'endpoint_error_m': float(np.linalg.norm(p_ho[..., :d] @ best - y[None, :, :d], axis=-1).mean()),
                                  'no_motion_error_m': float(np.linalg.norm(y[:, :d], axis=-1).mean())}

    # 判断：同一规则分别用于方向余弦和去均值方向余弦，两者都满足才算支持
    off = [c for c in cells.values() if c['source'] != c['target']]
    s = np.array([c['similarity_target_to_source'] for c in off])
    groups = [np.flatnonzero([c['target'] == b for c in off]) for b in DATASETS]

    def decide(key):
        v = np.array([c[key] for c in off]); rho = spearman(s, v); rng = np.random.default_rng(42); null = np.empty(PERMUTATIONS)
        for i in range(PERMUTATIONS):
            w = v.copy()
            for gi in groups: w[gi] = v[rng.permutation(gi)]
            null[i] = spearman(s, w)
        p_value = float((1 + (null >= rho).sum()) / (1 + PERMUTATIONS)); matches = 0
        for b in DATASETS:
            col = [c for c in off if c['target'] == b]
            matches += max(col, key=lambda c: c['similarity_target_to_source'])['source'] == max(col, key=lambda c: c[key])['source']
        return {'spearman_rho': rho, 'permutation_p_within_target': p_value, 'permutations': PERMUTATIONS,
                'targets_where_most_similar_source_scores_best': int(matches), 'rule_met': bool(rho > 0 and p_value < 0.05 and matches >= 3)}

    per_target = {}
    for b in DATASETS:
        col = [c for c in off if c['target'] == b]
        per_target[b] = {'most_similar_source': max(col, key=lambda c: c['similarity_target_to_source'])['source'],
                         'best_source_direction': max(col, key=lambda c: c['direction_cosine'])['source'],
                         'best_source_centered': max(col, key=lambda c: c['centered_direction_cosine'])['source'],
                         'in_domain_cosine': cells[f'{b}->{b}']['direction_cosine'],
                         'in_domain_centered_cosine': cells[f'{b}->{b}']['centered_direction_cosine'],
                         'constant_target_mean_cosine': cells[f'{b}->{b}']['constant_target_mean_cosine'],
                         'heldout_texts_seen_in_train': texts_seen[b]}
    by_metric = {k: decide(k) for k in ('direction_cosine', 'centered_direction_cosine')}
    report = {'format': 'separate-fit-cross-eval-v1', 'smoke': bool(args.smoke), 'policies': {a: models[a][2] for a in DATASETS},
              'windows': {'heldout': heldout_n, 'calibration': calib_n, 'heldout_draws': len(draws), 'calibration_draws': 1},
              'min_motion_m': sd.MIN_MOTION_M, 'endpoint_seconds': float(sd.OFFSETS[-1]),
              'cells': cells, 'per_target': per_target,
              'decision': {**by_metric, 'supports_similarity_hypothesis': all(d['rule_met'] for d in by_metric.values())},
              'notes': ['Axis map chosen on target-train windows (uses target labels for one discrete choice; no parameters trained)',
                        'Pairs involving Language Table compare x,y only',
                        'Offline direction only; no task success'],
              'elapsed_seconds': time.monotonic() - started}
    (out / 'cross.json').write_text(json.dumps(report, indent=2) + '\n', encoding='utf-8')
    print(json.dumps(report['decision'], indent=2))
    for b in DATASETS:
        print(f'{b:>15} <- ' + '  '.join(f'{a}:{cells[f"{a}->{b}"]["direction_cosine"]:+.2f}/{cells[f"{a}->{b}"]["centered_direction_cosine"]:+.2f}'
                                         f'(s{cells[f"{a}->{b}"]["similarity_target_to_source"]:.2f})' for a in DATASETS)
              + f'  | constant {per_target[b]["constant_target_mean_cosine"]:+.2f}')


def sample(T, torch, model, visual, language, mask, text, ids, draws):
    """与 train.predictions 相同的批次与种子，只是种子列表可变；本体输入全 0。"""
    out = []; zero = torch.zeros((16, 9), device='cuda')
    with torch.no_grad(), torch.random.fork_rng(devices=[torch.cuda.current_device()]):
        for value in draws:
            T.seed(value); parts = []
            for start in range(0, len(ids), 16):
                ix = torch.as_tensor(ids[start:start + 16], device='cuda')
                parts.append(model.sample(model.context(visual[ix], language[text[ix]], mask[text[ix]], zero[:len(ix)])).cpu().numpy())
            out.append(np.concatenate(parts))
    return np.stack(out)


if __name__ == '__main__':
    main()

"""离线检查四条件模型：在训练示教的画面上，模型预测的动作和示教动作差多少（不仿真）。

对每个任务取几条示教，每隔 --stride 帧预测一次，比较前 4 步（实际执行的部分）：
  位移、旋转的平均绝对误差（原始动作单位），夹爪方向是否一致。
对比基线：一直预测"该任务训练动作的平均值"的误差。

用法：training_cache/libero_native_env_v1/Scripts/python.exe tools/check_libero_policy_offline_20261113.py --policy <policy_final.pt> --suite libero_10
"""
import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
PKG = ROOT / 'deployment/libero_four_conditions_v1'
sys.path[:0] = [str(PKG), str(PKG / 'code'), str(PKG / 'vendor')]
DINO = ROOT / 'baselines/dinov2_large_frozen_assets_20261023'


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--policy', type=Path, required=True); ap.add_argument('--suite', required=True)
    ap.add_argument('--demos', type=int, nargs='*', default=[0, 25, 49]); ap.add_argument('--stride', type=int, default=20)
    ap.add_argument('--output', type=Path)
    args = ap.parse_args()
    import h5py
    import numpy as np
    import torch
    from native_policy import NativeActionPolicy
    from native_data import causal_chunks, proprio_features, prepare_pixels, decode_actions
    from frozen_visual_backbone import FrozenDinoVision, dino_config
    payload = torch.load(args.policy, map_location='cpu', weights_only=False)
    model = NativeActionPolicy(payload['model_config']); model.load_state_dict(payload['state'], strict=True)
    model = model.cuda().eval(); vision = FrozenDinoVision(dino_config(DINO)).cuda().eval()
    norm = payload['normalizer']; lang = payload['language'].cuda(); lmask = payload['attention_mask'].cuda()
    files = [Path('F:/LIBERO', args.suite, t['task'] + '_demo.hdf5') for t in payload['tasks']]
    rows = []
    for tid, path in enumerate(files):
        errs = {'pos': [], 'rot': [], 'grip_agree': [], 'base_pos': [], 'base_rot': []}
        with h5py.File(path, 'r') as f:
            allact = np.concatenate([f['data'][k]['actions'][:] for k in f['data']]).astype(np.float32)
            mean = allact.mean(0)
            for d in args.demos:
                demo = f['data']['demo_%d' % d]
                actions = demo['actions'][:].astype(np.float32)
                targets, mask = causal_chunks(actions)
                idx = np.arange(0, len(targets), args.stride)
                rgb = demo['obs/agentview_rgb'][:][idx]
                proprio = np.concatenate((demo['obs/joint_states'][:], demo['obs/gripper_states'][:]), 1)[idx].astype(np.float32)
                torch.manual_seed(0)
                with torch.no_grad():
                    vis = vision(pixel_values=prepare_pixels(rgb).cuda()).last_hidden_state.half().float()
                    k = len(idx)
                    ctx = model.context(vis, lang[tid].expand(k, -1, -1), lmask[tid].expand(k, -1),
                                        torch.from_numpy(proprio_features(proprio, norm)).cuda())
                    pred = decode_actions(model.sample(ctx).cpu().numpy(), norm)[:, :4]
                true = targets[idx][:, :4]; m = mask[idx][:, :4, 0] > 0
                errs['pos'].append(np.abs(pred[..., :3] - true[..., :3]).mean(-1)[m])
                errs['rot'].append(np.abs(pred[..., 3:6] - true[..., 3:6]).mean(-1)[m])
                errs['grip_agree'].append((np.sign(pred[..., 6]) == np.sign(true[..., 6]))[m])
                errs['base_pos'].append(np.abs(mean[:3] - true[..., :3]).mean(-1)[m])
                errs['base_rot'].append(np.abs(mean[3:6] - true[..., 3:6]).mean(-1)[m])
        r = {k: float(np.concatenate(v).mean()) for k, v in errs.items()}
        r.update(task_id=tid, task=path.name[:-10])
        rows.append(r)
        print('task %d  pos %.3f (mean-baseline %.3f)  rot %.3f (baseline %.3f)  gripper agree %.2f  %s' % (
            tid, r['pos'], r['base_pos'], r['rot'], r['base_rot'], r['grip_agree'], r['task'][:60]), flush=True)
    if args.output:
        args.output.write_text(json.dumps(rows, indent=1) + '\n', encoding='utf-8')


if __name__ == '__main__':
    main()

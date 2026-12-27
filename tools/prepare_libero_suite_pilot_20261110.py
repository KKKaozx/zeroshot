"""准备 10 任务试跑包的数据（本机，只读 F:\\LIBERO，不训练、不编码、不仿真）。

任务：LIBERO-90 中用 numpy default_rng(0) 固定抽取的 10 个任务（不在最终 40 个测试任务里）。
每个任务 50 条示教全部用于训练。处理方式与 deployment/libero_native_grasp_v1 完全相同：
  obs[i] 是执行 action[i] 之后的观测，所以目标从 action[i+1] 开始，一次 16 步；
  输入为 agentview 128 原始画面 + 7 关节 + 2 手指。

用法：training_cache/libero_native_env_v1/Scripts/python.exe tools/prepare_libero_suite_pilot_20261110.py
"""
import glob
import hashlib
import json
import os
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
PKG = ROOT / 'deployment/libero_suite_pilot_v1'
sys.path.insert(0, str(PKG))
DATA = Path('F:/LIBERO/libero_90')
CLIP = ROOT.parent / 'hf_cache/models--openai--clip-vit-large-patch14/snapshots/32bd64288804d66eefd0ccbe215aa642df71cc41'
LIBERO_PKG = ROOT / 'training_cache/libero_author_8f1084e/libero/libero'
ROSTER = ROOT / 'deployment/libero_original_evaluation_v1/task_roster.json'
GRASP_RECEIPT = ROOT / 'deployment/libero_native_grasp_v1/inputs_receipt.json'


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(4 * 1024 ** 2), b''):
            h.update(block)
    return h.hexdigest()


def pick_tasks():
    import numpy as np
    names = sorted(os.path.basename(f)[:-len('_demo.hdf5')] for f in glob.glob(str(DATA / '*_demo.hdf5')))
    if len(names) != 90:
        raise ValueError('需要完整的 90 个 LIBERO-90 任务')
    return [names[i] for i in sorted(np.random.default_rng(0).choice(90, 10, replace=False))]


def main():
    import h5py
    import numpy as np
    from transformers import CLIPTokenizer
    from native_data import causal_chunks, fit_normalizer, proprio_features, normalize_actions
    started = time.monotonic()
    if (PKG / 'inputs.npz').exists():
        raise FileExistsError('inputs.npz 已存在，不覆盖')
    roster = json.loads(ROSTER.read_text(encoding='utf-8'))
    final_lang = {r['official_language'] for r in roster}
    tasks = pick_tasks()
    parts, train_proprio, train_actions, task_rows, bindings = [], [], [], [], []
    for task_id, task in enumerate(tasks):
        path = DATA / (task + '_demo.hdf5')
        with h5py.File(path, 'r') as f:
            group = f['data']
            meta = json.loads(group.attrs['env_args'])
            if group.attrs['macros_image_convention'] != 'opengl' or meta['env_kwargs']['control_freq'] != 20:
                raise ValueError('画面方向或控制频率不同: ' + task)
            instruction = json.loads(group.attrs['problem_info'])['language_instruction']
            if instruction in final_lang:
                raise ValueError('任务指令和最终 40 个测试任务重复: ' + instruction)
            demos = sorted(group.keys(), key=lambda k: int(k.split('_')[1]))
            if len(demos) != 50:
                raise ValueError('每个任务需要 50 条示教: ' + task)
            lengths = []
            for key in demos:
                demo = group[key]
                actions = demo['actions'][:].astype(np.float32)
                targets, mask = causal_chunks(actions)
                count = len(targets)
                rgb = demo['obs/agentview_rgb'][:count]
                proprio = np.concatenate((demo['obs/joint_states'][:count], demo['obs/gripper_states'][:count]), axis=1).astype(np.float32)
                if rgb.shape != (count, 128, 128, 3) or not np.isfinite(proprio).all():
                    raise ValueError('观测形状或数值异常: ' + task + key)
                train_proprio.append(proprio)
                train_actions.append(actions[1:])
                parts.append({'images': rgb, 'raw_proprio': proprio, 'raw_targets': targets, 'mask': mask,
                              'previous_action': actions[:count], 'task_id': np.full(count, task_id, np.int8),
                              'demo_id': np.full(count, int(key.split('_')[1]), np.int16),
                              'obs_index': np.arange(count, dtype=np.int16)})
                lengths.append(len(actions))
                bindings.append({'task_id': task_id, 'demo': key, 'observations': count,
                                 'raw_actions_sha256': hashlib.sha256(demo['actions'][:].tobytes()).hexdigest()})
        bddl = LIBERO_PKG / 'bddl_files/libero_90' / (task + '.bddl')
        init = LIBERO_PKG / 'init_files/libero_90' / (task + '.pruned_init')
        if not bddl.is_file() or not init.is_file():
            raise FileNotFoundError('缺少 BDDL 或官方初始状态: ' + task)
        task_rows.append({'task_id': task_id, 'task': task, 'instruction': instruction,
                          'bddl': 'bddl_files/libero_90/' + task + '.bddl', 'bddl_sha256': sha(bddl),
                          'init_states': 'init_files/libero_90/' + task + '.pruned_init', 'init_states_sha256': sha(init),
                          'source_hdf5_sha256': sha(path), 'demos': 50, 'frames': int(sum(lengths) - len(lengths)),
                          'demo_ticks_mean': float(np.mean(lengths)), 'demo_ticks_max': int(max(lengths))})
        print('TASK', task_id, task, task_rows[-1]['frames'], flush=True)
    normalizer = fit_normalizer(np.concatenate(train_proprio), np.concatenate(train_actions))
    normalizer['scope'] = '10 个任务 x 50 条示教全部帧；常数维度精确解码为训练常数'
    arrays = {key: np.concatenate([p[key] for p in parts]) for key in parts[0]}
    arrays['proprio'] = proprio_features(arrays.pop('raw_proprio'), normalizer)
    arrays['targets'] = normalize_actions(arrays['raw_targets'], normalizer) * arrays['mask']
    tokens = CLIPTokenizer.from_pretrained(CLIP, local_files_only=True)([t['instruction'] for t in task_rows],
                                                                       padding=True, truncation=True, max_length=77, return_tensors='np')
    arrays['input_ids'] = tokens['input_ids']
    arrays['attention_mask'] = tokens['attention_mask']
    np.savez_compressed(PKG / 'inputs.npz', **arrays)
    (PKG / 'normalizer.json').write_text(json.dumps(normalizer, indent=2) + '\n', encoding='utf-8')
    (PKG / 'tasks.json').write_text(json.dumps(task_rows, indent=2) + '\n', encoding='utf-8')
    grasp = json.loads(GRASP_RECEIPT.read_text(encoding='utf-8'))
    receipt = {'format': 'libero90-suite-pilot-inputs-v1', 'package': 'libero_suite_pilot_v1',
               'task_selection': 'sorted LIBERO-90 names; numpy default_rng(0).choice(90,10,replace=False); none in final 40',
               'tasks': [t['task'] for t in task_rows], 'frames': int(len(arrays['task_id'])),
               'observation_action_alignment': 'obs[i] post action[i]; target starts at action[i+1]',
               'inputs_sha256': sha(PKG / 'inputs.npz'), 'inputs_bytes': (PKG / 'inputs.npz').stat().st_size,
               'normalizer_sha256': sha(PKG / 'normalizer.json'), 'tasks_sha256': sha(PKG / 'tasks.json'),
               'text_parameter_names': grasp['text_parameter_names'], 'text_parameters_sha256': grasp['text_parameters_sha256'],
               'row_bindings': bindings, 'target_supervised': True, 'zero_shot': False,
               'elapsed_seconds': time.monotonic() - started}
    (PKG / 'inputs_receipt.json').write_text(json.dumps(receipt, indent=2) + '\n', encoding='utf-8')
    print(json.dumps({k: v for k, v in receipt.items() if k not in ('row_bindings', 'text_parameter_names')}, indent=2))


if __name__ == '__main__':
    main()

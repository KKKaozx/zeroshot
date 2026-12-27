"""准备四条件正式训练包的数据（本机，只读 F:/LIBERO，不训练、不编码画面、不仿真）。

每个正式套件（Spatial / Object / Goal / LIBERO-10）单独一份：
  inputs_<suite>.npz      画面、状态、目标动作（处理方式与 libero_suite_pilot_v1 完全相同）+ 该套件要用到的全部指令的 CLIP token
  normalizer_<suite>.json 只用该套件的数据拟合
  tasks_<suite>.json      任务、BDDL、官方初始状态，以及每个任务的换说法和反事实 donor（指向 token 表的下标）
另写 inputs_receipt.json（各文件 sha256）。

语言来源：
  - 换说法：reports/libero_paraphrase_bank_20261112/libero_paraphrase_bank_v1.json（用户 2026-11-12 确认）只取训练用 5 条；测试用 5 条不进训练包。
  - 反事实：reports/libero_counterfactual_table_20261112/counterfactual_table_v1.json（方案 a）。

用法：training_cache/libero_native_env_v1/Scripts/python.exe tools/prepare_libero_four_conditions_20261112.py
"""
import hashlib
import json
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
PKG = ROOT / 'deployment/libero_four_conditions_v1'
sys.path.insert(0, str(PKG))
DATA = Path('F:/LIBERO')
CLIP = ROOT.parent / 'hf_cache/models--openai--clip-vit-large-patch14/snapshots/32bd64288804d66eefd0ccbe215aa642df71cc41'
LIBERO_PKG = ROOT / 'training_cache/libero_author_8f1084e/libero/libero'
BANK = ROOT / 'reports/libero_paraphrase_bank_20261112/libero_paraphrase_bank_v1.json'
CF = ROOT / 'reports/libero_counterfactual_table_20261112/counterfactual_table_v1.json'
PILOT_RECEIPT = ROOT / 'deployment/libero_suite_pilot_v1/inputs_receipt.json'
SUITES = ['libero_spatial', 'libero_object', 'libero_goal', 'libero_10']


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(4 * 1024 ** 2), b''):
            h.update(block)
    return h.hexdigest()


def main():
    import h5py
    import numpy as np
    from transformers import CLIPTokenizer
    from native_data import causal_chunks, fit_normalizer, proprio_features, normalize_actions
    started = time.monotonic()
    bank = json.loads(BANK.read_text(encoding='utf-8'))
    cf = json.loads(CF.read_text(encoding='utf-8'))
    if not bank.get('confirmed_by_user'):
        raise ValueError('换说法清单还没确认')
    para = {(t['suite'], t['task_index']): t for t in bank['tasks']}
    cft = {t['key']: t for t in cf['tasks']}
    originals = [t['instruction'] for t in cf['tasks']]           # 40 条原指令，按 cf 表顺序（套件顺序 + 任务顺序）
    keys = [t['key'] for t in cf['tasks']]
    tokenizer = CLIPTokenizer.from_pretrained(CLIP, local_files_only=True)
    pilot = json.loads(PILOT_RECEIPT.read_text(encoding='utf-8'))
    receipt = {'format': 'libero-four-conditions-inputs-v1', 'package': 'libero_four_conditions_v1',
               'paraphrase_bank_sha256': sha(BANK), 'counterfactual_table_sha256': sha(CF),
               'text_parameter_names': pilot['text_parameter_names'], 'text_parameters_sha256': pilot['text_parameters_sha256'],
               'observation_action_alignment': 'obs[i] post action[i]; target starts at action[i+1]',
               'target_supervised': True, 'zero_shot': False, 'suites': {}}
    for suite in SUITES:
        out = PKG / ('inputs_%s.npz' % suite)
        if out.exists():
            raise FileExistsError(str(out) + ' 已存在，不覆盖')
        files = sorted((DATA / suite).glob('*_demo.hdf5'))
        if len(files) != 10:
            raise ValueError('需要 10 个任务: ' + suite)
        # 该套件的 token 表：先是 40 条原指令（donor 也从这里取），再是本套件 10 个任务 x 5 条训练换说法
        texts = list(originals)
        parts, train_proprio, train_actions, task_rows = [], [], [], []
        for task_id, path in enumerate(files):
            name = path.name[:-len('_demo.hdf5')]
            key = '%s/%d' % (suite, task_id)
            with h5py.File(path, 'r') as f:
                group = f['data']
                meta = json.loads(group.attrs['env_args'])
                if group.attrs['macros_image_convention'] != 'opengl' or meta['env_kwargs']['control_freq'] != 20:
                    raise ValueError('画面方向或控制频率不同: ' + name)
                instruction = json.loads(group.attrs['problem_info'])['language_instruction'].strip()
                if instruction != para[(suite, task_id)]['instruction'] or instruction != cft[key]['instruction']:
                    raise ValueError('指令和换说法清单或反事实表不一致: ' + name)
                demos = sorted(group.keys(), key=lambda k: int(k.split('_')[1]))
                if len(demos) != 50:
                    raise ValueError('每个任务需要 50 条示教: ' + name)
                lengths = []
                for dk in demos:
                    demo = group[dk]
                    actions = demo['actions'][:].astype(np.float32)
                    targets, mask = causal_chunks(actions)
                    count = len(targets)
                    rgb = demo['obs/agentview_rgb'][:count]
                    proprio = np.concatenate((demo['obs/joint_states'][:count], demo['obs/gripper_states'][:count]), axis=1).astype(np.float32)
                    if rgb.shape != (count, 128, 128, 3) or not np.isfinite(proprio).all():
                        raise ValueError('观测形状或数值异常: ' + name + dk)
                    if not np.all(np.isin(actions[:, 6], (-1.0, 1.0))):
                        raise ValueError('夹爪命令不是 ±1，无法定义"保持当前夹爪": ' + name + dk)
                    train_proprio.append(proprio); train_actions.append(actions[1:])
                    parts.append({'images': rgb, 'raw_proprio': proprio, 'raw_targets': targets, 'mask': mask,
                                  'hold_gripper': actions[:count, 6].copy(),   # 当前夹爪命令 = 产生 obs[i] 的 action[i] 的夹爪值
                                  'task_id': np.full(count, task_id, np.int8),
                                  'demo_id': np.full(count, int(dk.split('_')[1]), np.int16),
                                  'obs_index': np.arange(count, dtype=np.int16)})
                    lengths.append(len(actions))
            bddl = LIBERO_PKG / 'bddl_files' / suite / (name + '.bddl')
            init = LIBERO_PKG / 'init_files' / suite / (name + '.pruned_init')
            if not bddl.is_file() or not init.is_file():
                raise FileNotFoundError('缺少 BDDL 或官方初始状态: ' + name)
            para_idx = []
            for p in para[(suite, task_id)]['train_paraphrases']:
                para_idx.append(len(texts)); texts.append(p)
            donor_idx = [keys.index(d['key']) for d in cft[key]['donors']]
            if not donor_idx or keys.index(key) in donor_idx:
                raise ValueError('donor 表异常: ' + key)
            task_rows.append({'task_id': task_id, 'task': name, 'instruction': instruction, 'original_text': keys.index(key),
                              'paraphrase_texts': para_idx, 'donor_texts': donor_idx,
                              'test_paraphrases': para[(suite, task_id)]['test_paraphrases'],
                              'bddl': 'bddl_files/%s/%s.bddl' % (suite, name), 'bddl_sha256': sha(bddl),
                              'init_states': 'init_files/%s/%s.pruned_init' % (suite, name), 'init_states_sha256': sha(init),
                              'source_hdf5_sha256': sha(path), 'demos': 50, 'frames': int(sum(lengths) - len(lengths)),
                              'demo_ticks_mean': float(np.mean(lengths)), 'demo_ticks_max': int(max(lengths))})
            print('TASK', suite, task_id, name, task_rows[-1]['frames'], flush=True)
        normalizer = fit_normalizer(np.concatenate(train_proprio), np.concatenate(train_actions))
        normalizer['scope'] = suite + ' 10 个任务 x 50 条示教全部帧；常数维度精确解码为训练常数'
        arrays = {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}
        arrays['proprio'] = proprio_features(arrays.pop('raw_proprio'), normalizer)
        arrays['targets'] = normalize_actions(arrays.pop('raw_targets'), normalizer) * arrays['mask']
        tokens = tokenizer(texts, padding=True, truncation=True, max_length=77, return_tensors='np')
        if tokens['attention_mask'].sum(1).max() >= 77:
            raise ValueError('有指令超过 77 个 token 被截断')
        arrays['text_input_ids'] = tokens['input_ids']; arrays['text_attention_mask'] = tokens['attention_mask']
        np.savez_compressed(out, **arrays)
        (PKG / ('normalizer_%s.json' % suite)).write_text(json.dumps(normalizer, indent=2) + '\n', encoding='utf-8')
        (PKG / ('tasks_%s.json' % suite)).write_text(json.dumps({'suite': suite, 'texts': texts, 'tasks': task_rows},
                                                                indent=1, ensure_ascii=False) + '\n', encoding='utf-8')
        receipt['suites'][suite] = {'frames': int(len(arrays['task_id'])), 'texts': len(texts),
                                    'inputs_sha256': sha(out), 'inputs_bytes': out.stat().st_size,
                                    'normalizer_sha256': sha(PKG / ('normalizer_%s.json' % suite)),
                                    'tasks_sha256': sha(PKG / ('tasks_%s.json' % suite))}
        print('SUITE', suite, json.dumps(receipt['suites'][suite]), flush=True)
    receipt['elapsed_seconds'] = time.monotonic() - started
    (PKG / 'inputs_receipt.json').write_text(json.dumps(receipt, indent=2) + '\n', encoding='utf-8')
    print('DONE %.0f s' % receipt['elapsed_seconds'])


if __name__ == '__main__':
    main()

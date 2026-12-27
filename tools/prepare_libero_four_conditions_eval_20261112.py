"""准备四条件正式评测包 deployment/libero_four_conditions_eval_v1/（本机，不仿真、不评测）。

写出：
  eval_texts.json   40 个任务的评测指令：原指令 + 5 条测试换说法（用户 2026-11-12 确认的清单 v1），以及 CLIP token
                    （全部 240 条补到同一长度；集群上没有 tokenizer 文件，所以在本机先切好）
  eval_chunks.json  评测作业分组：和训练 chunks.json 一一对应（训练第 K 组完成后才评测第 K 组）
并从训练包复制模型、数据处理、冻结编码器的代码（字节完全相同）。

用法：training_cache/libero_native_env_v1/Scripts/python.exe tools/prepare_libero_four_conditions_eval_20261112.py
"""
import hashlib
import json
from pathlib import Path
import shutil

ROOT = Path(__file__).resolve().parents[1]
TRAIN = ROOT / 'deployment/libero_four_conditions_v1'
PKG = ROOT / 'deployment/libero_four_conditions_eval_v1'
BANK = ROOT / 'reports/libero_paraphrase_bank_20261112/libero_paraphrase_bank_v1.json'
CLIP = ROOT.parent / 'hf_cache/models--openai--clip-vit-large-patch14/snapshots/32bd64288804d66eefd0ccbe215aa642df71cc41'
SUITES = ['libero_spatial', 'libero_object', 'libero_goal', 'libero_10']
COPY = ['native_policy.py', 'native_data.py', 'frozen_encoders.py', 'text_config.json',
        'code/frozen_visual_backbone.py', 'vendor/adapter.py', 'vendor/diffusion_decoder.py']


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def main():
    from transformers import CLIPTokenizer
    bank = read(BANK)
    if not bank.get('confirmed_by_user'):
        raise ValueError('换说法清单还没确认')
    PKG.mkdir(parents=True, exist_ok=True)
    for name in COPY:
        (PKG / name).parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(TRAIN / name, PKG / name)
        assert sha(TRAIN / name) == sha(PKG / name)
    tokenizer = CLIPTokenizer.from_pretrained(CLIP, local_files_only=True)
    rows, texts = [], []
    for suite in SUITES:
        tasks = read(TRAIN / ('tasks_%s.json' % suite))['tasks']
        bank_rows = {t['task_index']: t for t in bank['tasks'] if t['suite'] == suite}
        for t in tasks:
            b = bank_rows[t['task_id']]
            if b['instruction'] != t['instruction'] or b['test_paraphrases'] != t['test_paraphrases'] or len(b['test_paraphrases']) != 5:
                raise ValueError('训练包和换说法清单不一致: %s/%d' % (suite, t['task_id']))
            if set(b['test_paraphrases']) & set(b['train_paraphrases'] + [b['instruction']]):
                raise ValueError('测试说法和训练说法重复: %s/%d' % (suite, t['task_id']))
            rows.append({'suite': suite, 'task_id': t['task_id'], 'task': t['task'], 'bddl': t['bddl'], 'bddl_sha256': t['bddl_sha256'],
                         'init_states': t['init_states'], 'init_states_sha256': t['init_states_sha256'],
                         'texts': [t['instruction']] + list(b['test_paraphrases']), 'text_rows': list(range(len(texts), len(texts) + 6))})
            texts += rows[-1]['texts']
    tokens = tokenizer(texts, padding=True, truncation=True, max_length=77, return_tensors='np')
    if tokens['attention_mask'].sum(1).max() >= 77:
        raise ValueError('有指令超过 77 个 token')
    out = {'format': 'libero-four-conditions-eval-texts-v1', 'paraphrase_bank_sha256': sha(BANK),
           'note': 'texts[0] = 原指令（hdf5 language_instruction）；texts[1..5] = 测试换说法，训练中没出现过',
           'tasks': rows, 'input_ids': tokens['input_ids'].tolist(), 'attention_mask': tokens['attention_mask'].tolist()}
    (PKG / 'eval_texts.json').write_text(json.dumps(out, ensure_ascii=False) + '\n', encoding='utf-8')
    chunks = read(TRAIN / 'chunks.json')['chunks']
    runs = {r['name']: r for r in read(TRAIN / 'runs.json')['runs']}
    ev = {'format': 'libero-four-conditions-eval-chunks-v1',
          'note': '和训练 chunks.json 一一对应：训练第 K 组全部完成后，评测第 K 组（同一套件的 1 或 4 个模型依次评测）',
          'chunks': [{'index': c['index'], 'names': c['names'], 'suite': runs[c['names'][0]]['suite']} for c in chunks]}
    (PKG / 'eval_chunks.json').write_text(json.dumps(ev, indent=1) + '\n', encoding='utf-8')
    tp = read(TRAIN / 'protocol.json'); receipt = read(TRAIN / 'inputs_receipt.json')
    proto = {'format': 'libero-four-conditions-eval-protocol-v1', 'date': '2026-11-12',
             'purpose': 'Evaluate the 48 four-condition policies (teacher email 8, priority 1); target-supervised, not zero-shot',
             'plan': 'docs/LIBERO_FOUR_CONDITIONS_PLAN_20261108.md (decision 4: 50 original + 5 test paraphrases x 5 per task)',
             'training_package': 'libero_four_conditions_v1',
             'episodes_per_task': {'original': '50, official init states 0..49',
                                   'paraphrase': '5 held-out test paraphrases x 5 episodes; paraphrase k uses init states 5k..5k+4'},
             'max_policy_ticks': {'libero_spatial': 220, 'libero_object': 280, 'libero_goal': 300, 'libero_10': 520},
             'settle': '10 ticks of zero motion with gripper open before the policy starts',
             'execution': 'sample 16, execute 4, re-observe; no smoothing (2026-11-11 variants check)',
             'success': 'native BDDL goal check after every tick',
             'pairing': 'environment seed and diffusion noise depend only on suite, task and init state (not on condition, training seed, instruction or parallel batching)',
             'metrics': 'original success rate; paraphrase success rate; paraphrase gap = paraphrase rate - original rate on the same 25 init states',
             'local_project': str(ROOT).replace('\\', '/'), 'local_libero_root': 'training_cache/libero_author_8f1084e',
             'local_dino_assets': tp['local_dino_assets'], 'local_clip_assets': tp['local_clip_assets'],
             'dino_assets': tp['dino_assets'], 'clip_assets': tp['clip_assets'],
             'cluster_libero_root': '/projects/Zeroshot/libero_runtime_v1 (pinned simulator 8f1084e, from libero_simulator_assets_8f1084e_v1.zip)',
             'cluster_python': '/projects/Zeroshot/envs/libero-eval-v1/bin/python (EGL rendering worked in job 228153, 2026-10-26)',
             'text_binding': {'text_parameter_names': receipt['text_parameter_names'], 'text_parameters_sha256': receipt['text_parameters_sha256']},
             'target_supervised': True, 'zero_shot': False}
    (PKG / 'protocol.json').write_text(json.dumps(proto, indent=1) + '\n', encoding='utf-8')
    print('texts', len(texts), 'token length', tokens['input_ids'].shape[1], 'chunks', len(chunks))


if __name__ == '__main__':
    main()

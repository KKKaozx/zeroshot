"""位置 B：VLA-Adapter 的 Qwen 只读指令（同样的提示词，不给图像），保存指令各词在全部 25 层的表示。
和初始状态无关，每种文字一次。只保存，不计算任何差距。输出 <output>/repr/language/task<T>.npz。"""
import argparse, json, os, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import evaluate_para as ev
ap = argparse.ArgumentParser(); ap.add_argument('--output', type=Path, required=True); a = ap.parse_args()
out = a.output.resolve() / 'repr/language'; out.mkdir(parents=True, exist_ok=True)
os.environ.update(HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1', TF_CPP_MIN_LOG_LEVEL='3', WANDB_MODE='disabled')
vla = ev.ROOT / 'training_cache/vla_adapter_src'; ck = ev.ROOT / 'training_cache/vla_adapter_ckpt/LIBERO-Goal-Pro'
os.chdir(vla); sys.argv.append('libero'); sys.path.insert(0, str(vla))
import tensorflow as tf; tf.config.set_visible_devices([], 'GPU')
import numpy as np, torch
from experiments.robot.openvla_utils import get_action_head, get_processor
from experiments.robot.robot_utils import get_model
class Cfg:
    model_family = 'openvla'; pretrained_checkpoint = str(ck); use_l1_regression = True; use_minivlm = True; num_diffusion_steps = 50; use_film = False
    num_images_in_input = 2; use_proprio = True; center_crop = True; num_open_loop_steps = 8; unnorm_key = 'libero_goal'; load_in_8bit = False
    load_in_4bit = False; task_suite_name = 'libero_goal'; save_version = 'vla-adapter'; use_pro_version = True
m = get_model(Cfg()); m.set_version('vla-adapter'); proc = get_processor(Cfg()); rec = ev.Recorder(m, get_action_head(Cfg(), m.llm_dim), proc, out)
A = '<|im_start|>system\nYou are Qwen, created by Alibaba Cloud. You are a helpful assistant.<|im_end|>\n<|im_start|>user\nWhat action should the robot take to '
by = {}
for t, text, ids in ev.plan('full'): by.setdefault(t, []).append((text, ids[0]))
n = 0
for t, rows in sorted(by.items()):
    d = {}
    for text, key in rows:
        tok = proc.tokenizer(A + text.lower() + '?<|im_end|>\n<|im_start|>assistant\n')['input_ids']; i, j = rec.span(text, tok)
        with torch.inference_mode():
            e = m.get_input_embeddings()(torch.tensor([tok], device='cuda'))
            h = m.language_model(inputs_embeds=e, attention_mask=torch.ones(1, len(tok), device='cuda', dtype=torch.long), output_hidden_states=True, return_dict=True, use_cache=False).hidden_states
        x = np.stack([y[0, i:j].float().cpu().numpy().astype(np.float16) for y in h])
        assert x.shape[0] == 25 and np.isfinite(x).all(); d[key] = x; n += 1
    np.savez(out / ('task%d.npz' % t), **d); print('task', t, len(d), flush=True)
print('LANGUAGE_DONE', n)

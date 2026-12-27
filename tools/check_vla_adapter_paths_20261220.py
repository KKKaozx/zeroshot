"""Where can the instruction reach VLA-Adapter's action head? (design check, 2026-12-20)
Uses only two ORIGINAL Goal instructions and one random image. No paraphrase and no margin is computed here."""
import sys, os, json
from pathlib import Path
R = Path(__file__).resolve().parents[1]; V = R/'training_cache/vla_adapter_src'; C = R/'training_cache/vla_adapter_ckpt/LIBERO-Goal-Pro'
sys.argv.append('libero'); os.environ.update(HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1', TF_CPP_MIN_LOG_LEVEL='2')
os.chdir(V); sys.path.insert(0, str(V))
import tensorflow as tf; tf.config.set_visible_devices([], 'GPU')
import numpy as np, torch
from experiments.robot.openvla_utils import get_action_head, get_processor, get_proprio_projector
from experiments.robot.robot_utils import get_action, get_model
class Cfg:
    model_family='openvla'; pretrained_checkpoint=str(C); use_l1_regression=True; use_minivlm=True; num_diffusion_steps=50; use_film=False
    num_images_in_input=2; use_proprio=True; center_crop=True; num_open_loop_steps=8; unnorm_key='libero_goal_no_noops'; load_in_8bit=False
    load_in_4bit=False; task_suite_name='libero_goal'; save_version='vla-adapter'; use_pro_version=True
cfg=Cfg(); m=get_model(cfg); m.set_version('vla-adapter'); pp=get_proprio_projector(cfg,m.llm_dim,proprio_dim=8); ah=get_action_head(cfg,m.llm_dim); pr=get_processor(cfg)
if cfg.unnorm_key not in m.norm_stats: cfg.unnorm_key='libero_goal'
cap={}
orig=ah.predict_action
def hook(h,*a,**k): cap['h']=h.detach().float().cpu(); return orig(h,*a,**k)
ah.predict_action=hook
rng=np.random.default_rng(0); obs={'full_image':rng.integers(0,255,(224,224,3),dtype=np.uint8),'wrist_image':rng.integers(0,255,(224,224,3),dtype=np.uint8),'state':np.zeros(8)}
H=[]
for t in ['turn on the stove','put the bowl on the plate']:
    get_action(cfg,m,obs,t,processor=pr,action_head=ah,proprio_projector=pp,noisy_action_projector=None,use_film=False,use_minivlm=True); H.append(cap['h'][0])
n=ah.num_task_tokens; d=(H[0]-H[1]).abs()
out={'shape_layers_tokens_dim':list(H[0].shape),'num_task_tokens':n,
 'llm_attention':type(m.language_model.model.layers[0].self_attn).__name__, 'llm_is_causal':getattr(m.language_model.model.layers[0].self_attn,'is_causal',None),
 'image_tokens_max_abs_diff_per_layer':[round(float(x),5) for x in d[:,:n].amax((1,2))],
 'query_tokens_max_abs_diff_per_layer':[round(float(x),3) for x in d[:,n:].amax((1,2))],
 'layer0_query_positions_that_differ':torch.where(d[0,n:].amax(-1)>0)[0].tolist(),
 'gate_tanh_task':[round(float(torch.tanh(b.gating_factor.float())),3) for b in ah.model.mlp_resnet_blocks],
 'params_M':round(sum(p.numel() for p in m.parameters())/1e6,1),'gpu_peak_GB':round(torch.cuda.max_memory_allocated()/2**30,2)}
(R/'reports/competing_task_design_20261220/vla_adapter_paths.json').write_text(json.dumps(out,indent=1)); print(json.dumps(out))

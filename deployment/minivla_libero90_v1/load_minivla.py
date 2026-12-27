"""Load the released MiniVLA (wrist image + VQ action chunks, LIBERO-90) offline, without changing the official code.
Differences from the official loader, all needed here:
  - image_sequence_len = 2 (third-person + wrist); the official loader would use 1 for this checkpoint;
  - the vision encoders are built without downloading ImageNet-style weights, because the checkpoint contains them (checked);
  - the Qwen tokenizer and config come from the local folder; weights are read with weights_only=True."""
import os, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]; D = ROOT/'training_cache/minivla_20261220'
CKPT = D/'model/checkpoints/step-110000-epoch-24-loss=0.3550.pt'

def load(device='cuda'):
    os.environ.update(HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1', TF_CPP_MIN_LOG_LEVEL='3', WANDB_MODE='disabled', PRISMATIC_DATA_ROOT=str(D))   # only read by training configs
    sys.path[:0] = [str(next((D/'src/openvla-mini').iterdir())), str(next((D/'src/vq_bet_official').iterdir()))]
    import timm, torch
    create, tload = timm.create_model, torch.load
    keys = torch.load(str(CKPT), map_location='cpu', mmap=True, weights_only=True)['model'].keys()
    assert {'vision_backbone', 'projector', 'llm_backbone'} <= set(keys), keys
    def load_safe(f, *a, **k):
        k.update(map_location='cpu', weights_only=True)
        if Path(f) == CKPT: k['mmap'] = True
        return tload(str(f), *a, **k)
    old = os.getcwd(); os.chdir(D)          # the action codec is looked up in ./vq
    try:
        timm.create_model = lambda *a, **k: create(*a, **{**k, 'pretrained': False}); torch.load = load_safe
        from prismatic.models.backbones.llm import qwen25
        qwen25.QWEN25_MODELS['qwen25-0_5b-extra']['hf_hub_path'] = str(D/'qwen25_0_5b')
        from prismatic.models.load import load_vla
        vla = load_vla(str(CKPT), hf_token=None, load_for_training=False, image_sequence_len=2)
    finally:
        timm.create_model, torch.load = create, tload; os.chdir(old)
    if device == 'cpu': vla.enable_mixed_precision_training = False
    else:
        vla.vision_backbone.to(dtype=vla.vision_backbone.half_precision_dtype); vla.to(dtype=vla.llm_backbone.half_precision_dtype); vla.to(device)
    return vla

def to_env(action):
    """Dataset gripper (0 close, 1 open) -> environment gripper (-1 open, +1 close), as in the official evaluation."""
    import numpy as np
    a = np.asarray(action, dtype=float).copy(); a[-1] = -np.sign(2*a[-1]-1); return a

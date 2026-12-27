"""两种冻结图像编码器，接口相同：输入 CLIP 归一化的 224 画面，输出 [B, 257, 1024]（CLS + 256 个 patch）。

dinov2：和主实验完全相同（code/frozen_visual_backbone.py）。
clip  ：OpenAI CLIP ViT-L/14 的图像部分，取最后一层输出 last_hidden_state（不经过 post_layernorm），
        和早先 Push-T / Bridge 对比里的取法相同（code/models.py）。文字编码器两种情况都是 CLIP。
"""
import hashlib
from pathlib import Path

CLIP_VISION_SHA = '27d1c34d4f64e02af6d369a09c603d013e59caf22b7b39b209d4dced9f4cb76b'


def clip_vision_weights(directory):
    directory = Path(directory)
    keep = lambda n: n.startswith('vision_model.') and not n.endswith('position_ids')
    if (directory / 'model.safetensors').is_file():
        from safetensors import safe_open
        with safe_open(directory / 'model.safetensors', framework='pt', device='cpu') as f:
            return {n: f.get_tensor(n) for n in f.keys() if keep(n)}
    import torch
    return {n: v for n, v in torch.load(directory / 'pytorch_model.bin', map_location='cpu', weights_only=True).items() if keep(n)}


def digest(weights):
    h = hashlib.sha256()
    for name, value in sorted(weights.items()):
        h.update(name.encode()); h.update(value.contiguous().numpy().tobytes())
    return h.hexdigest()


def check_clip_vision(directory):
    weights = clip_vision_weights(directory)
    if digest(weights) != CLIP_VISION_SHA:
        raise ValueError('CLIP 图像编码器权重和预期不同: ' + str(directory))
    return weights


def load_vision(kind, dino_assets, clip_assets):
    if kind == 'dinov2':
        from frozen_visual_backbone import FrozenDinoVision, dino_config
        return FrozenDinoVision(dino_config(dino_assets)).cuda().requires_grad_(False).eval()
    if kind != 'clip':
        raise ValueError('未知图像编码器: ' + str(kind))
    from transformers import CLIPVisionModel, CLIPVisionConfig
    weights = check_clip_vision(clip_assets)
    config = CLIPVisionConfig(hidden_size=1024, intermediate_size=4096, num_hidden_layers=24, num_attention_heads=16,
                              image_size=224, patch_size=14, hidden_act='quick_gelu', layer_norm_eps=1e-5, projection_dim=768)
    config._attn_implementation = 'eager'
    model = CLIPVisionModel(config)
    expected = {k for k in model.state_dict() if not k.endswith('position_ids')}
    if expected != set(weights):   # Transformers 5.x 的名字没有 vision_model. 前缀
        weights = {k[len('vision_model.'):]: v for k, v in weights.items()}
    if expected != set(weights):
        raise ValueError('CLIP 图像编码器的参数名对不上')
    missing, unexpected = model.load_state_dict(weights, strict=False)
    if unexpected or any(not k.endswith('position_ids') for k in missing):
        raise ValueError('CLIP 图像编码器没有完整载入')
    return model.cuda().requires_grad_(False).eval()

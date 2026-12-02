#!/usr/bin/env bash
# 在登录节点运行一次（需要联网）：建 VLA-Adapter 评测环境、放好源码、下载 4 个官方 Pro 模型。
# 不改动任何已有环境（envs/libero-eval-v1、multitask-preflight-v1 等），不提交作业。
# 用法：cd /projects/Zeroshot/vla_adapter_eval_v1 && bash setup_env.sh
set -euo pipefail
ROOT=/projects/Zeroshot
PKG="$ROOT/vla_adapter_eval_v1"
ENV="$ROOT/envs/vla-adapter-v1"
BASE="$ROOT/envs/bridge-diffusion/bin/python"   # 已有的 Python 3.10，只用来建新的 venv
cd "$PKG"
sha256sum -c --quiet SHA256SUMS
"$BASE" -c 'import sys; assert sys.version_info[:2] == (3, 10), sys.version; print("base python", sys.version.split()[0])'
USED=$(du -sB1G "$ROOT/" | cut -f1); echo "Project folder uses about ${USED} GB of 200 GB (this setup adds about 18 GB)"
[[ "$USED" -lt 175 ]] || { echo 'Less than 25 GB left in the project folder; stopping'; exit 1; }
export PIP_NO_CACHE_DIR=1 PYTHONNOUSERSITE=1 TMPDIR="$ROOT/tmp_vla_setup"
mkdir -p "$TMPDIR"
# 1. 环境（不继承别的环境的包）
if [[ ! -x "$ENV/bin/python" ]]; then
  "$BASE" -m venv "$ENV"
fi
"$ENV/bin/python" -m pip install --upgrade "pip<25"
"$ENV/bin/python" -m pip install torch==2.2.0 torchvision==0.17.0 --index-url https://download.pytorch.org/whl/cu118
"$ENV/bin/python" -m pip install -r requirements_eval.txt
"$ENV/bin/python" -m pip install --no-deps tensorflow-graphics==2021.12.3 "dlimp @ git+https://github.com/moojink/dlimp_openvla"
# 2. VLA-Adapter 源码（包里带的固定版本 23fa0c9，去掉了视频和日志）
if [[ ! -d "$ROOT/vla_adapter_src/prismatic" ]]; then
  mkdir -p "$ROOT/vla_adapter_src"
  tar -xzf vla_adapter_src_23fa0c9.tar.gz -C "$ROOT/vla_adapter_src"
fi
# 3. 官方 Pro 模型（每个约 2.96 GB）
mkdir -p "$ROOT/vla_adapter_ckpt"
HF_HUB_OFFLINE=0 HF_HOME="$TMPDIR/hf_home" "$ENV/bin/python" - <<'PY'
from huggingface_hub import snapshot_download
for name in ['LIBERO-Spatial-Pro', 'LIBERO-Object-Pro', 'LIBERO-Goal-Pro', 'LIBERO-Long-Pro']:
    p = snapshot_download('VLA-Adapter/' + name, local_dir='/projects/Zeroshot/vla_adapter_ckpt/' + name)
    print('downloaded', p, flush=True)
PY
rm -rf "$TMPDIR"
# 4. 导入检查（CPU，不跑仿真）
cd "$ROOT/vla_adapter_src"
"$ENV/bin/python" - <<'PY'
import sys; sys.argv.append('libero')
import tensorflow as tf; tf.config.set_visible_devices([], 'GPU')
import torch, transformers, timm, mujoco, robosuite
from experiments.robot.openvla_utils import get_vla, resize_image_for_policy
from prismatic.vla.constants import NUM_ACTIONS_CHUNK, PROPRIO_DIM
assert (NUM_ACTIONS_CHUNK, PROPRIO_DIM) == (8, 8)
print('SETUP OK torch', torch.__version__, 'transformers', transformers.__version__, 'mujoco', mujoco.__version__, 'tf', tf.__version__)
PY
du -sh "$ENV" "$ROOT/vla_adapter_ckpt"

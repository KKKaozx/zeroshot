"""临时诊断：生成低噪声合成缓存。用法: make_low_noise.py <输出目录> <n_train> <noise>"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from diag_more_data import make_cache_chunked  # noqa: E402

make_cache_chunked(Path(sys.argv[1]), n_train=int(sys.argv[2]), noise=float(sys.argv[3]))
print('cache written', sys.argv[1:])

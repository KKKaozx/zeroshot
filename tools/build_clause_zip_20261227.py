"""把 deployment/libero_clause_test_v1 打成小 zip（带校验和）。"""
from pathlib import Path
import hashlib, zipfile
src = Path('deployment/libero_clause_test_v1'); out = Path('cluster_packages/libero_clause_test_v1_20261227.zip'); assert not out.exists(), '已存在，不覆盖'
files = sorted(p for p in src.rglob('*') if p.is_file() and '__pycache__' not in p.parts and p.name != 'SHA256SUMS'); names = [p.relative_to(src).as_posix() for p in files]; assert not [n for n in names if n.startswith('.')], names
old = Path('deployment/libero_phrase_test_v2'); same = [n for n in names if (old/n).is_file() and (old/n).read_bytes() == (src/n).read_bytes()]; print('和词组检验的包逐字节相同的文件:', len(same), '；不同或新增:', [n for n in names if n not in same])
(src/'SHA256SUMS').write_bytes(''.join('%s  %s\n' % (hashlib.sha256((src/n).read_bytes()).hexdigest(), n) for n in names).encode())
with zipfile.ZipFile(out, 'w', zipfile.ZIP_DEFLATED) as z:
    for n in names+['SHA256SUMS']:
        data = (src/n).read_bytes(); assert not (n.endswith('.sh') and b'\r' in data), n
        i = zipfile.ZipInfo('libero_clause_test_v1/'+n, (2026, 12, 27, 12, 0, 0)); i.create_system = 3; i.external_attr = (0o100755 if n.endswith('.sh') else 0o100644) << 16; i.compress_type = zipfile.ZIP_DEFLATED; z.writestr(i, data)
print(out, out.stat().st_size, hashlib.sha256(out.read_bytes()).hexdigest())

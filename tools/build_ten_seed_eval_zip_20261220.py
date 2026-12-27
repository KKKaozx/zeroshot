"""把 deployment/libero_ten_seeds_eval_v1 打成小 zip。"""
from pathlib import Path
import hashlib, zipfile
src = Path('deployment/libero_ten_seeds_eval_v1'); out = Path('cluster_packages/libero_ten_seeds_eval_v1_20261220.zip')
names = [l.split('  ', 1)[1] for l in (src / 'SHA256SUMS').read_text(encoding='utf-8').splitlines()] + ['SHA256SUMS']
assert not out.exists(), '已存在，不覆盖'
with zipfile.ZipFile(out, 'w', zipfile.ZIP_DEFLATED) as z:
    for n in names:
        if n.startswith('inputs_') and n.endswith('.npz'):
            continue
        data = (src / n).read_bytes()
        if n.endswith('.sh'):
            assert b'\r' not in data, n
        i = zipfile.ZipInfo('libero_ten_seeds_eval_v1/' + n, (2026, 12, 20, 12, 0, 0)); i.create_system = 3
        i.external_attr = (0o100755 if n.endswith('.sh') else 0o100644) << 16; i.compress_type = zipfile.ZIP_DEFLATED
        z.writestr(i, data)
print(out, out.stat().st_size, hashlib.sha256(out.read_bytes()).hexdigest())

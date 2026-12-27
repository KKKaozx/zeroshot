"""给脚本用的小工具，只用标准库。
  list_chunks.py eval-names K I            第 K 组第 I 个评测进程要评测的名字
  list_chunks.py status <训练文件夹> <评测文件夹>   每个作业一行：阶段 编号 done/ready/notready
  list_chunks.py old <旧评测文件夹>          旧的 8 层 DINOv2 结果有几个
"""
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
CHUNKS = json.loads((HERE / 'chunks.json').read_text(encoding='utf-8'))['chunks']


def ok(p, key):
    return p.is_file() and bool(json.loads(p.read_text(encoding='utf-8')).get(key))


def main():
    if sys.argv[1] == 'eval-names':
        print(*CHUNKS[int(sys.argv[2])]['eval'][int(sys.argv[3])])
    elif sys.argv[1] == 'status':
        train, ev = Path(sys.argv[2]), Path(sys.argv[3]); rows = []
        for c in CHUNKS:
            t = all(ok(train / n / 'report.json', 'execution_complete') for n in c['names'])
            e = all(ok(ev / n / 'summary.json', 'complete') for part in c['eval'] for n in part)
            rows.append((c['index'], t, e))
        for k, t, e in rows:   # 已训练完的先评测，再训练新的
            print('eval', k, 'done' if e else 'ready' if t else 'notready')
        for k, t, e in rows:
            print('train', k, 'done' if t else 'ready')
    elif sys.argv[1] == 'old':
        names = ['libero_%s_none_s%d' % (s, k) for s in ('goal', 'object') for k in (42, 43, 44)]
        names += ['libero_spatial_none_s42'] + ['libero_%s_combined_s42' % s for s in ('goal', 'object', 'spatial')]
        found = sum(ok(Path(sys.argv[2]) / n / 'summary.json', 'complete') for n in names)
        print('old 8-layer DINOv2 results found: %d/%d' % (found, len(names)))


if __name__ == '__main__':
    main()

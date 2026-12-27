"""给本机大文件算 sha256 指纹，生成清单，供集群清理脚本只删除"本机有完全相同副本"的文件。

用法：python tools/local_fingerprints_20261111.py <输出清单> <文件夹1> [文件夹2 ...]
只算大于 10 MB 的文件；清单每行：sha256  字节数  本机路径。
"""
from concurrent.futures import ThreadPoolExecutor
import hashlib
import os
import sys

MIN_BYTES = 10 * 1024 * 1024


def sha(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for block in iter(lambda: f.read(8 * 1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def main():
    out, folders = sys.argv[1], sys.argv[2:]
    files = []
    for folder in folders:
        for d, _, names in os.walk(folder):
            for n in names:
                p = os.path.join(d, n)
                try:
                    if os.path.isfile(p) and not os.path.islink(p) and os.path.getsize(p) > MIN_BYTES:
                        files.append(p)
                except OSError:
                    pass
    print('files', len(files), 'GB', round(sum(os.path.getsize(p) for p in files) / 1e9, 1), flush=True)
    with ThreadPoolExecutor(4) as pool:
        digests = list(pool.map(sha, files))
    with open(out, 'w', encoding='utf-8', newline='\n') as f:
        for p, d in zip(files, digests):
            f.write('%s  %d  %s\n' % (d, os.path.getsize(p), p.replace(os.sep, '/')))
    print('wrote', out, len(files), flush=True)


if __name__ == '__main__':
    main()

"""集群清理：只删除"本机有完全相同副本"的大文件（sha256 和字节数都一致）。

默认只列出，不删除。加 --delete 才真正删除，并把删掉的文件记到 logs/cleanup_deleted_<时间>.txt。
不碰：envs、baseline_setup、DINO 资产、logs、正在用的试跑包、LIBERO 仿真资产。小于 10 MB 的文件（日志、报告）全部保留。

用法（集群）：
  python3 cluster_cleanup_matching_20261111.py local_reports_packages.sha256            # 只列出
  python3 cluster_cleanup_matching_20261111.py local_reports_packages.sha256 --delete   # 真正删除
"""
import hashlib
import os
import sys
import time

ROOT = '/projects/Zeroshot'
MIN_BYTES = 10 * 1024 * 1024
KEEP = {'envs', 'baseline_setup', 'dinov2_large_frozen_assets_20261023', 'logs', '.tmp',
        'libero_suite_pilot_v1', 'libero_suite_pilot_v1_20261110.zip',
        'libero_runtime_v1', 'libero_simulator_assets_8f1084e_v1.zip', 'scripts'}


def sha(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for block in iter(lambda: f.read(8 * 1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def main():
    manifest, delete = sys.argv[1], '--delete' in sys.argv[2:]
    local = {}
    for line in open(manifest, encoding='utf-8'):
        digest, size, path = line.rstrip('\n').split('  ', 2)
        local[(digest, int(size))] = path
    sizes = {s for _, s in local}
    print('本机清单：%d 个文件' % len(local), flush=True)
    matched, kept_big = [], {}
    for top in sorted(os.listdir(ROOT)):
        if top in KEEP:
            continue
        start = os.path.join(ROOT, top)
        walker = [(ROOT, [], [top])] if os.path.isfile(start) else os.walk(start)
        for d, _, names in walker:
            for n in names:
                p = os.path.join(d, n)
                if os.path.islink(p) or not os.path.isfile(p):
                    continue
                size = os.path.getsize(p)
                if size <= MIN_BYTES:
                    continue
                key = (sha(p), size) if size in sizes else None
                if key in local:
                    matched.append((p, size, local[key]))
                else:
                    kept_big[top] = kept_big.get(top, 0) + size
    total = sum(s for _, s, _ in matched)
    for p, s, l in matched:
        print('相同  %6.2f GB  %s  <->  本机 %s' % (s / 1e9, p[len(ROOT) + 1:], l))
    print('\n本机有相同副本的文件：%d 个，共 %.1f GB' % (len(matched), total / 1e9))
    print('没有本机副本、保留不动的大文件（按文件夹）：')
    for top, s in sorted(kept_big.items(), key=lambda x: -x[1]):
        print('  %6.1f GB  %s' % (s / 1e9, top))
    if not delete:
        print('\n这次只是列出，没有删除。确认后加 --delete 再运行。')
        return
    log = os.path.join(ROOT, 'logs', 'cleanup_deleted_%s.txt' % time.strftime('%Y%m%d_%H%M%S'))
    with open(log, 'w', encoding='utf-8') as f:
        for p, s, l in matched:
            os.remove(p)
            f.write('%s\t%d\t%s\n' % (p, s, l))
    print('\n已删除 %d 个文件，共 %.1f GB；记录在 %s' % (len(matched), total / 1e9, log))


if __name__ == '__main__':
    main()

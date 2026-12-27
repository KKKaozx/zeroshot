"""Move finished, large outputs from D: to F:. python this.py <group>. Copy -> read the copy back and compare sha256 -> only if every file of the group is identical: remove the originals one by one and leave a junction (folders). Resumable. The manifest stays in the archive."""
import hashlib, json, os, sys, time, _winapi
from pathlib import Path
R = Path('D:/ntu_related/dissertation/Zero_shot'); A = Path('F:/zero_shot_archive_20261225'); g = sys.argv[1]; B = 8*2**20
F = R/'reports/formal_vla_para_20261220/repr'
if g == 'para': dirs = sorted(p for p in F.glob('state*_task*') if p.is_dir()); files = []
elif g == 'smoke': dirs = [R/'reports/libero_suite_pilot_smoke_20261110']; files = []
elif g == 'zips': dirs = []; files = sorted(p for p in (R/'cluster_packages').glob('*.zip') if p.stat().st_mtime < time.mktime((2026, 11, 13, 0, 0, 0, 0, 0, -1)))
dirs = [d for d in dirs if not d.is_symlink() and not (os.lstat(d).st_file_attributes & 0x400)]      # already a junction: done earlier
todo = [(p, d) for d in dirs for p in sorted(d.rglob('*')) if p.is_file()]+[(p, None) for p in files]; total = sum(p.stat().st_size for p, _ in todo); print(g, len(dirs), 'folders', len(todo), 'files', round(total/2**30, 2), 'GB', flush=True)
if len(sys.argv) > 2: sys.exit()
A.mkdir(exist_ok=True); mf = A/('manifest_%s.jsonl' % g); done = {}
if mf.exists():
    for l in mf.read_text(encoding='utf-8').splitlines():
        try: q = json.loads(l); done[q['path']] = q
        except ValueError: pass
def sha(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        while b := f.read(B): h.update(b)
    return h.hexdigest()
t0 = last = time.time(); n = 0
with mf.open('a', encoding='utf-8') as m:
    for p, _ in todo:
        rel = p.relative_to(R).as_posix(); s = p.stat(); q = A/rel; n += s.st_size
        if rel in done and done[rel]['size'] == s.st_size and q.is_file() and q.stat().st_size == s.st_size: continue
        q.parent.mkdir(parents=True, exist_ok=True); h = hashlib.sha256()
        with open(p, 'rb') as a, open(q, 'wb') as b:
            while x := a.read(B): h.update(x); b.write(x)
            b.flush(); os.fsync(b.fileno())
        os.utime(q, (s.st_atime, s.st_mtime)); assert sha(q) == h.hexdigest(), rel; done[rel] = dict(path=rel, size=s.st_size, sha256=h.hexdigest()); m.write(json.dumps(done[rel])+'\n')
        if time.time()-last > 60: last = time.time(); m.flush(); print('%.1f / %.1f GB  %.0f s' % (n/2**30, total/2**30, last-t0), flush=True)
for p, _ in todo: rel = p.relative_to(R).as_posix(); assert done[rel]['size'] == p.stat().st_size == (A/rel).stat().st_size, rel
print('all copies identical; removing the originals', flush=True)
for p, _ in todo: p.unlink()
for d in dirs:
    for s in sorted((x for x in d.rglob('*') if x.is_dir()), key=lambda x: -len(x.parts)): s.rmdir()      # fails if anything is left
    d.rmdir(); _winapi.CreateJunction(str(A/d.relative_to(R)), str(d))
print('MOVED', g, len(todo), 'files', round(total/2**30, 2), 'GB', round(time.time()-t0), 's', flush=True)

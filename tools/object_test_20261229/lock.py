"""Writes the lock file (checksums) after the teacher has agreed: python lock.py "who agreed, when". Runs the self-test first; never overwrites a lock."""
import subprocess, sys, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent)); import design as d
f = d.D/'frozen_before_run.txt'; assert len(sys.argv) == 2 and sys.argv[1].strip(), 'say who agreed and when'; assert not f.exists(), 'already locked'; assert not list(d.O.glob('*.jsonl')), 'results exist already'
r = subprocess.run([sys.executable, '-X', 'utf8', '-B', str(Path(__file__).with_name('selftest.py'))]); assert r.returncode == 0, 'self-test failed'
f.write_text('Object test of "on top of": files fixed before the first episode, %s\nAgreement: %s\n' % (time.strftime('%Y-%m-%d %H:%M'), sys.argv[1])+''.join('%s  %s\n' % (d.sha(p), p.relative_to(d.R).as_posix()) for p in d.LOCKED), encoding='utf-8'); assert d.locked(); print(f.read_text(encoding='utf-8'))

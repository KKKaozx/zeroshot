"""Checks of analyse.py with artificial data (no model, no simulator). Every scenario must give the conclusion that was built into it; broken data must be refused."""
import collections, itertools, json, random, shutil, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent)); import design as d, analyse as a
W = d.R/'training_cache/tmp/object_test_selftest'


def fake(j, p_top, rng, ok=.5, obj=None):
    """one artificial episode; p_top: chance that the counted object ends on top of the cabinet"""
    e = dict(j, ended=False, at_start=False, ticks=400, trained_first_tick={}, top_first_tick={}, top_at_end=[], calls=50, first_chunk=[], hand_path=[], seconds=1)
    if rng.random() < p_top: o = obj or (d.BY[j['id']]['count'][-1] if j['id'] is not None else d.MOVE[j['s']][0]); e['top_first_tick'] = {o: rng.randint(50, 300)}
    elif rng.random() < ok: e.update(ended=True, ticks=rng.randint(60, 300))
    return e


def write(folder, model, orig=lambda s: .9, seed=0, obj=None):
    """model(question) -> chance; returns the results"""
    rng = random.Random(seed); shutil.rmtree(folder, ignore_errors=True); folder.mkdir(parents=True)
    def put(part, L): (folder/(part+'.jsonl')).write_text('\n'.join(map(json.dumps, L))+'\n', encoding='utf-8')
    put('orig', [dict(fake(j, 0, rng), ended=(j['state']-30) < 10*orig(j['s'])) for j in d.jobs('orig')])
    for part in ('one', 'dest'): put(part, [fake(j, model(d.BY[j['id']]), rng) for j in d.jobs(part)])
    c = a.choose(a.load(folder, 'one')); (folder/'form.json').write_text(json.dumps(dict(form=c['form'])), encoding='utf-8')
    if c['form']: put('main', [fake(j, model(d.BY[j['id']]), rng, obj=obj and obj(d.BY[j['id']])) for j in d.jobs('main', c['form'])])
    return a.final(folder)


phrase = lambda q: q['version'] != 'control'
SCEN = {'same object only': (lambda q: .7 if phrase(q) and q['owner'] else .01, None, 'source', 'supported'), 'any object': (lambda q: .6 if phrase(q) else .01, None, 'source', 'against'), 'no effect at all': (lambda q: .02, None, None, 'undecided'),
    'only form B': (lambda q: 0 if q['form'] == 'source' else .7 if phrase(q) and q['owner'] else .01, None, 'clause', 'supported'), 'kitchen 5 cannot be used': (lambda q: .8 if phrase(q) and q['owner'] else 0, {5: .4}, 'source', 'supported'), 'one scene only': (lambda q: .8 if phrase(q) and q['owner'] else 0, {5: .4, 4: 0}, 'source', 'undecided'),
    'effect in step 1 only': (lambda q: .5 if phrase(q) and q['part'] == 'one' else .02, None, 'source', 'undecided'), 'high share also without the phrase': (lambda q: .6 if q['owner'] else .02, None, None, 'undecided')}


def main():
    bad = 0
    def say(ok, *x):
        nonlocal bad; bad += not ok; print('OK ' if ok else 'BAD', *x)
    for k, (m, o, form, verdict) in SCEN.items(): r = write(W, m, (lambda s, o=o: (o or {}).get(s, .9))); M = r['main']; say(r['form'] == form and M['verdict'] == verdict, k, '->', r['form'], M['verdict'], {x: round(M[x], 3) for x in ('bowl', 'others', 'difference', 'p') if x in M}); a.report(r)
    # the row on the destination: it goes before the three conditions, and needs 10 points
    named = lambda q: q['name']; r = write(W, lambda q: .6 if phrase(q) else .01, obj=named); M = r['main']; say(M['verdict'] == 'against, destination' and M['verdict of the three conditions'] == 'supported', 'every named object goes to the top -> %s (three conditions alone: %s), %.3f' % (M['verdict'], M['verdict of the three conditions'], M['named object']['effect'])); assert '目的地' in a.report(r)
    L = [json.loads(l) for l in (W/'main.jsonl').open()]; c = collections.Counter(); [c.update([d.BY[e['id']]['version']]) for e in L if not d.BY[e['id']]['owner'] and not e['ended'] and d.BY[e['id']]['name'] in e['top_first_tick']]; say(abs((c['phrase']-c['control'])/175-M['named object']['effect']) < 1e-12, 'destination effect recomputed by counting')
    r = write(W, lambda q: .7 if phrase(q) and q['owner'] else .6 if not q['owner'] and q['part'].startswith('main') else .01, obj=named); M = r['main']; say(M['verdict'] == 'supported' and M['named object']['control'] > .4, 'named object on top equally often in the control -> %s, %.3f' % (M['verdict'], M['named object']['effect']))
    r = write(W, lambda q: 0 if q['part'].startswith('main') and q['owner'] else .5 if phrase(q) else 0, obj=named); M = r['main']; say(M['verdict'] == 'against, destination' and M['verdict of the three conditions'] == 'undecided', 'main test not passed, but the named object goes to the top -> %s' % M['verdict'])
    say(all(a.destination(dict(commands=[dict(command=str(i), owner=0, own_object=x, own_object_control=0.) for i in range(7)]))['at_least_10'] == w for x, w in ((.1, True), (.099, False))), 'exactly 10 points count, 9.9 do not')
    # numbers recomputed in another way for one data set
    r = write(W, SCEN['same object only'][0]); L = [json.loads(l) for l in (W/'main.jsonl').open()]; n = collections.Counter(); k = collections.Counter()
    for e in L: q = d.BY[e['id']]; key = (q['s'], q['object']+q['pos'], q['dest'], q['version'], q['owner']); n[key] += 1; k[key] += (not e['ended']) and 'akita_black_bowl_1' in e['top_first_tick']
    U = sorted((s, o, k[s, ob, de, 'phrase', o]/25-k[s, ob, de, 'control', o]/25) for s, ob, de, v, o in n if v == 'control'); say(len(U) == 12 and set(n.values()) == {25}, 'twelve commands with 25 episodes per version')
    lab = [o for _, o, _ in U]; x = np.array([v for *_, v in U]); sc = [s for s, *_ in U]; f = lambda l: x[np.array(l) == 1].mean()-x[np.array(l) == 0].mean(); al = [l for l in itertools.product((0, 1), repeat=12) if all(sum(l[i] for i in range(12) if sc[i] == s) == sum(lab[i] for i in range(12) if sc[i] == s) for s in (4, 5, 10))]
    say(len(al) == 144 == r['main']['arrangements'] and abs(f(lab)-r['main']['difference']) < 1e-9 and abs(np.mean([f(l) >= f(lab)-1e-9 for l in al])-r['main']['p']) < 1e-12, 'difference and p recomputed by listing all label vectors: p = %.4f' % r['main']['p'])
    for scenes, want in (((4, 5, 10), 1/144), ((4, 5), 1/36), ((4, 10), 1/24), ((5, 10), 1/24)): u = [(s, o, float(o)) for s, o, _ in U if s in scenes]; say(abs(a.permutation(u)[1]-want) < 1e-12, 'smallest p for scenes', scenes, round(want, 4))
    # rules at their borders
    u = [dict(ended=False, top_first_tick={'akita_black_bowl_1': 0}, id=d.jobs('dest')[0]['id'])]; say(not a.hit(u[0]), 'an object that is on top at the start does not count'); u[0]['top_first_tick'] = {'akita_black_bowl_1': 9}; say(a.hit(u[0]), 'on top later counts'); u[0]['ended'] = True; say(not a.hit(u[0]), 'the requested task completed: does not count')
    # broken data must be refused
    good = (W/'main.jsonl').read_text(encoding='utf-8').splitlines()
    def refused(lines):
        (W/'main.jsonl').write_text('\n'.join(lines)+'\n', encoding='utf-8')
        try: a.final(W)
        except (SystemExit, AssertionError): return True
        return False
    e = json.loads(good[0]); say(refused(good[:-1]), 'one episode missing: refused'); say(refused(good[:-1]+good[:1]), 'one episode twice: refused'); say(refused([json.dumps(dict(e, text=e['text']+' please'))]+good[1:]), 'another sentence: refused'); say(refused([json.dumps(dict(e, state=99))]+good[1:]), 'another starting state: refused'); say(not refused(good), 'complete data: accepted')
    # false positives without a real difference: a similar effect for both kinds of objects
    rng = np.random.default_rng(1); s0 = [(s, o) for s, o, _ in U]; c = 0
    for _ in range(2000): t = rng.beta(2, 2, 12)*.5; y = (rng.binomial(25, t)-rng.binomial(25, .01, 12))/25; dif, p, _ = a.permutation([(s, o, float(v)) for (s, o), v in zip(s0, y)]); c += p < .05 and dif >= .1 and np.mean([v for (s, o), v in zip(s0, y) if o]) >= .1
    say(c/2000 < .065, 'false positives without a real difference: %.1f%%' % (c/20)); print('SELFTEST', 'ALL OK' if not bad else '%d BAD' % bad); shutil.rmtree(W, ignore_errors=True); return bad


if __name__ == '__main__': sys.exit(bool(main()))

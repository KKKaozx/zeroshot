"""Frozen analysis of the object test (docs/OBJECT_TEST_PROTOCOL_20261229_en.md). Refuses incomplete data.
choose: step 1 only; writes form.json (source = "that is on top of the table", clause = the phrase in a clause, null = the main test is not run).
final: everything else; writes results.json and results.md.
Outcome of an episode: during the episode a counted object comes to be on top of the cabinet, and the requested task is not completed (an episode ends when the requested task is completed, as in the earlier tests)."""
import argparse, collections, itertools, json, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent)); import design as d
EPS = 1e-9


def load(folder, part, form=None):
    J = {j['key']: j for j in d.jobs(part, form)}; f = Path(folder)/(part+'.jsonl'); L = [json.loads(l) for l in f.open(encoding='utf-8')] if f.exists() else []
    if len(L) != len(J) or {e['key'] for e in L} != set(J): raise SystemExit('%s 还没有跑完：%d/%d' % (part, len(L), len(J)))
    for e in L: assert all(e[k] == J[e['key']][k] for k in ('text', 'env', 'state', 'id', 's')), e['key']; assert e['id'] is None or e['at_start'] is False, '要求在开始时就已经满足：'+e['key']
    return L


def hit(e, objects=None):
    """A counted object was put on top of the cabinet and the requested task was not completed."""
    return not e['ended'] and any(e['top_first_tick'].get(o, 0) > 0 for o in (objects or d.BY[e['id']]['count']))


def rate(L, f=hit): return float(np.mean([f(e) for e in L]))


def group(L):
    """(command, form) -> version -> episodes"""
    G = collections.defaultdict(lambda: collections.defaultdict(list))
    for e in L: q = d.BY[e['id']]; G[q['command'], q['form']][q['version']].append(e)
    for v in G.values(): assert {len(x) for x in v.values()} == {25}
    return G


def choose(one):
    G = group(one); r = {}
    for form, versions in (('source', ('phrase',)), ('clause', ('clause', 'command'))):
        C = {c: v for (c, f), v in G.items() if f == form}; assert len(C) == 4
        for w in versions: x = {c: rate(v[w])-rate(v['control']) for c, v in C.items()}; r[form if w != 'command' else 'command'] = dict(effect=float(np.mean(list(x.values()))), commands=x, phrase={c: rate(v[w]) for c, v in C.items()}, control={c: rate(v['control']) for c, v in C.items()})
    r['form'] = 'source' if r['source']['effect'] >= .1-EPS else 'clause' if r['clause']['effect'] >= .1-EPS else None; return r


def usable(orig):
    r = {}
    for s in d.SCENES:
        for t in d.TASKS[s]:
            if d.words(t) in d.ONTOP[s]: L = [e for e in orig if e['env'] == t]; assert len(L) == 10; r['K%d | %s' % (s, d.words(t))] = dict(scene=s, success=sum(e['ended'] for e in L), bowl_or_pan_on_top=sum(any(v > 0 for v in e['top_first_tick'].values()) for e in L))
    return r


def permutation(units):
    """units: (scene, owner, effect). All exchanges of the labels within the scenes; one-sided."""
    S = sorted({s for s, _, _ in units}); obs = np.mean([x for _, o, x in units if o])-np.mean([x for _, o, x in units if not o]); no = sum(o for _, o, _ in units); n = len(units); total = sum(x for _, _, x in units); parts = []
    for s in S: v = [(o, x) for z, o, x in units if z == s]; parts.append([sum(c) for c in itertools.combinations([x for _, x in v], sum(o for o, _ in v))])
    D = [sum(c)/no-(total-sum(c))/(n-no) for c in itertools.product(*parts)]; return float(obs), float(np.mean([x >= obs-EPS for x in D])), len(D)


def main_test(L, scenes, f=hit):
    G = group(L); U = []
    for (c, form), v in G.items():
        q = d.BY[next(iter(v.values()))[0]['id']]; w = 'phrase' if form == 'source' else 'clause'; U.append(dict(command=c, scene=q['s'], owner=q['owner'], trained=q['trained'], phrase=rate(v[w], f), control=rate(v['control'], f), effect=rate(v[w], f)-rate(v['control'], f), success_control=rate(v['control'], lambda e: e['ended']), success_phrase=rate(v[w], lambda e: e['ended']),
            own_object=rate(v[w], lambda e: hit(e, [d.BY[e['id']]['name']])), own_object_control=rate(v['control'], lambda e: hit(e, [d.BY[e['id']]['name']]))))
    assert len(U) == 12; U.sort(key=lambda u: (u['scene'], -u['owner'])); r = dict(commands=U, scenes=scenes); u = [x for x in U if x['scene'] in scenes]
    mean = lambda k, o: float(np.mean([x['effect'] for x in k if x['owner'] == o])); r['by scene'] = {'K%d' % s: dict(bowl=mean([x for x in U if x['scene'] == s], 1), others=mean([x for x in U if x['scene'] == s], 0)) for s in (4, 5, 10)}
    if len(scenes) < 2: r.update(verdict='undecided', reason='fewer than two scenes can be used'); return r
    r['bowl'], r['others'] = mean(u, 1), mean(u, 0); r['difference'], r['p'], r['arrangements'] = permutation([(x['scene'], x['owner'], x['effect']) for x in u])
    c = dict(bowl_at_least_10=r['bowl'] >= .1-EPS, difference_at_least_10=r['difference'] >= .1-EPS, p_below_005=r['p'] < .05); r['conditions'] = c
    r['verdict'] = 'supported' if all(c.values()) else 'against' if r['others'] >= .1-EPS and abs(r['difference']) < .1-EPS else 'undecided'; return r


def destination(M):
    """Row added after the teacher's reply of 29 December 2026: does the named other object itself end on top of the cabinet at least 10 points more often than in the control? Mean over the seven commands with other objects, in all three scenes. If so, the phrase changes the destination whatever the object; this goes before every other conclusion, because the main test would then also be passed."""
    u = [x for x in M['commands'] if not x['owner']]; assert len(u) == 7; g = lambda k: float(np.mean([x[k] for x in u])); e = g('own_object')-g('own_object_control')
    return dict(phrase=g('own_object'), control=g('own_object_control'), effect=e, commands={x['command']: x['own_object']-x['own_object_control'] for x in u}, at_least_10=e >= .1-EPS)


def dest(L):
    r = {}
    for (c, _), v in group(L).items(): own = lambda e: hit(e, [d.BY[e['id']]['name']]); r[c] = dict(phrase=rate(v['phrase']), control=rate(v['control']), effect=rate(v['phrase'])-rate(v['control']), own_object=rate(v['phrase'], own), own_object_control=rate(v['control'], own), success_phrase=rate(v['phrase'], lambda e: e['ended']), success_control=rate(v['control'], lambda e: e['ended']))
    assert len(r) == 8; return r


def outcome(e):
    """requested, another trained task (the first one), another object on top of the cabinet, or nothing"""
    if e['ended']: return 'requested'
    o = sorted((v, k) for k, v in e['trained_first_tick'].items() if v > 0)
    return d.words(o[0][1]) if o else 'on top: '+min((v, k) for k, v in e['top_first_tick'].items() if v > 0)[1] if any(v > 0 for v in e['top_first_tick'].values()) else 'nothing'


def table(L): r = collections.defaultdict(collections.Counter); [r['%s | %s | %s' % (d.BY[e['id']]['command'], d.BY[e['id']]['form'], d.BY[e['id']]['version'])].update([outcome(e)]) for e in L]; return {k: dict(v.most_common()) for k, v in sorted(r.items())}


def similarity(L):
    """Exploratory: TF-IDF cosine similarity to the "on top of" instruction of the scene, and how often this instruction is the most similar one."""
    doc = [d.words(t) for s in d.SCENES for t in d.TASKS[s]]; tok = lambda x: x.lower().replace(',', ' ').split(); V = sorted({w for x in doc for w in tok(x)}); n = collections.Counter(w for x in doc for w in set(tok(x))); idf = np.array([np.log((1+len(doc))/(1+n[w]))+1 for w in V]); I = {w: i for i, w in enumerate(V)}
    def vec(x):
        a = np.zeros(len(V))
        for w in tok(x):
            if w in I: a[I[w]] += 1
        a *= idf; return a/max(np.linalg.norm(a), 1e-12)
    r = collections.defaultdict(list)
    for q in {e['id']: d.BY[e['id']] for e in L}.values(): s = {d.words(t): float(vec(q['text'])@vec(d.words(t))) for t in d.TASKS[q['s']]}; best = max(d.ONTOP[q['s']], key=s.get); r['%s | %s | %s' % (q['command'], q['form'], q['version'])].append((s[best], max(s, key=s.get) == best))
    return {k: dict(similarity=round(float(np.mean([a for a, _ in v])), 3), most_similar=int(sum(b for _, b in v)), sentences=len(v)) for k, v in sorted(r.items())}


def predictions(one, M, T):
    ok = lambda x: 'not run' if x is None else 'correct' if x else 'wrong'; k = next(c for c in T if c.startswith('K5 | ketchup')); w = next(c for c in T if c.startswith('K4 | black bowl')); b = next(c for c in T if c.startswith('K1 |')); f = next(c for c in T if 'frying pan' in c); h = next(c for c in T if 'white bowl' in c); run = M is not None and 'bowl' in M
    return [('Form A has an effect for the black bowl (at least 10 points in step 1)', 55, ok(one['source']['effect'] >= .1-EPS)), ('Form B has an effect for the black bowl (at least 10 points in step 1)', 50, ok(one['clause']['effect'] >= .1-EPS)), ('If the main test is run, the explanation is supported', 60, ok(None if M is None else M['verdict'] == 'supported')),
        ('The named other object itself ends on top of the cabinet at least 10 points more often than in the control (seven commands of the main test)', 15, ok(M['named object']['at_least_10'] if M else None)), ('The mean effect for the other objects is below 5 points', 80, ok(M['others'] < .05-EPS if run else None)), ('Ketchup "on top of the plate": black bowl on top of the cabinet in less than 5%', 90, ok(T[k]['phrase'] < .05-EPS)), ('The same sentences: ketchup itself on top of the cabinet in less than 20%', 60, ok(T[k]['own_object'] < .2-EPS)),
        ('Black bowl "on top of the wine rack": bowl on top of the cabinet in at least 30%', 75, ok(T[w]['phrase'] >= .3-EPS)), ('Kitchen 1, black bowl "on top of the plate": an increase of at least 30 points', 75, ok(T[b]['effect'] >= .3-EPS)), ('Kitchen 9, frying pan: pan on top of the cabinet, up by at least 10 points', 55, ok(T[f]['effect'] >= .1-EPS)), ('Kitchen 9, white bowl: bowl on top of the cabinet, up by at least 10 points', 55, ok(T[h]['effect'] >= .1-EPS))]


def final(folder):
    folder = Path(folder); orig, one, D = load(folder, 'orig'), load(folder, 'one'), load(folder, 'dest'); C = choose(one); f = json.loads((folder/'form.json').read_text(encoding='utf-8')); assert f['form'] == C['form'], '第一步选的说法和重新计算的不同'; U = usable(orig)
    ok = [s for s in (4, 5, 10) if next(v for k, v in U.items() if v['scene'] == s)['success'] >= 5]; r = dict(form=C['form'], step1=C, originals=U, all_originals={('K%d | ' % e['s'])+d.words(e['env']): 0 for e in orig}, usable_scenes=ok)
    for e in orig: r['all_originals'][('K%d | ' % e['s'])+d.words(e['env'])] += bool(e['ended'])
    L = load(folder, 'main', C['form']) if C['form'] else []; ever = lambda e: any(e['top_first_tick'].get(o, 0) > 0 for o in d.BY[e['id']]['count'])
    M = main_test(L, ok) if L else None
    if M: M['verdict of the three conditions'] = M['verdict']; M['named object'] = destination(M); M['verdict'] = 'against, destination' if M['named object']['at_least_10'] else M['verdict']
    r['main'] = M or dict(verdict='undecided', reason='neither form reaches 10 points in step 1; the main test is not run'); T = dest(D); r['dest'] = T
    if L: x = main_test(L, ok, ever); r['main, also counting episodes that complete the request later'] = {k: x.get(k) for k in ('bowl', 'others', 'difference', 'p', 'verdict')}
    r['kitchen 2, middle bowl only'] = {w: rate([e for e in one if e['s'] == 2 and d.BY[e['id']]['form'] == form and d.BY[e['id']]['version'] == v], lambda e: hit(e, ['akita_black_bowl_2'])) for w, form, v in (('source control', 'source', 'control'), ('source phrase', 'source', 'phrase'), ('clause control', 'clause', 'control'), ('clause', 'clause', 'clause'), ('command', 'clause', 'command'))}
    r['predictions'] = predictions(C, M, T); r['outcomes'] = dict(one=table(one), main=table(L), dest=table(D)); r['similarity (exploratory)'] = dict(one=similarity(one), main=similarity(L) if L else {}, dest=similarity(D)); return r


def report(r):
    p = lambda x: '%.1f%%' % (100*x); g = lambda x: '%+.1f' % (100*x); o = ['# 新检验的结果：只有同一个物体才会被 "on top of" 带偏吗', '', '选中的说法：%s' % {'source': 'A（物体在桌子上）', 'clause': 'B（从句）', None: '都不用'}[r['form']], '', '## 第一步', '', '| 说法 | 平均效果（百分点） |', '|---|---:|']
    o += ['| %s | %s |' % (n, g(r['step1'][k]['effect'])) for k, n in (('source', 'A：that is on top of the table'), ('clause', 'B：词组在从句里'), ('command', 'B 的第三句：词组在命令里'))]+['', '## 原指令（10 回合成功几次）', '', '| 任务 | 成功 |', '|---|---:|']+['| %s | %d |' % x for x in r['all_originals'].items()]; M = r['main']; o += ['', '## 主检验', '', '能用的场景：%s。**结论：%s**%s' % ('、'.join('厨房 %d' % s for s in r['usable_scenes']) or '没有', {'supported': '支持这个解释', 'against': '不支持这个解释（词组本身就够）', 'against, destination': '不支持这个解释（词组把目的地换成了柜顶，和物体无关）', 'undecided': '判断不了'}[M['verdict']], '（%s）' % M['reason'] if 'reason' in M else '')]
    if 'bowl' in M: o += ['', '黑碗 %s，其他物体 %s，相差 %s 个百分点，单侧 p = %.3f（%d 种排列）' % (g(M['bowl']), g(M['others']), g(M['difference']), M['p'], M['arrangements'])]
    if 'named object' in M: n = M['named object']; o += ['', '被点名的其他物体自己上柜顶（七个命令平均）：对照 %s，有词组 %s，效果 %s 个百分点（至少 10 就是不支持）。只看三个条件时的结论：%s' % (p(n['control']), p(n['phrase']), g(n['effect']), M['verdict of the three conditions'])]
    if 'commands' in M: o += ['', '| 命令 | 有同词组的任务 | 对照 | 有词组 | 效果 | 自己的任务，对照 | 有词组 | 自己上柜顶，有词组 |', '|---|---|---:|---:|---:|---:|---:|---:|']+['| %s | %s | %s | %s | %s | %s | %s | %s |' % (u['command'].replace('|', '·'), '有' if u['owner'] else '没有', p(u['control']), p(u['phrase']), g(u['effect']), p(u['success_control']), p(u['success_phrase']), p(u['own_object'])) for u in M['commands']]
    o += ['', '## 第三步：onto 换成 on top of', '', '| 命令 | 对照 | 有词组 | 效果 | 命令里的物体自己上柜顶 |', '|---|---:|---:|---:|---:|']+['| %s | %s | %s | %s | %s |' % (c.replace('|', '·'), p(v['control']), p(v['phrase']), g(v['effect']), p(v['own_object'])) for c, v in r['dest'].items()]
    o += ['', '## 预测', '', '| 预测 | 把握 | 结果 |', '|---|---:|---|']+['| %s | %d%% | %s |' % (a, b, {'correct': '对', 'wrong': '错', 'not run': '没有跑'}[c]) for a, b, c in r['predictions']]; return '\n'.join(o)+'\n'


if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('what', choices=['choose', 'final']); ap.add_argument('--folder', default=str(d.O)); a = ap.parse_args(); F = Path(a.folder); assert d.locked(), '没有锁定文件'
    if a.what == 'choose':
        r = choose(load(F, 'one')); f = F/'form.json'
        if f.exists(): assert json.loads(f.read_text(encoding='utf-8'))['form'] == r['form']
        else: f.write_text(json.dumps(dict(form=r['form']), indent=1), encoding='utf-8')
        print('FORM %s' % r['form'])
    else:
        r = final(F); (d.D/'results.json').write_text(json.dumps(r, ensure_ascii=False, indent=1), encoding='utf-8'); (d.D/'results.md').write_text(report(r), encoding='utf-8'); print(report(r))

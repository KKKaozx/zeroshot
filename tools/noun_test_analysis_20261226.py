"""Frozen analysis of the noun test (docs/NOUN_TEST_PROTOCOL_20261226_zh.md). Usage: noun_test_analysis_20261226.py run | selftest. Refuses incomplete data."""
import json, sys, itertools
from collections import Counter, defaultdict
from pathlib import Path
import numpy as np
R = Path(__file__).resolve().parents[1]; O = R/'reports/noun_test_20261226'; F = R/'reports/formal_vla_noun_20261226/episodes.jsonl'
S = json.loads((O/'sentences.json').read_text(encoding='utf-8')); Q = {q['id']: q for q in S}
D = 5; IN, OUTN = ['bowl', 'cabinet'], ['plate', 'stove', 'wine bottle', 'cream cheese', 'rack', 'drawer']; RIVAL = {'plate': (3, 2), 'stove': (4, 9), 'wine bottle': (8, 7)}      # (rule R, rival)
def did(first):      # the goal completed first; goals already true at the start do not count
    o = sorted((t, int(g)) for g, t in first.items() if t and t > 0); return o[0][1] if o else -1
def flip(d):         # exact two-sided sign-flip test
    d = np.asarray(d, float); s = np.array(list(itertools.product((1, -1), repeat=len(d)))); return float((np.abs(s@d) >= abs(d.sum())-1e-9).mean())
def analyse(E):      # E: list of (sentence id, scene, task done)
    X = defaultdict(list); [X[i].append(t) for i, _, t in E]; assert set(X) == set(Q) and all(len(v) == 10 for v in X.values()) and len({(i, s) for i, s, _ in E}) == 1650
    rate = lambda i, ts: np.mean([t in ts for t in X[i]]); ID = {(q['carrier'], q['noun']): q['id'] for q in S if q['part'] in ('neutral', 'control')}; r = {}
    per = {n: np.array([rate(ID[c, n], [D]) for c in range(12)]) for n in IN+OUTN+['object', 'blicket']}; other = np.mean([per[n] for n in OUTN], 0)
    d1 = np.mean([per[n] for n in IN], 0)-other; each1 = {n: float((per[n]-other).mean()) for n in IN}
    dn = {n: np.array([rate(ID[c, n], [a])-rate(ID[c, n], [b]) for c in range(12)]) for n, (a, b) in RIVAL.items()}; d2 = np.mean(list(dn.values()), 0); each2 = {n: float(v.mean()) for n, v in dn.items()}
    count = sum(t in Q[ID[c, n]]['tasks_with_noun'] for n in RIVAL for c in range(12) for t in X[ID[c, n]]); p = [flip(d1), flip(d2)]; o = np.argsort(p); h = [0, 0]; h[o[0]] = min(1, 2*p[o[0]]); h[o[1]] = max(h[o[0]], p[o[1]])
    def verdict(d, ph, extra): return '成立' if ph < .05 and d.mean() >= .10-1e-9 and extra else '相反' if ph < .05 and d.mean() < 0 else '不成立'
    r['test1'] = dict(diff=float(d1.mean()), p=p[0], holm=h[0], each=each1, verdict=verdict(d1, h[0], min(each1.values()) > 0))
    r['test2'] = dict(diff=float(d2.mean()), p=p[1], holm=h[1], each=each2, completions=int(count), verdict='判断不了' if count < 30 else verdict(d2, h[1], sum(v > 0 for v in each2.values()) >= 2))
    r['default_rate'] = {n: float(v.mean()) for n, v in per.items()}; r['table'] = {}; r['rules'] = {}
    for part in ('neutral', 'control', 'object role', 'place role'):
        for n in dict.fromkeys(q['noun'] for q in S if q['part'] == part):
            ids = [q['id'] for q in S if q['part'] == part and q['noun'] == n]; c = Counter(t for i in ids for t in X[i]); r['table'][part+'|'+n] = {str(k): v for k, v in c.most_common()}
            if part != 'control': r['rules'][part+'|'+n] = {k: [int(sum(t in Q[i]['rule_'+k] for i in ids for t in X[i])), 10*len(ids), int(sum(t >= 0 for i in ids for t in X[i]))] for k in 'ROS'}
    r['bowl_default_most_frequent_carriers'] = int(sum(all(X[ID[c, 'bowl']].count(D) > X[ID[c, 'bowl']].count(t) for t in (1, 3, 4, 6)) for c in range(12)))
    neu = [t for q in S if q['part'] == 'neutral' for t in X[q['id']]]; r['nothing_done_neutral'] = float(np.mean([t < 0 for t in neu]))
    ts = r['table']; P = r['predictions'] = {}
    P['检验 1 成立（预测：是，80%）'] = r['test1']['verdict'] == '成立'; P['检验 2 成立（预测：否，70%）'] = r['test2']['verdict'] == '成立'
    P['炉子：开炉子多于碗放炉子（预测：是，60%）'] = ts['neutral|stove'].get('9', 0) > ts['neutral|stove'].get('4', 0)
    P['bowl：默认任务是五个含碗任务里最多的（预测：是，85%）'] = all(ts['neutral|bowl'].get('5', 0) > ts['neutral|bowl'].get(k, 0) for k in '1346')
    P['奶酪、架子、抽屉：默认任务都低于 10%（预测：是，65%）'] = all(r['default_rate'][n] < .10 for n in ('cream cheese', 'rack', 'drawer')); P['中性句一半以上什么都没完成（预测：是，60%）'] = r['nothing_done_neutral'] > .5
    return r
def show(r):
    L = []
    for k, t in (('test1', '检验 1（默认任务：默认名词 − 其他名词）'), ('test2', '检验 2（R 的预测 − 对手）')): x = r[k]; L.append('%s：差 %+.1f 个百分点，p %.4f，Holm %.4f，各名词 %s%s → %s' % (t, 100*x['diff'], x['p'], x['holm'], {n: round(100*v, 1) for n, v in x['each'].items()}, '，完成 %d' % x['completions'] if k == 'test2' else '', x['verdict']))
    L += ['默认任务比例 '+str({n: round(100*v, 1) for n, v in r['default_rate'].items()}), 'bowl 的 12 种说法里，默认任务最多的有 %d 种' % r['bowl_default_most_frequent_carriers'], '中性句什么都没完成 %.1f%%' % (100*r['nothing_done_neutral']), '', '去向（-1 = 没有完成）']+['  %-26s %s' % x for x in r['table'].items()]+['', '说中的回合 / 全部回合 / 有完成的回合']+['  %-26s %s' % x for x in r['rules'].items()]+['', '预测']+['  %s：实际 %s' % (k, '是' if v else '否') for k, v in r['predictions'].items()]
    return '\n'.join(L)
def fake(rng, base, noun_p, dflt, split):      # split: share of rule R's task among plate/stove/wine completions
    E = []
    for q in S:
        e = rng.normal(0, .08)
        for s in range(10):
            u = rng.random(); t = -1; n = q['noun']
            if n in IN: t = D if u < dflt+e else -1
            elif n in RIVAL and q['part'] == 'neutral': t = (RIVAL[n][0] if rng.random() < split else RIVAL[n][1]) if u < noun_p+e else D if rng.random() < base else -1
            else: t = D if u < base+e else -1
            E.append((q['id'], s, t))
    return E
if __name__ == '__main__':
    if sys.argv[1] == 'selftest':
        rng = np.random.default_rng(0)
        for name, a in (('no effect', (.2, .2, .2, .5)), ('default rule only', (.03, .3, .45, .5)), ('both', (.03, .4, .45, .8)), ('rival wins', (.03, .4, .45, .2)), ('small default effect', (.10, .3, .22, .5)), ('nothing completed', (.0, .02, .0, .5))):
            c = Counter(); d = Counter()
            for _ in range(100): r = analyse(fake(rng, *a)); c[r['test1']['verdict']] += 1; d[r['test2']['verdict']] += 1
            print('%-22s test 1 %s | test 2 %s' % (name, dict(c), dict(d)))
        print(show(r)[:600])
    else:
        E = [json.loads(l) for l in F.open(encoding='utf-8')]; assert len(E) == 1650 and all(Q[e['id']]['text'] == e['text'] and e['state'] == 10 for e in E), '还没有跑完：%d/1650' % len(E)
        r = analyse([(e['id'], e['scene'], did(e['goal_first_tick'])) for e in E]); (O/'results.json').write_text(json.dumps(r, indent=1, ensure_ascii=False), encoding='utf-8'); (O/'results.txt').write_text(show(r), encoding='utf-8'); print(show(r))

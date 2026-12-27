"""Third labelling of ambiguous paraphrases by a larger web model, on a blinded stratified sample.
Added AFTER the poor agreement (kappa 0.077) of the first two lists was seen, but before any margin was computed.
Fixed before any answer was seen:
  - 50 sentences at random from each of the four groups (both lists / rules only / Qwen only / neither), shuffled, four messages of 50;
  - one prompt, one attempt, no change after the answers; definition as before: ambiguous = the number of fitting tasks is not exactly one;
  - each sentence is weighted by (group size / 50); weighted Cohen's kappa of each old list with the new labels, 95% bootstrap interval
    (resampling within groups);
  - the list with the higher weighted kappa is used for the main exclusion analysis; the other exclusions are still reported;
    if both kappas are below 0.40, the whole ambiguity analysis is called indicative only.
make : write prompts part1..4.txt and key.json        score [folder] : read answer1..4.txt"""
import collections, hashlib, json, random, re, sys
from pathlib import Path
P = Path(__file__).resolve().parents[1] / 'deployment/vla_adapter_para_v1'; S = P / 'ambiguity_sample'
D = json.load(open(P/'para_texts.json', encoding='utf-8')); TASKS = [o['text'] for o in D['originals']]
HEAD = ("A robot arm works at one kitchen table. On the table are: one bowl, one plate, one block of cream cheese, one wine bottle, a stove, "
 "a wine rack and a cabinet with a top, a middle and a bottom drawer. The robot can do exactly these ten tasks:\n"
 + '\n'.join('T%d. %s' % (i, t) for i, t in enumerate(TASKS)) +
 "\n\nBelow are 50 numbered sentences said by a person to the robot. Each sentence may use other words for the objects and places, and it may be a "
 "question or a hint instead of a command. For each sentence, first identify the object on the table that it is about, and the place or final state "
 "it asks for. A word such as container, vessel or receptacle can mean the bowl or the wine bottle. Then list every task whose object AND place both "
 "fit the sentence. Do not list a task if its object or its place is different. If two or more tasks fit equally well, list all of them. If the "
 "sentence does not tell which task is meant, write NONE.\n\nJudge every sentence on its own by reading it. Do not write or run code, and do not "
 "search the web. Answer with exactly 50 lines and nothing else, in this format:\nnumber: tasks\nFor example:\n901: T0\n902: T3, T4\n903: NONE\n\nSentences:\n")
def groups():
    F = json.load(open(P/'ambiguous_list.json', encoding='utf-8'))['flags']
    L = {(r['task_id'], r['text']): len(r['tasks']) != 1 for r in json.load(open(P/'ambiguous_llm.json', encoding='utf-8'))['labels']}
    R = {(p['task_id'], ' '.join(p['text'].lower().split())): p['id'] in F for p in D['paraphrases']}
    g = collections.defaultdict(list)
    for k in sorted(R): g[R[k], L[k]].append(k)
    return g
def make():
    assert not (S/'key.json').exists(), 'the sample is already fixed'
    g = groups(); rng = random.Random(20261220); rows = [(k, a) for a in sorted(g) for k in rng.sample(g[a], 50)]; rng.shuffle(rows)
    key = [{'n': i+1, 'task_id': k[0], 'text': k[1], 'rules': a[0], 'qwen': a[1]} for i, (k, a) in enumerate(rows)]
    for j in range(4): (S/('part%d.txt' % (j+1))).write_text(HEAD + '\n'.join('%d: %s' % (r['n'], r['text']) for r in key[50*j:50*j+50]) + '\n', encoding='utf-8')
    (S/'key.json').write_text(json.dumps({'seed': 20261220, 'prompt_sha256': hashlib.sha256(HEAD.encode()).hexdigest(), 'group_sizes': {'%s,%s' % a: len(v) for a, v in g.items()}, 'rows': key}, indent=0), encoding='utf-8')
    print({a: len(v) for a, v in g.items()}, [hashlib.sha256((S/('part%d.txt' % j)).read_bytes()).hexdigest()[:12] for j in (1, 2, 3, 4)])
def kappa(rows, f):
    W = sum(r['w'] for r in rows); a = sum(r['w'] for r in rows if r[f] == r['new'])/W
    p = sum(r['w'] for r in rows if r[f])/W; q = sum(r['w'] for r in rows if r['new'])/W; e = p*q+(1-p)*(1-q); return (a-e)/(1-e) if e < 1 else float('nan')
def score(folder):
    K = json.load(open(S/'key.json', encoding='utf-8')); ans = {}
    for j in range(4):
        t = (folder/('answer%d.txt' % (j+1))).read_text(encoding='utf-8-sig'); got = {}
        for n, x in re.findall(r'^\W*(\d+)\W*[:：]\s*(.*)$', t, re.M):
            ts = sorted({int(y) for y in re.findall(r'T(\d)\b', x)}); n = int(n)
            assert ts or 'NONE' in x.upper(), (n, x); assert n not in got, ('twice', n); got[n] = ts
        assert set(got) == set(range(50*j+1, 50*j+51)), ('part', j+1, 'missing', sorted(set(range(50*j+1, 50*j+51))-set(got)), 'extra', sorted(set(got)-set(range(50*j+1, 50*j+51))))
        ans.update(got)
    rows = [dict(r, tasks=ans[r['n']], new=len(ans[r['n']]) != 1, w=K['group_sizes']['%s,%s' % (r['rules'], r['qwen'])]/50) for r in K['rows']]
    by = collections.defaultdict(list); [by[r['rules'], r['qwen']].append(r) for r in rows]
    for a in sorted(by): print('rules %s, qwen %s: new model calls %d of 50 ambiguous' % (*a, sum(r['new'] for r in by[a])))
    W = sum(r['w'] for r in rows); print('estimated ambiguous share of all sentences %.3f; one task but not the right one: %d' % (sum(r['w'] for r in rows if r['new'])/W, sum(len(r['tasks']) == 1 and r['tasks'] != [r['task_id']] for r in rows)))
    rng = random.Random(1); B = [[x for v in by.values() for x in rng.choices(v, k=50)] for _ in range(5000)]; out = {}
    for f in ('rules', 'qwen'):
        b = sorted(v for v in (kappa(s, f) for s in B) if v == v); out[f] = [kappa(rows, f), b[int(.025*len(b))], b[int(.975*len(b))-1]]; print(f, 'weighted kappa %.3f [%.3f, %.3f]' % tuple(out[f]))
    (folder/'result.json').write_text(json.dumps({'kappa': out, 'rows': rows}, indent=0), encoding='utf-8')
make() if sys.argv[1] == 'make' else score(Path(sys.argv[2]) if len(sys.argv) > 2 else S)

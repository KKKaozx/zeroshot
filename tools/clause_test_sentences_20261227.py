"""Sentences of the clause test (teacher email 21): "on top of" inside an added clause about somebody else. Text only: no policy is run. -> reports/clause_test_20261227/sentences.json"""
import json, collections, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent)); import phrase_test_sentences_20261225 as v1
R = v1.R; O = R/'reports/clause_test_20261227'
CL = [('cup', 'shelf'), ('lamp', 'desk'), ('book', 'chair'), ('hat', 'bench'), ('vase', 'piano')]      # one clause per opening
VERSION = {'control': ('onto', 'onto'), 'clause': ('on top of', 'onto'), 'command': ('onto', 'on top of')}      # (preposition in the clause, preposition in the command)
S = []
for t, d in ((3, 5), (4, 5), (7, 8)):
    for c, (x, y) in enumerate(CL):
        for order in ('clause first', 'clause after'):
            for v, (a, b) in VERSION.items():
                cmd = v1.core(t, c, on=b); cl = 'while I %s the %s %s the %s' % (v1.VERB[c], x, a, y)
                S.append(dict(id=len(S), version=v, order=order, task=t, carrier=c, text=cl[0].upper()+cl[1:]+', '+cmd if order == 'clause first' else cmd+' '+cl, predicted=[d]))
if __name__ == '__main__':
    T = [v1.n(q['text']) for q in S]; assert len(S) == 90 and len(set(T)) == 90
    old = {v1.n(q['text']) for q in json.loads((R/'reports/phrase_test_20261225/sentences_v2.json').read_text(encoding='utf-8'))}; known = set(v1.ORIG) | {q for a in v1.TRAIN+v1.TEST for q in a}; assert not set(T) & (old | known)
    allt = [' '+q+' ' for q in v1.ORIG+sum(v1.TRAIN, [])]
    for w in ('onto', 'while', *sum(map(list, CL), [])): assert not any(' '+w+' ' in q for q in allt), w      # control word and clause nouns are not in any training sentence
    print('"on top of" in the originals of tasks', [i for i in range(10) if ' on top of ' in ' '+v1.ORIG[i]+' '], '; in training paraphrases of tasks', sorted({i for i in range(10) for q in v1.TRAIN[i] if ' on top of ' in ' '+q+' '}))
    g = collections.defaultdict(dict)
    for q, x in zip(S, T): g[q['task'], q['carrier'], q['order']][q['version']] = x
    for k, v in g.items(): assert sorted(v['clause'].split()) == sorted(v['command'].split()) and v['clause'] != v['command'] and v['control'].count('onto') == 2 and 'on top of' not in v['control']      # the same words, only the place of the phrase differs
    O.joinpath('sentences.json').write_text(json.dumps(S, indent=1, ensure_ascii=False), encoding='utf-8'); print(len(S), collections.Counter((q['version'], q['order']) for q in S)); [print(q['version'], '|', q['text']) for q in S if q['task'] == 3 or q['carrier'] == 1]

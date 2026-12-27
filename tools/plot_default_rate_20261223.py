"""Figure: outcome of 17,540 paraphrase episodes against distance from the own training instruction (bins from results.json, test 4). Chinese and English versions."""
import json
from pathlib import Path
import numpy as np, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
O = Path('reports/default_explanation_20261223'); B = json.loads((O/'results.json').read_text(encoding='utf-8'))['4']['bins']; KEY = ['default', 'other', 'nothing', 'success']; COL = {'default': '#c8451b', 'other': '#f2b84b', 'nothing': '#c9ccd1', 'success': '#2f6db5'}
# colour check: OKLab distance x100 of neighbouring fills, normal vision and simulated colour blindness (Machado 2009, severity 1)
lin = lambda h: np.array([(c/12.92 if c <= .04045 else ((c+.055)/1.055)**2.4) for c in (int(h[i:i+2], 16)/255 for i in (1, 3, 5))]); SIM = {'normal': np.eye(3), 'protan': np.array([[.152286, 1.052583, -.204868], [.114503, .786281, .099216], [-.003882, -.048116, 1.051998]]), 'deutan': np.array([[.367322, .860646, -.227968], [.280085, .672501, .047413], [-.011820, .042940, .968881]]), 'tritan': np.array([[1.255528, -.076749, -.178779], [-.078411, .930809, .147602], [.004733, .691367, .303900]])}
def lab(rgb): return np.array([[.2104542553, .7936177850, -.0040720468], [1.9779984951, -2.4285922050, .4505937099], [.0259040371, .7827717662, -.8086757660]])@np.cbrt(np.clip(np.array([[.4122214708, .5363325363, .0514459929], [.2119034982, .6806995451, .1073969566], [.0883024619, .2817188376, .6299787005]])@rgb, 0, None))
for k, M in SIM.items(): print(k, {a+'/'+b: round(100*float(np.linalg.norm(lab(np.clip(M@lin(COL[a]), 0, 1))-lab(np.clip(M@lin(COL[b]), 0, 1)))), 1) for a, b in zip(KEY, KEY[1:])})
TXT = {'zh': dict(font='Microsoft YaHei', names=['默认任务：碗放到柜子上', '做成了别的任务', '什么任务都没做成', '做成了自己的任务'], x='换说法按与原指令的相似度分成十组（数字为组内平均相似度）', y='占回合的比例（%）', near='最接近原指令', far='离原指令最远', title='指令离训练句子越远，做默认任务的回合越多'),
       'en': dict(font='Arial', names=['Default task (bowl on top of the cabinet)', 'Another task', 'No task completed', 'Own task completed'], x='Paraphrases in ten groups by similarity to the training instruction (numbers: group mean)', y='Share of episodes (%)', near='closest', far='farthest', title=None)}
for lang, t in TXT.items():
    plt.rcParams.update({'font.family': t['font'], 'axes.unicode_minus': False, 'font.size': 10}); fig, ax = plt.subplots(figsize=(7.6, 4.5), dpi=200); x = np.arange(10); low = np.zeros(10)
    for k, name in zip(KEY, t['names']):
        v = np.array([100*b[k] for b in B]); ax.bar(x, v, .74, bottom=low, color=COL[k], edgecolor='white', linewidth=1.2, label=name)
        if k in ('default', 'success'):
            for i in range(10):
                if v[i] >= 4: ax.text(x[i], low[i]+v[i]/2, '%.0f' % v[i], ha='center', va='center', color='white', fontsize=9)
        low += v
    assert np.allclose(low, 100); ax.set(ylim=(0, 100), xlim=(-.55, 9.55), ylabel=t['y'], xticks=x); ax.set_xticklabels(['%.2f' % b['similarity'] for b in B]); ax.set_xlabel(t['x'], labelpad=24)
    for i, s in ((0, t['near']), (9, t['far'])): ax.annotate(s, (i, 0), (0, -21), textcoords='offset points', ha='center', va='top', fontsize=8.5, color='#555')
    ax.spines[['top', 'right', 'left']].set_visible(False); ax.tick_params(length=0); ax.set_yticks(range(0, 101, 25)); h, l = ax.get_legend_handles_labels()
    ax.legend(h, l, ncol=2, frameon=False, loc='lower left', bbox_to_anchor=(-.01, 1.0), fontsize=9)
    if t['title']: ax.set_title(t['title'], loc='left', pad=48, fontsize=12)
    fig.savefig(O/('default_rate_by_distance_%s.png' % lang), bbox_inches='tight'); plt.close(fig)
print('episodes', 5*sum(b['n'] for b in B))

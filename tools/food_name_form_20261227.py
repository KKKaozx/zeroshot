"""Short form for one person with good English (not the author): what does each food name mean in living room 3? 5 original names + 25 replacements. make | score <answers.txt>
Rule fixed before any answer: a replacement is kept only if exactly the intended food is marked; otherwise it is replaced in all sentences. The marks for the five original names are reported; those names are not changed."""
import base64,json,random,re,sys
from pathlib import Path
R=Path(__file__).resolve().parents[1]; O=R/'reports/minivla_sentences_20261226'; F=['alphabet soup','butter','cream cheese','ketchup','tomato sauce']; ZH=['字母汤（罐装）','黄油','奶油奶酪','番茄酱（瓶装）','番茄酱汁（罐装）']
def make():
    assert not (O/'food_key.json').exists(); W=json.loads((O/'words_v2.json').read_text(encoding='utf-8'))['LIVING_ROOM_SCENE3']; X=[(f,w) for f in F for w in [f]+W[f]]; assert len(X)==30; random.Random(20261227).shuffle(X)
    (O/'food_key.json').write_text(json.dumps([dict(n=i+1,food=f,name=w) for i,(f,w) in enumerate(X)],indent=0),encoding='utf-8'); t=(R/'deployment/vla_adapter_para_v1/ambiguity_sample/human/template.html').read_text(encoding='utf-8')
    def r(a,b):
        nonlocal t; assert t.count(a)==1,(t.count(a),a); t=t.replace(a,b)
    i=t.index('<h1>请判断'); j=t.index('<img alt'); t=t[:i]+'<h1>这个名称指的是哪样食品？（共 30 个，约 5 分钟）</h1><p>桌上有下面照片里的五样食品和一个木托盘。每个英文名称都是有人用来称呼其中一样食品的。</p>'+t[j:]
    i=t.index('<p><b>怎么做'); j=t.index('<p>答案会自动保存'); t=t[:i]+'<ul><li>点上这个名称可以指的食品。它可能是换了叫法，意思不必完全一样。</li><li>有两样或更多<b>同样说得通</b>，就全部点上。</li><li>都说不通，或者不认识这个名称，点"看不出来"。</li><li>请自己做，凭自己的理解，不要查词典、问别人或用 AI。</li></ul>'+t[j:]
    r('看不出来是哪个任务','看不出来'); r("'label200v1'","'foodnames30'"); r("alert('200 句都做完了')","alert('30 个都做完了')"); r("answers_human.txt","answers_food.txt"); t=t.replace(' 句没做',' 个没做').replace('下一句没做的','下一个没做的'); r("document.getElementById('txt').value=R.map","document.getElementById('txt').value='FOOD\\n'+R.map")
    r('__IMG__',base64.b64encode((O/'label_5.jpg').read_bytes()).decode()); r('__TASKS__',json.dumps([[a,b] for a,b in zip(F,ZH)],ensure_ascii=False)); r('__ROWS__',json.dumps([[i+1,w] for i,(f,w) in enumerate(X)],ensure_ascii=False)); (O/'食品名称小表.html').write_text(t,encoding='utf-8')
def score(p):
    s=Path(p).read_text(encoding='utf-8-sig'); assert s.lstrip().startswith('FOOD'); got={int(n):sorted({int(y) for y in re.findall(r'T(\d)\b',x)}) for n,x in re.findall(r'^\s*(\d+)\s*:\s*(.*)$',s,re.M)}; K=json.loads((O/'food_key.json').read_text(encoding='utf-8')); assert set(got)=={k['n'] for k in K}
    ok=0
    for k in sorted(K,key=lambda k:F.index(k['food'])):
        a=[F[i] for i in got[k['n']]]; g=a==[k['food']]; ok+=g; print('%-14s %-24s %s'%(k['food'],k['name'],'ok' if g else 'marked %s%s'%(a or 'cannot tell',' (original name)' if k['name']==k['food'] else ' -> replace')))
    print(ok,'of 30')
if __name__=='__main__': make() if sys.argv[1]=='make' else score(sys.argv[2])

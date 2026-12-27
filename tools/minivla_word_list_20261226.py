"""Word lists for the MiniVLA sentences (protocol v2, section 4): five new nouns per object/place. Checks: no word of the 90 LIBERO-90 instructions (position and function words excepted), five different nouns, no noun for two things in one scene.
Writes reports/minivla_sentences_20261226/words.json and the Chinese review copy docs/MINIVLA_WORD_LIST_20261226_zh.md"""
import json,re
from pathlib import Path
R=Path(__file__).resolve().parents[1]; O=R/'reports/minivla_sentences_20261226'
BOWL=[('basin','盆'),('deep dish','深盘'),('cereal dish','装麦片的碗'),('hollow dish','中间凹的盘子'),('tureen','带深度的汤盆')]
WBOWL=[('small basin','小盆'),('cereal dish','装麦片的碗'),('dessert dish','甜品碗'),('rice dish','饭碗'),('tureen','汤盆')]
PLATE=[('platter','大浅盘'),('saucer','茶碟'),('flat dish','平盘'),('shallow dish','浅盘'),('dinner dish','餐盘')]
CAB=[('cupboard','橱柜'),('sideboard','餐边柜'),('dresser','斗柜'),('credenza','矮柜'),('hutch','碗柜')]
pull=lambda p,z:[('%s pull-out of the cupboard'%p,'橱柜%s的抽拉格'%z),('%s slide-out bin of the sideboard'%p,'餐边柜%s的滑出式储物格'%z),('%s sliding section of the dresser'%p,'斗柜%s的滑动格'%z),('%s storage slot of the credenza'%p,'矮柜%s的储物格'%z),('%s pull-out section of the hutch'%p,'碗柜%s的抽拉部分'%z)]
WINE=[('carafe','玻璃酒瓶'),('decanter','醒酒瓶'),('flask','长颈瓶'),('jug','壶'),('beverage container','饮料容器')]
RACK=[('holder','支架'),('stand','立架'),('cradle','托架'),('wooden frame','木架'),('slanted display','斜的展示架')]
KET=[('catsup','番茄酱的另一种拼法'),('squeezable condiment','挤压式调味酱'),('burger topping','汉堡酱'),('dip for fries','薯条蘸酱'),('hot dog topping','热狗酱')]
PAN=[('skillet','平底煎锅'),('wok','炒锅'),('piece of cookware','一件炊具'),('cooking vessel','烹饪容器'),('fryer','煎炸锅')]
LEDGE=[('inner ledge of the cupboard','橱柜内部的隔层'),('inner board of the sideboard','餐边柜内部的隔板'),('inside layer of the dresser','斗柜里面的一层'),('interior level of the credenza','矮柜内部的一层'),('interior ledge of the hutch','碗柜内部的隔层')]
STOVE=[('cooktop','灶台'),('burner','炉头'),('hob','灶具'),('cooker','炉具'),('kitchen range','厨灶')]
SOUP=[('canned broth','罐装汤'),('letter noodles','字母面'),('noodle stew','面条炖汤'),('pasta broth','意面汤'),('ABC noodles','ABC 面')]
BUT=[('margarine','人造黄油'),('shortening','起酥油'),('cooking fat','烹饪用油脂'),('baking fat','烘焙用油脂'),('churned fat','搅拌做成的油脂')]
MILK=[('dairy drink','乳制饮料'),('dairy beverage','乳制饮品'),('calcium-rich drink','高钙饮料'),('lactose drink','含乳糖的饮料'),('dairy carton','盒装奶')]
OJ=[('citrus drink','柑橘饮料'),('citrus beverage','柑橘饮品'),('fruit drink','水果饮料'),('fruit beverage','水果饮品'),('vitamin C drink','维生素 C 饮料')]
TOM=[('marinara','意式番茄酱'),('passata','番茄泥'),('pomodoro','意式番茄汁酱'),('spaghetti topping','意面浇头'),('pizza base','披萨底酱')]
CC=[('bagel spread','贝果抹酱'),('bagel topping','贝果配料'),('mascarpone','马斯卡彭（软奶酪）'),('soft curd','软凝乳'),('Philadelphia spread','费城牌抹酱')]
BASK=[('hamper','大篮筐'),('bin','箱子'),('wicker container','藤编容器'),('woven holder','编织的收纳筐'),('carrier','提篮')]
TRAY=[('crate','板条箱'),('wooden holder','木质收纳架'),('slatted container','有木条的容器'),('bin','箱子'),('carrier','托架')]
W={'KITCHEN_SCENE2':{'black bowl':BOWL,'plate':PLATE,'cabinet':CAB,'top drawer of the cabinet':pull('top','最上层')},
'KITCHEN_SCENE4':{'black bowl':BOWL,'wine bottle':WINE,'wine rack':RACK,'cabinet':CAB,'bottom drawer of the cabinet':pull('bottom','最下层')},
'KITCHEN_SCENE5':{'black bowl':BOWL,'plate':PLATE,'ketchup':KET,'cabinet':CAB,'top drawer of the cabinet':pull('top','最上层')},
'KITCHEN_SCENE9':{'frying pan':PAN,'white bowl':WBOWL,'cabinet':CAB,'cabinet shelf':LEDGE,'stove':STOVE},
'LIVING_ROOM_SCENE2':{'alphabet soup':SOUP,'butter':BUT,'milk':MILK,'orange juice':OJ,'tomato sauce':TOM,'basket':BASK},
'LIVING_ROOM_SCENE3':{'alphabet soup':SOUP,'butter':BUT,'cream cheese':CC,'ketchup':KET,'tomato sauce':TOM,'tray':TRAY}}
ZH={'black bowl':'黑碗','plate':'盘子','cabinet':'柜子','top drawer of the cabinet':'柜子的上层抽屉','bottom drawer of the cabinet':'柜子的下层抽屉','wine bottle':'酒瓶','wine rack':'酒架','ketchup':'番茄酱（瓶装）','frying pan':'平底锅','white bowl':'白碗','cabinet shelf':'柜子里的隔层','stove':'炉子','alphabet soup':'字母汤','butter':'黄油','milk':'牛奶','orange juice':'橙汁','tomato sauce':'番茄酱汁（罐装）','cream cheese':'奶油奶酪','basket':'篮子','tray':'托盘'}
SC={'KITCHEN_SCENE2':('厨房 2','三个一样的碗、一个盘子、柜子。碗靠"前、中、后"区分，这些位置词会保留。'),'KITCHEN_SCENE4':('厨房 4','碗、酒瓶、酒架、柜子。'),'KITCHEN_SCENE5':('厨房 5','碗、盘子、番茄酱、柜子。碗和盘子都是餐具，所以不能只说 "dish"。'),'KITCHEN_SCENE9':('厨房 9','平底锅、白碗、炉子、柜子。'),'LIVING_ROOM_SCENE2':('客厅 2','五种有任务的食品、篮子，**另外还放着奶油奶酪和瓶装番茄酱**。'),'LIVING_ROOM_SCENE3':('客厅 3','五种食品、托盘。')}
OK={'of','the','top','bottom','and','in','on','for'}
if __name__=='__main__':
    b=R/'training_cache/libero_author_8f1084e/libero/libero/bddl_files/libero_90'; L=[re.search(r'\(:language ([^)]*)\)',f.read_text(encoding='utf-8')).group(1).lower() for f in b.glob('*.bddl')]; assert len(L)==90
    sel=json.loads((R/'reports/competing_task_design_20261220/libero90_selected.json').read_text(encoding='utf-8')); L+=[t['training_instruction'].lower() for v in sel.values() for t in v]; T={w for l in L for w in l.split()}; bad=[]
    for s,d in W.items():
        seen={}
        for item,ws in d.items():
            assert len({w for w,_ in ws})==5,(s,item)
            for w,_ in ws:
                h=[x for x in re.findall(r'[a-z]+',w.lower()) if x not in OK and (x in T or (x.endswith('s') and x[:-1] in T))]
                if h: bad.append((s,item,w,h))
                if w in seen: bad.append((s,w,seen[w],item))
                seen[w]=item
        for t in sel[s]: assert any(i in t['training_instruction'].replace('middle black','black') for i in d),t
    print('problems:',bad); assert not bad
    (O/'words.json').write_text(json.dumps({s:{i:[w for w,_ in ws] for i,ws in d.items()} for s,d in W.items()},indent=1),encoding='utf-8')
    m=['# MiniVLA 实验的词表（请你看一遍）','','2026-12-26。每个物体或地点有五个新叫法，用来代替训练指令里的词。','','**怎么看：** 对照下面的图，每个词问自己一个问题："在这个场景里，这个词会不会让人以为是别的东西？" 会的话，把那个词告诉我。意思不完全一样没关系，例如 "jug" 不完全等于酒瓶，只要场景里没有别的东西像它就行。','','**程序已经检查过：** 新词没有在 90 条训练指令里出现；同一场景里，没有一个词指两样东西。"top" 和 "bottom" 是位置词，按方案保留。','','![六个场景](../reports/minivla_sentences_20261226/scenes.png)','']
    for s,d in W.items():
        m+=['## '+SC[s][0],'',SC[s][1],'','| 原来的词 | 新叫法 |','|---|---|']+['| **%s** %s | %s |'%(i,ZH[i],'；'.join('%s（%s）'%x for x in ws)) for i,ws in d.items()]+['']
    m+=['## 我自己拿不准的几个词','','| 词 | 场景 | 为什么拿不准 | 我的想法 |','|---|---|---|---|',
    '| deep dish / hollow dish | 厨房 5 | 盘子也是 dish | 保留："深"和"凹"只能是碗 |','| dinner dish | 厨房 2、5 | 碗也可以装晚饭 | 保留，但它是最弱的一个 |','| cooking vessel | 厨房 9 | 可能让人想到炉子 | 保留：vessel 是容器，炉子不是 |','| mascarpone、soft curd | 客厅 3 | 黄油也是乳制品 | 保留：都是软奶酪，不会指黄油 |','| pizza base | 客厅 2、3 | 也可以理解成饼皮 | 保留：场景里没有饼皮 |','']
    (R/'docs/MINIVLA_WORD_LIST_20261226_zh.md').write_text('\n'.join(m),encoding='utf-8'); print('items',sum(map(len,W.values())),'words',sum(5*len(d) for d in W.values()))

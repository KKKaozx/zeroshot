# MiniVLA 实验的词表，第二版（请你看一遍）

2026-12-26 晚。你标完 200 句以后改的；12 月 27 日按你的意见又换了 dinner dish 和 wooden support。**粗体带"新"的是换过的词**。每个物体或地点有五个新叫法，用来代替训练指令里的词。

**怎么看：** 对照下面的图，每个词问自己一个问题："在这个场景里，这个词会不会让人以为是别的东西？" 会的话，把那个词告诉我。意思不完全一样没关系，例如 "jug" 不完全等于酒瓶，只要场景里没有别的东西像它就行。

**程序已经检查过：** 新词没有在 90 条训练指令里出现；同一场景里，没有一个词指两样东西。"top" 和 "bottom" 是位置词，按方案保留。

![六个场景](../reports/minivla_sentences_20261226/scenes.png)

## 厨房 2

三个一样的碗、一个盘子、柜子。碗靠"前、中、后"区分，这些位置词会保留。

| 原来的词 | 新叫法 |
|---|---|
| **black bowl** 黑碗 | **新 porridge dish（粥碗）**；deep dish（深盘）；cereal dish（装麦片的碗）；hollow dish（中间凹的盘子）；tureen（带深度的汤盆） |
| **plate** 盘子 | platter（大浅盘）；saucer（茶碟）；flat dish（平盘）；shallow dish（浅盘）；**新 flat piece of tableware（一件平的餐具）** |
| **cabinet** 柜子 | cupboard（橱柜）；sideboard（餐边柜）；dresser（斗柜）；credenza（矮柜）；hutch（碗柜） |
| **top drawer of the cabinet** 柜子的上层抽屉 | top pull-out of the cupboard（橱柜最上层的抽拉格）；top slide-out bin of the sideboard（餐边柜最上层的滑出式储物格）；top sliding section of the dresser（斗柜最上层的滑动格）；top storage slot of the credenza（矮柜最上层的储物格）；top pull-out section of the hutch（碗柜最上层的抽拉部分） |

## 厨房 4

碗、酒瓶、酒架、柜子。

| 原来的词 | 新叫法 |
|---|---|
| **black bowl** 黑碗 | **新 porridge dish（粥碗）**；deep dish（深盘）；cereal dish（装麦片的碗）；hollow dish（中间凹的盘子）；tureen（带深度的汤盆） |
| **wine bottle** 酒瓶 | carafe（玻璃酒瓶）；decanter（醒酒瓶）；flask（长颈瓶）；jug（壶）；beverage container（饮料容器） |
| **wine rack** 酒架 | **新 inclined stand（斜的立架）**；stand（立架）；cradle（托架）；**新 sloping frame（斜的架子）**；slanted display（斜的展示架） |
| **cabinet** 柜子 | cupboard（橱柜）；sideboard（餐边柜）；dresser（斗柜）；credenza（矮柜）；hutch（碗柜） |
| **bottom drawer of the cabinet** 柜子的下层抽屉 | bottom pull-out of the cupboard（橱柜最下层的抽拉格）；bottom slide-out bin of the sideboard（餐边柜最下层的滑出式储物格）；bottom sliding section of the dresser（斗柜最下层的滑动格）；bottom storage slot of the credenza（矮柜最下层的储物格）；bottom pull-out section of the hutch（碗柜最下层的抽拉部分） |

## 厨房 5

碗、盘子、番茄酱、柜子。碗和盘子都是餐具，所以不能只说 "dish"。

| 原来的词 | 新叫法 |
|---|---|
| **black bowl** 黑碗 | **新 porridge dish（粥碗）**；deep dish（深盘）；cereal dish（装麦片的碗）；hollow dish（中间凹的盘子）；tureen（带深度的汤盆） |
| **plate** 盘子 | platter（大浅盘）；saucer（茶碟）；flat dish（平盘）；shallow dish（浅盘）；**新 flat piece of tableware（一件平的餐具）** |
| **ketchup** 番茄酱（瓶装） | catsup（番茄酱的另一种拼法）；squeezable condiment（挤压式调味酱）；burger topping（汉堡酱）；dip for fries（薯条蘸酱）；hot dog topping（热狗酱） |
| **cabinet** 柜子 | cupboard（橱柜）；sideboard（餐边柜）；dresser（斗柜）；credenza（矮柜）；hutch（碗柜） |
| **top drawer of the cabinet** 柜子的上层抽屉 | top pull-out of the cupboard（橱柜最上层的抽拉格）；top slide-out bin of the sideboard（餐边柜最上层的滑出式储物格）；top sliding section of the dresser（斗柜最上层的滑动格）；top storage slot of the credenza（矮柜最上层的储物格）；top pull-out section of the hutch（碗柜最上层的抽拉部分） |

## 厨房 9

平底锅、白碗、炉子、柜子。

| 原来的词 | 新叫法 |
|---|---|
| **frying pan** 平底锅 | skillet（平底煎锅）；wok（炒锅）；piece of cookware（一件炊具）；cooking vessel（烹饪容器）；fryer（煎炸锅） |
| **white bowl** 白碗 | **新 porridge dish（粥碗）**；cereal dish（装麦片的碗）；dessert dish（甜品碗）；rice dish（饭碗）；tureen（汤盆） |
| **cabinet** 柜子 | cupboard（橱柜）；sideboard（餐边柜）；dresser（斗柜）；credenza（矮柜）；hutch（碗柜） |
| **cabinet shelf** 柜子里的隔层 | inner ledge of the cupboard（橱柜内部的隔层）；inner board of the sideboard（餐边柜内部的隔板）；inside layer of the dresser（斗柜里面的一层）；interior level of the credenza（矮柜内部的一层）；interior ledge of the hutch（碗柜内部的隔层） |
| **stove** 炉子 | cooktop（灶台）；burner（炉头）；hob（灶具）；cooker（炉具）；kitchen range（厨灶） |

## 客厅 2

五种有任务的食品、篮子，**另外还放着奶油奶酪和瓶装番茄酱**。

| 原来的词 | 新叫法 |
|---|---|
| **alphabet soup** 字母汤 | **新 letter pasta（字母形状的面）**；letter noodles（字母面）；**新 noodle can（面条罐头）**；**新 ABC pasta（ABC 形状的面）**；ABC noodles（ABC 面） |
| **butter** 黄油 | margarine（人造黄油）；shortening（起酥油）；cooking fat（烹饪用油脂）；baking fat（烘焙用油脂）；churned fat（搅拌做成的油脂） |
| **milk** 牛奶 | dairy drink（乳制饮料）；dairy beverage（乳制饮品）；calcium-rich drink（高钙饮料）；lactose drink（含乳糖的饮料）；dairy carton（盒装奶） |
| **orange juice** 橙汁 | citrus drink（柑橘饮料）；citrus beverage（柑橘饮品）；fruit drink（水果饮料）；fruit beverage（水果饮品）；vitamin C drink（维生素 C 饮料） |
| **tomato sauce** 番茄酱汁（罐装） | marinara（意式番茄酱）；passata（番茄泥）；pomodoro（意式番茄汁酱）；spaghetti topping（意面浇头）；pizza base（披萨底酱） |
| **basket** 篮子 | hamper（大篮筐）；bin（箱子）；wicker container（藤编容器）；woven holder（编织的收纳筐）；carrier（提篮） |

## 客厅 3

五种食品、托盘。

| 原来的词 | 新叫法 |
|---|---|
| **alphabet soup** 字母汤 | **新 letter pasta（字母形状的面）**；letter noodles（字母面）；**新 noodle can（面条罐头）**；**新 ABC pasta（ABC 形状的面）**；ABC noodles（ABC 面） |
| **butter** 黄油 | margarine（人造黄油）；shortening（起酥油）；cooking fat（烹饪用油脂）；baking fat（烘焙用油脂）；churned fat（搅拌做成的油脂） |
| **cream cheese** 奶油奶酪 | bagel spread（贝果抹酱）；bagel topping（贝果配料）；mascarpone（马斯卡彭（软奶酪））；soft curd（软凝乳）；**新 cheesecake filling（芝士蛋糕的馅料）** |
| **ketchup** 番茄酱（瓶装） | catsup（番茄酱的另一种拼法）；squeezable condiment（挤压式调味酱）；burger topping（汉堡酱）；dip for fries（薯条蘸酱）；hot dog topping（热狗酱） |
| **tomato sauce** 番茄酱汁（罐装） | marinara（意式番茄酱）；passata（番茄泥）；pomodoro（意式番茄汁酱）；spaghetti topping（意面浇头）；pizza base（披萨底酱） |
| **tray** 托盘 | crate（板条箱）；wooden holder（木质收纳架）；slatted container（有木条的容器）；bin（箱子）；carrier（托架） |

## 番茄酱和番茄酱汁，先不用你判断

- **ketchup** 是瓶装的，挤在薯条和汉堡上吃，偏甜。
- **tomato sauce** 在这里是罐装的，用来做意面和披萨。

这两个是 LIBERO 作者自己起的名字，不能换。它们的新叫法改由另一个英文好的人来判断，你跳过这两行就行。

## 我自己拿不准的几个词

| 词 | 场景 | 为什么拿不准 | 我的想法 |
|---|---|---|---|
| deep dish / hollow dish | 厨房 5 | 盘子也是 dish | 保留："深"和"凹"只能是碗 |
| cooking vessel | 厨房 9 | 可能让人想到炉子 | 保留：vessel 是容器，炉子不是 |
| mascarpone、soft curd | 客厅 3 | 黄油也是乳制品 | 保留：都是软奶酪，不会指黄油 |
| pizza base | 客厅 2、3 | 也可以理解成饼皮 | 保留：场景里没有饼皮 |

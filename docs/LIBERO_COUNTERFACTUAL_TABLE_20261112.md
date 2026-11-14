# LIBERO 反事实指令表 v1（2026-11-12）

四条件计划（`docs/LIBERO_FOUR_CONDITIONS_PLAN_20261108.md`）决定 1 的落实。**你在 2026-11-12 选了方案 a。** 还没有用于训练。

## 规则

- "做不到"的指令（donor）从全部 40 个任务里选，不限同一套件。
- **判定：donor 任务要动的物体，在当前场景里一个都没有，才算做不到。**
  - "要动的物体"取自官方 BDDL 文件的目标条件。例如 "pick up the milk ..." 要动的是 milk，"turn on the stove" 要动的是 stove。
  - 只要有一个在场景里，就算"可能做到一部分"，不用。例如 "put both the cream cheese box and the butter in the basket"，场景里只要有 cream cheese 就排除。
  - 木柜和白柜都算 "cabinet"，其余按 BDDL 物体类型（white mug 和 yellow and white mug 分开）。
- donor 用原指令文字，不用换说法。
- 程序：`tools/build_libero_counterfactual_table_20261112.py`；结果：`reports/libero_counterfactual_table_20261112/counterfactual_table_v1.json`。

## 结果

每个任务可用的 donor 数（括号里按来源套件分：Spatial / Object / Goal / LIBERO-10）：

| 套件 | 每个任务可用 donor 数 |
|---|---|
| Spatial（10 个任务场景相同） | 20（0 / 10 / 3 / 7） |
| Object | 29–32 |
| Goal（10 个任务场景相同） | 14（0 / 9 / 0 / 5） |
| LIBERO-10 | 22–37 |

**最少 14 条，每个任务都够用。**

例子（Goal "put the bowl on the plate" 的场景里有碗、盘子、柜子、炉子、cream cheese、酒瓶、酒架）：
- 可用：Object 里 9 条（除 cream cheese 外的杂货），LIBERO-10 里的微波炉马克杯、alphabet soup + tomato sauce、两条白马克杯、书。
- 排除：所有 Spatial 指令（要动的是碗，场景里有），Goal 的其他 9 条（同一场景，都做得到），"put both moka pots on the stove"（BDDL 目标里还要求打开炉子，炉子在场景里）。

## 限制

- 只看物体在不在，不看位置关系。例如 Spatial 里 "pick up the black bowl on the ramekin" 放到另一个碗不在 ramekin 上的 Spatial 场景，严格说也做不到，但这里按"碗在场景里"排除，不用。这样只会少用，不会错用。
- 按套件分开训练时，来自别的套件的 donor 指令，模型在训练里从没见过它们配真实动作。所以模型学到的是"指令里的东西不在眼前就不动"。这正是反事实条件想要的，但写论文时要说明。
- Spatial 和 Goal 的 donor 全部来自别的套件。

## 比例 p

- **p = 0.2（你在 2026-11-12 确认）**：训练样本里约 20% 换成 donor 指令，目标动作改为"不动"。

## 每个任务的场景物体和 donor 数

| 任务 | 原指令 | 场景里的物体 | 可用 donor 数（Spatial/Object/Goal/10） |
|---|---|---|---|
| spatial/0 | pick up the black bowl between the plate and the ramekin and place it on the plate | akita_black_bowl, cabinet, cookies, flat_stove, glazed_rim_porcelain_ramekin, plate, table | 20（0/10/3/7） |
| spatial/1 | pick up the black bowl from table center and place it on the plate | akita_black_bowl, cabinet, cookies, flat_stove, glazed_rim_porcelain_ramekin, plate, table | 20（0/10/3/7） |
| spatial/2 | pick up the black bowl in the top drawer of the wooden cabinet and place it on the plate | akita_black_bowl, cabinet, cookies, flat_stove, glazed_rim_porcelain_ramekin, plate, table | 20（0/10/3/7） |
| spatial/3 | pick up the black bowl next to the cookie box and place it on the plate | akita_black_bowl, cabinet, cookies, flat_stove, glazed_rim_porcelain_ramekin, plate, table | 20（0/10/3/7） |
| spatial/4 | pick up the black bowl next to the plate and place it on the plate | akita_black_bowl, cabinet, cookies, flat_stove, glazed_rim_porcelain_ramekin, plate, table | 20（0/10/3/7） |
| spatial/5 | pick up the black bowl next to the ramekin and place it on the plate | akita_black_bowl, cabinet, cookies, flat_stove, glazed_rim_porcelain_ramekin, plate, table | 20（0/10/3/7） |
| spatial/6 | pick up the black bowl on the cookie box and place it on the plate | akita_black_bowl, cabinet, cookies, flat_stove, glazed_rim_porcelain_ramekin, plate, table | 20（0/10/3/7） |
| spatial/7 | pick up the black bowl on the ramekin and place it on the plate | akita_black_bowl, cabinet, cookies, flat_stove, glazed_rim_porcelain_ramekin, plate, table | 20（0/10/3/7） |
| spatial/8 | pick up the black bowl on the stove and place it on the plate | akita_black_bowl, cabinet, cookies, flat_stove, glazed_rim_porcelain_ramekin, plate, table | 20（0/10/3/7） |
| spatial/9 | pick up the black bowl on the wooden cabinet and place it on the plate | akita_black_bowl, cabinet, cookies, flat_stove, glazed_rim_porcelain_ramekin, plate, table | 20（0/10/3/7） |
| object/0 | pick up the alphabet soup and place it in the basket | alphabet_soup, basket, butter, cream_cheese, floor, milk, salad_dressing, tomato_sauce | 30（10/4/9/7） |
| object/1 | pick up the bbq sauce and place it in the basket | alphabet_soup, basket, bbq_sauce, chocolate_pudding, cream_cheese, floor, ketchup, salad_dressing | 29（10/4/9/6） |
| object/2 | pick up the butter and place it in the basket | basket, bbq_sauce, butter, chocolate_pudding, floor, ketchup, orange_juice, tomato_sauce | 31（10/4/10/7） |
| object/3 | pick up the chocolate pudding and place it in the basket | alphabet_soup, basket, bbq_sauce, chocolate_pudding, floor, ketchup, orange_juice, salad_dressing | 31（10/4/10/7） |
| object/4 | pick up the cream cheese and place it in the basket | alphabet_soup, basket, butter, cream_cheese, floor, milk, orange_juice, tomato_sauce | 30（10/4/9/7） |
| object/5 | pick up the ketchup and place it in the basket | alphabet_soup, basket, bbq_sauce, cream_cheese, floor, ketchup, milk, salad_dressing | 30（10/4/9/7） |
| object/6 | pick up the milk and place it in the basket | basket, butter, chocolate_pudding, cream_cheese, floor, milk, orange_juice, tomato_sauce | 29（10/4/9/6） |
| object/7 | pick up the orange juice and place it in the basket | basket, bbq_sauce, butter, chocolate_pudding, floor, ketchup, orange_juice, salad_dressing | 32（10/4/10/8） |
| object/8 | pick up the salad dressing and place it in the basket | alphabet_soup, basket, cream_cheese, floor, ketchup, milk, salad_dressing, tomato_sauce | 30（10/4/9/7） |
| object/9 | pick up the tomato sauce and place it in the basket | basket, bbq_sauce, butter, chocolate_pudding, floor, milk, orange_juice, tomato_sauce | 31（10/4/10/7） |
| goal/0 | open the middle drawer of the cabinet | akita_black_bowl, cabinet, cream_cheese, flat_stove, plate, table, wine_bottle, wine_rack | 14（0/9/0/5） |
| goal/1 | open the top drawer and put the bowl inside | akita_black_bowl, cabinet, cream_cheese, flat_stove, plate, table, wine_bottle, wine_rack | 14（0/9/0/5） |
| goal/2 | push the plate to the front of the stove | akita_black_bowl, cabinet, cream_cheese, flat_stove, plate, table, wine_bottle, wine_rack | 14（0/9/0/5） |
| goal/3 | put the bowl on the plate | akita_black_bowl, cabinet, cream_cheese, flat_stove, plate, table, wine_bottle, wine_rack | 14（0/9/0/5） |
| goal/4 | put the bowl on the stove | akita_black_bowl, cabinet, cream_cheese, flat_stove, plate, table, wine_bottle, wine_rack | 14（0/9/0/5） |
| goal/5 | put the bowl on top of the cabinet | akita_black_bowl, cabinet, cream_cheese, flat_stove, plate, table, wine_bottle, wine_rack | 14（0/9/0/5） |
| goal/6 | put the cream cheese in the bowl | akita_black_bowl, cabinet, cream_cheese, flat_stove, plate, table, wine_bottle, wine_rack | 14（0/9/0/5） |
| goal/7 | put the wine bottle on the rack | akita_black_bowl, cabinet, cream_cheese, flat_stove, plate, table, wine_bottle, wine_rack | 14（0/9/0/5） |
| goal/8 | put the wine bottle on top of the cabinet | akita_black_bowl, cabinet, cream_cheese, flat_stove, plate, table, wine_bottle, wine_rack | 14（0/9/0/5） |
| goal/9 | turn on the stove | akita_black_bowl, cabinet, cream_cheese, flat_stove, plate, table, wine_bottle, wine_rack | 14（0/9/0/5） |
| 10/0 | turn on the stove and put the moka pot on it | chefmate_8_frypan, flat_stove, kitchen_table, moka_pot | 37（10/10/9/8） |
| 10/1 | put the black bowl in the bottom drawer of the cabinet and close it | akita_black_bowl, cabinet, kitchen_table, wine_bottle, wine_rack | 22（0/10/3/9） |
| 10/2 | put the yellow and white mug in the microwave and close it | kitchen_table, microwave, porcelain_mug, white_yellow_mug | 37（10/10/10/7） |
| 10/3 | put both moka pots on the stove | flat_stove, kitchen_table, moka_pot | 37（10/10/9/8） |
| 10/4 | put both the alphabet soup and the cream cheese box in the basket | alphabet_soup, basket, cream_cheese, ketchup, living_room_table, tomato_sauce | 32（10/6/9/7） |
| 10/5 | put both the alphabet soup and the tomato sauce in the basket | alphabet_soup, basket, butter, cream_cheese, ketchup, living_room_table, milk, orange_juice, tomato_sauce | 29（10/3/9/7） |
| 10/6 | put both the cream cheese box and the butter in the basket | alphabet_soup, basket, butter, cream_cheese, ketchup, living_room_table, milk, orange_juice, tomato_sauce | 29（10/3/9/7） |
| 10/7 | put the white mug on the left plate and put the yellow and white mug on the right plate | living_room_table, plate, porcelain_mug, red_coffee_mug, white_yellow_mug | 36（10/10/9/7） |
| 10/8 | put the white mug on the plate and put the chocolate pudding to the right of the plate | chocolate_pudding, living_room_table, plate, porcelain_mug, red_coffee_mug | 36（10/9/9/8） |
| 10/9 | pick up the book and place it in the back compartment of the caddy | black_book, desk_caddy, study_table, white_yellow_mug | 37（10/10/10/7） |

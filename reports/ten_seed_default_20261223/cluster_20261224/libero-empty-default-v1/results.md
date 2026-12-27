# 空指令评测

模型 26 / 26 完成。默认任务 = 先做成次数最多的任务，至少 10 个回合才算。

| 模型 | 回合 | 做成任意任务 | 默认任务 | 先做成的任务（次数） | 先动的东西（次数） |
|---|---|---|---|---|---|
| combined_s42 | 500 | 1 | 不够 10 次 | 酒瓶放柜顶 1 | nothing 473，wine_bottle_1 23，akita_black_bowl_1 4 |
| combined_s43 | 500 | 6 | 不够 10 次 | 碗放炉子 4，酒瓶放架 1，开炉子 1 | nothing 252，akita_black_bowl_1 199，wine_bottle_1 46，flat_stove_1:0 3 |
| combined_s44 | 500 | 12 | 碗放柜顶 | 碗放柜顶 12 | nothing 341，wine_bottle_1 80，akita_black_bowl_1 67，wooden_cabinet_1:2 6，wooden_cabinet_1:0 3，wooden_cabinet_1:1 3 |
| counterfactual_s42 | 500 | 9 | 不够 10 次 | 碗放柜顶 7，碗放盘子 1，中间抽屉 1 | nothing 373，wooden_cabinet_1:0 90，akita_black_bowl_1 27，wooden_cabinet_1:1 5，wine_bottle_1 5 |
| counterfactual_s43 | 500 | 67 | 碗放炉子 | 碗放炉子 65，开炉子 2 | akita_black_bowl_1 385，nothing 109，flat_stove_1:0 4，wine_bottle_1 1，cream_cheese_1 1 |
| counterfactual_s44 | 500 | 71 | 碗放柜顶 | 碗放柜顶 70，中间抽屉 1 | akita_black_bowl_1 249，nothing 168，wooden_cabinet_1:2 50，wooden_cabinet_1:0 16，wine_bottle_1 9，wooden_cabinet_1:1 6，plate_1 2 |
| none_s42 | 500 | 10 | 不够 10 次 | 碗放柜顶 5，中间抽屉 3，上层抽屉放碗 1，碗放盘子 1 | nothing 421，wooden_cabinet_1:0 53，wine_bottle_1 14，akita_black_bowl_1 8，wooden_cabinet_1:1 4 |
| none_s43 | 500 | 10 | 不够 10 次 | 酒瓶放架 5，碗放炉子 3，碗放柜顶 1，开炉子 1 | nothing 300，akita_black_bowl_1 115，wine_bottle_1 82，wooden_cabinet_1:0 3 |
| none_s44 | 500 | 111 | 碗放柜顶 | 碗放柜顶 105，上层抽屉放碗 4，碗放盘子 2 | akita_black_bowl_1 212，wooden_cabinet_1:0 201，nothing 87 |
| none_s45 | 500 | 20 | 不够 10 次 | 酒瓶放柜顶 8，碗放柜顶 7，酒瓶放架 3，上层抽屉放碗 2 | nothing 277，wooden_cabinet_1:0 100，wine_bottle_1 72，akita_black_bowl_1 51 |
| none_s46 | 500 | 7 | 不够 10 次 | 中间抽屉 5，碗放柜顶 2 | nothing 430，wooden_cabinet_1:0 32，akita_black_bowl_1 14，wooden_cabinet_1:1 11，plate_1 10，wine_bottle_1 3 |
| none_s47 | 500 | 9 | 并列 | 碗放柜顶 4，碗放炉子 4，上层抽屉放碗 1 | akita_black_bowl_1 419，nothing 72，wine_bottle_1 7，wooden_cabinet_1:0 1，cream_cheese_1 1 |
| none_s48 | 500 | 71 | 碗放炉子 | 碗放炉子 52，上层抽屉放碗 10，碗放柜顶 8，开炉子 1 | akita_black_bowl_1 278，nothing 142，wooden_cabinet_1:0 70，flat_stove_1:0 7，wine_bottle_1 2，cream_cheese_1 1 |
| none_s49 | 500 | 23 | 不够 10 次 | 碗放柜顶 9，碗放盘子 8，碗放炉子 6 | akita_black_bowl_1 443，nothing 38，wine_bottle_1 16，plate_1 2，cream_cheese_1 1 |
| none_s50 | 500 | 19 | 碗放柜顶 | 碗放柜顶 10，中间抽屉 9 | nothing 340，akita_black_bowl_1 69，wine_bottle_1 66，wooden_cabinet_1:1 20，wooden_cabinet_1:0 5 |
| none_s51 | 500 | 260 | 酒瓶放柜顶 | 酒瓶放柜顶 141，酒瓶放架 119 | wine_bottle_1 417，nothing 83 |
| paraphrase_s42 | 500 | 19 | 碗放柜顶 | 碗放柜顶 14，中间抽屉 2，碗放炉子 1，开炉子 1，碗放盘子 1 | nothing 352，akita_black_bowl_1 66，wine_bottle_1 45，wooden_cabinet_1:0 28，wooden_cabinet_1:1 6，flat_stove_1:0 3 |
| paraphrase_s43 | 500 | 9 | 不够 10 次 | 开炉子 5，碗放炉子 3，酒瓶放架 1 | nothing 399，akita_black_bowl_1 52，flat_stove_1:0 37，wine_bottle_1 9，cream_cheese_1 3 |
| paraphrase_s44 | 500 | 38 | 碗放柜顶 | 碗放柜顶 35，碗放盘子 2，中间抽屉 1 | nothing 214，wine_bottle_1 148，akita_black_bowl_1 133，wooden_cabinet_1:1 4，cream_cheese_1 1 |
| paraphrase_s45 | 500 | 9 | 不够 10 次 | 中间抽屉 8，碗放盘子 1 | nothing 380，akita_black_bowl_1 48，wooden_cabinet_1:0 31，wooden_cabinet_1:1 23，wine_bottle_1 9，wooden_cabinet_1:2 8，plate_1 1 |
| paraphrase_s46 | 500 | 39 | 中间抽屉 | 中间抽屉 28，开炉子 6，碗放盘子 3，碗放炉子 2 | nothing 295，akita_black_bowl_1 100，wooden_cabinet_1:1 37，wooden_cabinet_1:0 33，plate_1 13，flat_stove_1:0 12，cream_cheese_1 7，wooden_cabinet_1:2 3 |
| paraphrase_s47 | 500 | 34 | 碗放盘子 | 碗放盘子 14，碗放柜顶 12，碗放炉子 8 | akita_black_bowl_1 386，nothing 94，wooden_cabinet_1:0 18，cream_cheese_1 2 |
| paraphrase_s48 | 500 | 110 | 碗放柜顶 | 碗放柜顶 88，碗放炉子 22 | akita_black_bowl_1 384，nothing 107，wine_bottle_1 4，wooden_cabinet_1:0 3，plate_1 1，cream_cheese_1 1 |
| paraphrase_s49 | 500 | 8 | 并列 | 碗放炉子 3，碗放柜顶 3，碗放盘子 2 | wine_bottle_1 246，akita_black_bowl_1 128，nothing 126 |
| paraphrase_s50 | 500 | 56 | 碗放柜顶 | 碗放柜顶 55，碗放盘子 1 | nothing 218，akita_black_bowl_1 214，wine_bottle_1 57，wooden_cabinet_1:0 9，wooden_cabinet_1:1 2 |
| paraphrase_s51 | 500 | 57 | 开炉子 | 开炉子 32，酒瓶放架 19，酒瓶放柜顶 5，碗放炉子 1 | nothing 324，wine_bottle_1 91，flat_stove_1:0 64，akita_black_bowl_1 20，plate_1 1 |

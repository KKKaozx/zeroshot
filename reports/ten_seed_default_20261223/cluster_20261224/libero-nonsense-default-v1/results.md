# 两种非指令的评测

模型 26 / 26 完成。每种非指令只有 100 个回合，默认任务以空指令评测（500 个回合）为准，这里只看是否一致。

| 模型 | 指令 | 做成任意任务 | 先做成的任务（次数） | 先动的东西（次数） |
|---|---|---|---|---|
| combined_s42 | do something | 0 / 100 | 无 | nothing 96，wine_bottle_1 4 |
| combined_s42 | xxx | 0 / 100 | 无 | nothing 98，wine_bottle_1 2 |
| combined_s43 | do something | 5 / 100 | 碗放炉子 3，酒瓶放架 1，开炉子 1 | nothing 61，akita_black_bowl_1 28，wine_bottle_1 10，flat_stove_1:0 1 |
| combined_s43 | xxx | 1 / 100 | 碗放炉子 1 | akita_black_bowl_1 46，nothing 40，wine_bottle_1 14 |
| combined_s44 | do something | 1 / 100 | 碗放柜顶 1 | nothing 68，wine_bottle_1 17，akita_black_bowl_1 14，wooden_cabinet_1:1 1 |
| combined_s44 | xxx | 1 / 100 | 碗放柜顶 1 | nothing 57，akita_black_bowl_1 14，wine_bottle_1 12，wooden_cabinet_1:1 9，wooden_cabinet_1:2 7，wooden_cabinet_1:0 1 |
| counterfactual_s42 | do something | 3 / 100 | 碗放柜顶 2，碗放盘子 1 | wooden_cabinet_1:0 44，nothing 38，akita_black_bowl_1 17，plate_1 1 |
| counterfactual_s42 | xxx | 1 / 100 | 碗放柜顶 1 | wooden_cabinet_1:0 44，nothing 42，akita_black_bowl_1 14 |
| counterfactual_s43 | do something | 10 / 100 | 碗放炉子 9，开炉子 1 | akita_black_bowl_1 82，nothing 17，flat_stove_1:0 1 |
| counterfactual_s43 | xxx | 4 / 100 | 碗放炉子 4 | akita_black_bowl_1 80，nothing 20 |
| counterfactual_s44 | do something | 29 / 100 | 碗放柜顶 29 | akita_black_bowl_1 52，nothing 43，wine_bottle_1 3，plate_1 1，wooden_cabinet_1:2 1 |
| counterfactual_s44 | xxx | 25 / 100 | 碗放柜顶 25 | akita_black_bowl_1 51，nothing 30，wooden_cabinet_1:0 13，plate_1 2，wine_bottle_1 2，wooden_cabinet_1:1 1，wooden_cabinet_1:2 1 |
| none_s42 | do something | 5 / 100 | 碗放柜顶 3，上层抽屉放碗 2 | nothing 47，wooden_cabinet_1:0 42，akita_black_bowl_1 8，wine_bottle_1 3 |
| none_s42 | xxx | 4 / 100 | 碗放柜顶 2，中间抽屉 1，上层抽屉放碗 1 | wooden_cabinet_1:0 52，nothing 44，akita_black_bowl_1 2，wooden_cabinet_1:1 1，wine_bottle_1 1 |
| none_s43 | do something | 10 / 100 | 碗放炉子 10 | akita_black_bowl_1 42，nothing 41，wine_bottle_1 17 |
| none_s43 | xxx | 2 / 100 | 碗放柜顶 2 | nothing 58，wine_bottle_1 19，akita_black_bowl_1 18，wooden_cabinet_1:0 5 |
| none_s44 | do something | 36 / 100 | 碗放柜顶 36 | wooden_cabinet_1:0 40，akita_black_bowl_1 38，nothing 22 |
| none_s44 | xxx | 25 / 100 | 碗放柜顶 23，上层抽屉放碗 2 | wooden_cabinet_1:0 45，akita_black_bowl_1 38，nothing 16，wine_bottle_1 1 |
| none_s45 | do something | 17 / 100 | 碗放柜顶 13，上层抽屉放碗 3，酒瓶放柜顶 1 | nothing 40，wooden_cabinet_1:0 38，akita_black_bowl_1 15，wine_bottle_1 7 |
| none_s45 | xxx | 3 / 100 | 酒瓶放柜顶 2，上层抽屉放碗 1 | nothing 48，wooden_cabinet_1:0 35，wine_bottle_1 10，akita_black_bowl_1 7 |
| none_s46 | do something | 7 / 100 | 碗放柜顶 7 | nothing 77，akita_black_bowl_1 14，wooden_cabinet_1:0 6，plate_1 2，wooden_cabinet_1:1 1 |
| none_s46 | xxx | 2 / 100 | 碗放柜顶 2 | nothing 74，wooden_cabinet_1:0 17，akita_black_bowl_1 4，wooden_cabinet_1:1 4，plate_1 1 |
| none_s47 | do something | 9 / 100 | 碗放炉子 6，碗放盘子 2，碗放柜顶 1 | akita_black_bowl_1 88，nothing 9，wine_bottle_1 2，wooden_cabinet_1:0 1 |
| none_s47 | xxx | 4 / 100 | 碗放柜顶 2，碗放炉子 2 | akita_black_bowl_1 83，nothing 13，wooden_cabinet_1:0 4 |
| none_s48 | do something | 18 / 100 | 碗放炉子 9，碗放柜顶 7，开炉子 2 | akita_black_bowl_1 58，wooden_cabinet_1:0 19，nothing 19，flat_stove_1:0 3，wine_bottle_1 1 |
| none_s48 | xxx | 4 / 100 | 碗放柜顶 2，上层抽屉放碗 2 | wooden_cabinet_1:0 39，akita_black_bowl_1 38，nothing 21，flat_stove_1:0 1，wine_bottle_1 1 |
| none_s49 | do something | 12 / 100 | 碗放柜顶 7，碗放炉子 3，碗放盘子 2 | akita_black_bowl_1 85，nothing 10，wine_bottle_1 4，cream_cheese_1 1 |
| none_s49 | xxx | 7 / 100 | 碗放柜顶 3，碗放炉子 2，碗放盘子 2 | akita_black_bowl_1 89，nothing 9，wine_bottle_1 2 |
| none_s50 | do something | 15 / 100 | 碗放柜顶 15 | nothing 63，akita_black_bowl_1 32，wine_bottle_1 5 |
| none_s50 | xxx | 3 / 100 | 中间抽屉 2，碗放柜顶 1 | nothing 70，akita_black_bowl_1 16，wine_bottle_1 9，wooden_cabinet_1:1 3，wooden_cabinet_1:0 2 |
| none_s51 | do something | 54 / 100 | 酒瓶放架 29，酒瓶放柜顶 25 | wine_bottle_1 81，nothing 18，akita_black_bowl_1 1 |
| none_s51 | xxx | 38 / 100 | 酒瓶放柜顶 23，酒瓶放架 15 | wine_bottle_1 72，nothing 28 |
| paraphrase_s42 | do something | 12 / 100 | 碗放柜顶 7，碗放炉子 4，中间抽屉 1 | nothing 56，akita_black_bowl_1 21，wooden_cabinet_1:0 15，wine_bottle_1 6，wooden_cabinet_1:1 2 |
| paraphrase_s42 | xxx | 2 / 100 | 碗放柜顶 1，中间抽屉 1 | nothing 70，wooden_cabinet_1:0 18，akita_black_bowl_1 6，wooden_cabinet_1:1 3，wine_bottle_1 2，plate_1 1 |
| paraphrase_s43 | do something | 7 / 100 | 碗放炉子 3，酒瓶放架 2，开炉子 2 | nothing 76，akita_black_bowl_1 15，flat_stove_1:0 5，wine_bottle_1 4 |
| paraphrase_s43 | xxx | 6 / 100 | 碗放炉子 6 | nothing 59，akita_black_bowl_1 36，flat_stove_1:0 4，wine_bottle_1 1 |
| paraphrase_s44 | do something | 4 / 100 | 碗放柜顶 2，酒瓶放柜顶 2 | wine_bottle_1 58，nothing 35，akita_black_bowl_1 7 |
| paraphrase_s44 | xxx | 14 / 100 | 碗放柜顶 13，中间抽屉 1 | nothing 50，akita_black_bowl_1 33，wine_bottle_1 10，wooden_cabinet_1:0 7 |
| paraphrase_s45 | do something | 0 / 100 | 无 | nothing 86，wine_bottle_1 10，akita_black_bowl_1 4 |
| paraphrase_s45 | xxx | 4 / 100 | 中间抽屉 3，上层抽屉放碗 1 | nothing 61，wooden_cabinet_1:0 19，akita_black_bowl_1 11，wooden_cabinet_1:1 5，wine_bottle_1 3，plate_1 1 |
| paraphrase_s46 | do something | 14 / 100 | 中间抽屉 12，碗放炉子 1，开炉子 1 | nothing 73，wooden_cabinet_1:1 11，akita_black_bowl_1 9，wooden_cabinet_1:0 5，plate_1 1，flat_stove_1:0 1 |
| paraphrase_s46 | xxx | 4 / 100 | 碗放盘子 1，碗放炉子 1，上层抽屉放碗 1，中间抽屉 1 | nothing 43，wooden_cabinet_1:0 32，akita_black_bowl_1 21，wooden_cabinet_1:1 2，cream_cheese_1 1，plate_1 1 |
| paraphrase_s47 | do something | 12 / 100 | 碗放炉子 11，碗放盘子 1 | akita_black_bowl_1 88，nothing 11，wooden_cabinet_1:0 1 |
| paraphrase_s47 | xxx | 4 / 100 | 碗放盘子 2，碗放柜顶 1，上层抽屉放碗 1 | akita_black_bowl_1 55，nothing 26，wooden_cabinet_1:0 18，cream_cheese_1 1 |
| paraphrase_s48 | do something | 36 / 100 | 碗放炉子 31，开炉子 5 | akita_black_bowl_1 79，nothing 20，wine_bottle_1 1 |
| paraphrase_s48 | xxx | 17 / 100 | 碗放柜顶 13，碗放炉子 3，上层抽屉放碗 1 | akita_black_bowl_1 72，nothing 15，wooden_cabinet_1:0 13 |
| paraphrase_s49 | do something | 1 / 100 | 酒瓶放柜顶 1 | wine_bottle_1 60，akita_black_bowl_1 23，nothing 17 |
| paraphrase_s49 | xxx | 6 / 100 | 碗放柜顶 5，碗放盘子 1 | akita_black_bowl_1 52，nothing 32，wine_bottle_1 13，wooden_cabinet_1:0 3 |
| paraphrase_s50 | do something | 2 / 100 | 开炉子 1，碗放柜顶 1 | nothing 53，wine_bottle_1 26，akita_black_bowl_1 18，flat_stove_1:0 3 |
| paraphrase_s50 | xxx | 9 / 100 | 碗放柜顶 8，碗放盘子 1 | akita_black_bowl_1 34，nothing 32，wooden_cabinet_1:0 20，wine_bottle_1 14 |
| paraphrase_s51 | do something | 15 / 100 | 开炉子 8，酒瓶放架 4，酒瓶放柜顶 3 | nothing 65，wine_bottle_1 23，flat_stove_1:0 9，akita_black_bowl_1 3 |
| paraphrase_s51 | xxx | 3 / 100 | 酒瓶放架 2，酒瓶放柜顶 1 | nothing 74，wine_bottle_1 24，akita_black_bowl_1 2 |

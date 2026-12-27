"""从审阅过的候选里固定每条指令的 10 条换说法，并分成训练 5 条、测试 5 条。

输入：reports/libero_paraphrase_bank_20261112/candidates.json（tools/generate_libero_paraphrases_20261112.py 生成）
输出：reports/libero_paraphrase_bank_20261112/libero_paraphrase_bank_v1.json
      reports/libero_paraphrase_bank_20261112/bank_table.md（给人看的表）

审阅规则（2026-11-12，逐条阅读后按这些规则剔除，再从剩下的里挑说法尽量不同的 10 条）：
1. 物体名称不变，不加颜色或形容词（例如 Goal 里把 bowl 改成 black bowl 的剔除）。
2. Spatial 里说明"是哪只碗"的位置短语必须保留：on / on top of / off、next to / beside / adjacent to、between。
   - "on the X" 改成 "from the X" 的剔除（"from the wooden cabinet" 可能指柜子里面，会和 "in the top drawer" 任务混淆；其他 on 任务同样处理，规则统一）。
   - "next to" 改成 "near" 的剔除（更弱）。
   - "in the top drawer" 改成 "from the top drawer" 保留（抽屉本身就是容器，不会混淆）；"from table center" 原句就是 from。
3. 步骤不能少：Goal "open the top drawer and put the bowl inside" 必须说打开抽屉；"push" 只接受 push / slide，不接受 move / place / set / lift。
4. 不加方式或条件：gently、by picking it up、ensure / make sure；不改说话人（Shall I...、I'd like to...）；语法有问题的剔除（Picking up ..., please；句末 please 重复；Kindly ...?）。
5. 目的地不变：
   - "on top of the cabinet" 不接受 upper / highest / uppermost / topmost part、top shelf、top level、at the top of；接受 very top、atop。
   - 微波炉 "close it" 接受 close / shut the door，不接受 lid / hatch / compartment / cover。
   - "turn on the stove" 接受 switch on / activate，不接受 ignite / light / start。
   - "to the right of the plate" 不接受 "of it"、"its right"、"beside it"（指代不清），也不接受 "on the right side of the plate"（可能理解成放在盘子上）。
6. "both X and Y" 可以省略 both；"the two moka pots" 等同于 both。
7. "next to" 改成 "beside"、"inside / into" 代替 "in"、"center / middle" 互换、换动词（grab / take / lift / set / place / put）和礼貌句式都接受。
"""
import json
from pathlib import Path
import random
import re

ROOT = Path(__file__).resolve().parents[1]
D = ROOT / 'reports/libero_paraphrase_bank_20261112'
SPLIT_SEED = 20261112

# 每条指令选中的候选编号（candidates.json 里该指令 candidates 列表的下标），按上面的规则人工式审阅后选定
SELECTED = {
    0: [0, 1, 2, 3, 5, 13, 14, 16, 18, 21],
    1: [0, 1, 3, 4, 7, 9, 12, 13, 14, 15],
    2: [0, 1, 3, 4, 8, 13, 14, 15, 16, 18],
    3: [0, 1, 2, 5, 6, 10, 13, 14, 16, 17],
    4: [0, 1, 2, 4, 6, 8, 13, 14, 17, 21],
    5: [0, 1, 2, 4, 5, 6, 7, 13, 14, 16],
    6: [0, 2, 4, 6, 7, 8, 19, 20, 22, 24],
    7: [1, 2, 5, 7, 9, 11, 23, 25, 28, 33],
    8: [2, 11, 12, 15, 16, 18, 21, 23, 26, 30],
    9: [2, 8, 12, 15, 18, 19, 21, 40, 42, 44],
    10: [0, 1, 2, 3, 4, 5, 6, 8, 13, 16],
    11: [0, 1, 2, 3, 4, 7, 9, 10, 16, 17],
    12: [0, 1, 2, 3, 4, 7, 8, 13, 16, 21],
    13: [0, 1, 2, 3, 4, 5, 6, 10, 11, 16],
    14: [0, 1, 2, 3, 4, 5, 6, 9, 10, 15],
    15: [0, 1, 2, 3, 4, 5, 7, 10, 14, 19],
    16: [0, 1, 2, 3, 4, 6, 8, 14, 16, 19],
    17: [0, 1, 2, 3, 4, 5, 6, 10, 11, 21],
    18: [0, 1, 2, 3, 4, 5, 10, 12, 14, 15],
    19: [0, 1, 2, 3, 4, 6, 8, 10, 15, 18],
    20: [0, 1, 2, 3, 4, 6, 10, 14, 17, 18],
    21: [25, 42, 43, 44, 45, 46, 49, 52, 57, 58],
    22: [1, 2, 7, 24, 28, 29, 33, 34, 35, 36],
    23: [0, 1, 2, 3, 6, 11, 13, 15, 16, 20],
    24: [0, 1, 2, 3, 4, 6, 10, 13, 15, 16],
    25: [0, 1, 4, 7, 10, 11, 12, 13, 18, 21],
    26: [0, 2, 3, 4, 5, 6, 8, 9, 12, 14],
    27: [0, 1, 2, 3, 5, 6, 7, 9, 11, 15],
    28: [0, 1, 2, 6, 7, 9, 11, 14, 15, 23],
    29: [0, 1, 2, 4, 5, 7, 9, 15, 16, 21],
    30: [0, 1, 2, 3, 4, 7, 11, 14, 19, 20],
    31: [1, 2, 3, 4, 6, 8, 13, 14, 16, 22],
    32: [0, 1, 3, 4, 6, 8, 10, 11, 15, 17],
    33: [0, 1, 2, 3, 4, 5, 7, 9, 12, 13],
    34: [0, 1, 5, 7, 12, 14, 15, 17, 18, 21],
    35: [0, 1, 2, 3, 4, 6, 7, 11, 16, 18],
    36: [0, 1, 2, 3, 5, 11, 13, 15, 16, 22],
    37: [0, 1, 2, 4, 5, 9, 10, 12, 14, 16],
    38: [4, 6, 8, 10, 11, 12, 15, 18, 19, 21],
    39: [0, 1, 2, 3, 5, 6, 7, 11, 12, 15],
}
# 机械复查：选中的句子里不能出现这些词（对应上面的剔除规则）
BANNED = ['gently', 'near ', 'ensure', 'make sure', 'shall i', "i'd like", 'ignite', 'light the', 'start the', ' lid', 'hatch',
          'the compartment', 'cover', 'upper', 'highest', 'topmost', 'top shelf', 'top level', 'its right',
          'beside it', 'right side', 'picking it up', 'black bowl inside', 'please.', 'please?']


def main():
    src = json.loads((D / 'candidates.json').read_text(encoding='utf-8'))
    rows = src['instructions']
    assert sorted(SELECTED) == list(range(40))
    bank, lines = [], ['| # | 套件 | 原指令 | 训练用 5 条 | 测试用 5 条 |', '|---|---|---|---|---|']
    for k, row in enumerate(rows):
        idx = SELECTED[k]
        assert len(idx) == 10 and len(set(idx)) == 10, k
        texts = [row['candidates'][i]['text'] for i in idx]
        assert len({' '.join(re.findall('[a-z]+', t.lower())) for t in texts}) == 10, k
        for t in texts:
            low = t.lower()
            hit = [b for b in BANNED if b in low and not (b.startswith('please') and low.count('please') == 1)]
            assert not hit and not low.startswith('picking'), (k, t, hit)
            if row['suite'] == 'libero_spatial' and k in (6, 7, 8, 9):
                assert re.search(r'\b(on|off)\b(?! the plate)', low.replace('on the plate', '')), (k, t)
            if k == 21:
                assert 'open' in low, t
            if k == 38:
                assert 'right of the plate' in low, t
            if k == 22:
                assert 'push' in low or 'slide' in low, t
        order = list(range(10))
        random.Random(SPLIT_SEED + k).shuffle(order)
        train = [texts[i] for i in sorted(order[:5])]
        test = [texts[i] for i in sorted(order[5:])]
        bank.append({'suite': row['suite'], 'task_index': row['index'], 'file': row['file'], 'instruction': row['instruction'],
                     'train_paraphrases': train, 'test_paraphrases': test,
                     'candidate_indices': idx, 'train_candidate_indices': [idx[i] for i in sorted(order[:5])]})
        lines.append('| %d | %s | %s | %s | %s |' % (k, row['suite'].replace('libero_', ''), row['instruction'],
                                                    '<br>'.join(train), '<br>'.join(test)))
    out = {'format': 'libero-paraphrase-bank-v1', 'date': '2026-11-12', 'split_seed': SPLIT_SEED,
           'source': 'reports/libero_paraphrase_bank_20261112/candidates.json',
           'generator': src['model'] + '; ' + src['runtime'],
           'review': 'Claude 逐条阅读，按 tools/build_libero_paraphrase_bank_20261112.py 文件头的规则选定；需项目作者确认',
           'confirmed_by_user': False, 'tasks': bank}
    (D / 'libero_paraphrase_bank_v1.json').write_text(json.dumps(out, indent=1, ensure_ascii=False) + '\n', encoding='utf-8')
    (D / 'bank_table.md').write_text('\n'.join(lines) + '\n', encoding='utf-8')
    print('OK 40 instructions x (5 train + 5 test)')


if __name__ == '__main__':
    main()

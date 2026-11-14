# 给 Lipo 老师的邮件草稿（2026-11-03）

用法：英文部分可以直接放进邮件；最后的中文是给你自己看的对照，不用发。
详细数字和证据文件见 `docs/OPEN_QUESTIONS_20261102.md`。

---

## 英文草稿

Dear Lipo,

**The problem.** The policy trained on Bridge works on held-out Bridge data, but in LIBERO it generalises very poorly. The arm drifts away without approaching the target object, and changing the instruction does not move it towards the named object.

**What I checked and ruled out:**

1. *The model cannot learn the task.* Ruled out. Trained and tested within LIBERO, the same model closes the drawer in 5/5 episodes and lifts the bowl in 4/5 episodes of a pick-and-place task.
2. *The model does not learn the source data.* Ruled out. On held-out Bridge episodes it beats a no-motion baseline (1.1 cm vs 1.9 cm at the first waypoint).
3. *The model ignores language.* Ruled out. On Bridge, giving it a wrong instruction raises its error from 6.6 cm to 8.4 cm.
4. *Robot state or velocity inputs cause the drift.* Ruled out. Removing them does not stop the drift.
5. *Mismatched coordinate axes between Bridge and LIBERO.* Ruled out. None of 48 axis conventions fixes the direction.
6. *Image resolution or camera angle.* Ruled out. Changing the resolution or using any of 10 camera viewpoints barely changes how similar LIBERO images look to Bridge.
7. *Too little source data.* A model trained on four OXE datasets fits even its own training data worse than a no-motion baseline, so adding sources does not help.

**Remaining likely causes:**

1. **Visual gap (main cause).** To the visual encoder, LIBERO scenes look very different from Bridge. The similarity is 0.45, against 0.85 between two Bridge scenes. The likely reasons are simulated rendering, a different robot arm and different objects.
   To test this, I trained the same model only on VIOLA, a simulated Panda dataset that looks much closer to LIBERO (0.71 vs 0.35 for Bridge on the same measure). I compared it with the Bridge model on 4 LIBERO tasks × 5 starts. The VIOLA model moved far more steadily (arm drift 29 cm vs 61 cm, better in 19/20 paired episodes). However, both models succeeded in 0/20 episodes, and neither got within 10 cm of the target. Two caveats apply: VIOLA uses the same robot and controller as LIBERO, and its actions contain no wrist rotation. So closer visuals seem to help motion control, but on their own they are not enough for the task to transfer.
2. **Language cannot be grounded as a result.** Because the model cannot match LIBERO scenes to what it learned, it cannot link object words in the instruction to objects in the image.
3. **Some unseen words (minor).** Some LIBERO object names, such as ketchup and milk, never appear in Bridge. However, tasks whose words are all known also fail, so this is not the main cause.

**Question.** Given these results, how would you suggest I proceed with the experiments and the thesis?

Best regards,
Zixiao

---

## 中文对照（给你自己看）

**问题：** 在 Bridge 上能用，到了 LIBERO 泛化很差：机械臂乱飘，换指令也不会往对应物体去。

**排除了：**
1. 模型学不会 → LIBERO 里自己训练自己测，关抽屉 5/5，拿碗 4/5 抓起来了。
2. 源数据没学会 → Bridge 留出数据比"不动"好。
3. 不看语言 → 在 Bridge 上给错指令，误差会变大。
4. 本体/速度输入导致漂移 → 去掉以后照样漂。
5. 坐标轴对不上 → 试了 48 种都不行。
6. 分辨率、相机角度 → 改了也几乎没变化。
7. 源数据太少 → 四个数据源一起训，连训练数据都学不好。

**剩下的原因：**
1. 画面差距（主要）：在模型看来，LIBERO 和 Bridge 差别很大。原因是仿真渲染、不同的机械臂、不同的物体。
   验证：只用 VIOLA（仿真 Panda，画面更像 LIBERO，0.71 对 Bridge 的 0.35）训练同一个模型，在 4 个 LIBERO 任务 × 5 个起点上和 Bridge 模型比。VIOLA 模型动作稳得多（漂移 29 对 61 cm，20 对里 19 对更小），但两个都是 0/20 成功，都没进过目标 10 cm 以内。打折扣的地方：VIOLA 和 LIBERO 是同一种机械臂和控制器；VIOLA 的动作里没有转腕。所以画面更像能让动作更稳，但光靠这个，任务还是迁移不过去。
2. 因为画面对不上，语言里的物体词也对不上画面里的物体。
3. 少数词没见过（次要）：比如 ketchup、milk。但词全认识的任务也失败了，所以不是主因。

**问题：** 在这种情况下，后面的实验和论文应该怎么安排？

---

## 备用：之前想到的具体问题（先不发）

老师回复以后，如果需要再细问，可以从这里挑：
1. 主结果能不能改成 Bridge 留出数据上的结果（含语言鲁棒性），LIBERO 零样本写成负结果加诊断？
2. 能不能只用 Bridge 训练，不用四源混合？
3. LIBERO 域内训练结果能不能作为上限参照写进论文？
4. 每个模型训练 10000 步，而不是 65536 步，可不可以？
5. 改写句子能不能用 7B 模型受控生成（试点 39/40 合格），再人工抽查？

# 当前主入口目标短配对结果：x0改善，仍未超过不动

用户提供232091完整终端输出，包含epsilon/sample各1101/1102/1103的120/120生成完成标记、Bridge64全部逐窗口误差和`MAIN TARGET EVALUATION REPAIR COMPLETE`。按原修复源码，该标记在保存并复算验收后打印；据此确认评价流程已完成，没有将231297原失败作业状态改写为成功。未收到独立sacct状态、原report/预测NPZ或其他来源与训练窗指标。日志最后`^C`是tail输出后的中断，不能据此判断集群任务被取消。

| 8192步同预算组 | 轨迹位置（归一化） | 轨迹旋转° | 终点位置（归一化） | 终点旋转° |
|---|---:|---:|---:|---:|
| epsilon | 1.908989 | 22.456540 | 2.654077 | 29.802597 |
| x0 / sample | 1.556888 | 13.698361 | 1.993653 | 18.754033 |
| 不动 | 1.024137 | 12.063044 | 1.369682 | 16.297180 |

位置是记录单位除0.1的归一化量，未新增物理单位或基座/TCP标定，不能直接称为厘米。四源不作混合物理位置平均。

x0相对epsilon轨迹位置下降18.44%、轨迹旋转下降39.00%，终点位置下降24.88%、旋转下降37.07%。64组中分别51/61/55/57组改善。按预定64组bootstrap、先对三次采样取平均的95%差值区间依次为[-0.44550,-0.25945]、[-10.01875,-7.50027]、[-0.79412,-0.52783]、[-13.08368,-8.98765]，均低于0。它支持当前主入口配方下目标选择有明确条件效应，不是只有旧DINO+9D状态配方才受影响。

但x0相对不动，四均值仍高52.02%、13.56%、45.56%、15.08%；相应差值组区间均高于0。该8192更新前缀尚未建立超过不动的基本生成能力。不能据此断言65536步x0无效，也不能把此前65,536步epsilon与本短x0作目标单变量比较。仍是单训练seed和重复使用验证组；组bootstrap不包含训练seed不确定性，不是LIBERO、跨任务成功或正式最终测试结论。

本地已从日志的192条逐窗口记录独立复算12个均值、两组配对区间和比例；不动基线还使用本地不可变同64窗原始数字标签逐窗重算，全数相符。尚无epsilon/x0原预测数组，不冒称其轨迹误差已从原预测独立重算。证据见`reports/oxe_target_eval_repair_232091/{terminal_output.txt,bridge64_logged.json,analysis.json}`。

下一步只读232091已有`report.json`中的32个实际见过训练窗口和88个验证窗口的分来源汇总，判断改善是否也出现在训练窗、其他来源是否相似。没有新增训练/推理/窗口/seed预算；两组现有终点继续保留，主模型和LIBERO大评价均未放行。

## 补齐分来源训练/验证摘要

用户随后贴出原报告8个来源/角色汇总，评价完成True。Bridge验证数字与先前完整逐窗口复算逐值一致。每来源训练只覆盖8个预选、在该8192前缀实际呈现过的窗口；验证Bridge64、其他来源各8。不得称为完整训练集拟合结论。

| 来源 | x0训练轨迹位置 | 不动训练轨迹位置 | x0相对不动训练增幅 | 验证增幅 |
|---|---:|---:|---:|---:|
| Bridge | 1.31439 | 0.88542 | 48.45% | 52.02% |
| Language Table | 1.02153 | 0.62293 | 63.99% | 86.48% |
| BC-Z | 1.03835 | 0.54646 | 90.02% | 93.13% |
| Fractal | 1.93961 | 1.25795 | 54.19% | 136.09% |

全部可用轨迹/终点位置与旋转均值，x0均高于各自不动基线；LT旋转null符合仅XY监督，不是缺失补零。x0没有让所有来源的所有指标都比epsilon好：Fractal训练轨迹位置1.93961比epsilon1.93103高0.44%。

问题同时出现在这些已见训练窗和留出窗，单纯以“训练很好、只是过拟合”解释不充分。当前只看到生成能力尚不足，无法凭这8窗/来源的汇总断定是优化/预算不足、条件信息不足、标签/来源语义或采样误差；不能据此宣布四源混训或Adapter必然有错。不同角色动作幅度也不同，例如Fractal不动训练1.25795/验证0.61690，直接比较训练与验证绝对误差可能混入任务难度差异。

下一步复用232091已保存的`report.json`、`repair_receipt.json`和`predictions_and_targets.npz`下载至本地，CPU独立复算指标及位置能量/方向/三次采样波动分解。工具`tools/audit_existing_oxe_position.py`已准备，5项CPU夹具通过（含完整NPZ/JSON读取、指标篡改拒绝、LT未观测Z/尾部忽略、波动与系统误差分解）。不拟合缩放系数，不产生新策略或采样，0GPU/0优化。真实数组尚未下载，不提前声称幅度、方向或随机波动是哪一个根因。新证据在`reports/oxe_target_eval_repair_232091/source_summary_{terminal.txt,analysis.json}`。

本机PowerShell下载现有三个小结果文件（不含权重，无需集群新任务）：

```powershell
$oxeResultDir = "D:\ntu_related\dissertation\Zero_shot\reports\oxe_target_eval_repair_232091\cluster"
New-Item -ItemType Directory -Force -Path $oxeResultDir | Out-Null
$oxeResultRemote = "USER@CLUSTER_HOST:/projects/Zeroshot/runs/oxe-target-short-eval-fixed-232091"
scp "${oxeResultRemote}/report.json" "${oxeResultRemote}/repair_receipt.json" "${oxeResultRemote}/predictions_and_targets.npz" $oxeResultDir
```

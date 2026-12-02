# 保留DINO位姿改善，补齐独立夹爪：代码已准备

2026-10-30。按用户最新选择，当前路线固定为229116 DINO位姿策略不更新，新增独立夹爪。**原模型负责生成位姿，新模块只决定张开/闭合。** Min-SNR包保留为停用候选，不提交；不继续参数核查、不重跑旧抓取/DINO比较。

本轮已做：

- `code/dino_gripper_sidecar.py`实现独立约27万参数夹爪，以及只替换第8列、前7列保留的组合采样。
- `code/legacy_dino_gripper_execution.py`实现原9D位姿端口/连续实测开度、工具右相对→目标世界左相对动作转换，绑定同一时刻的Panda夹爪测量。不会把229116当成234100的18D/命令历史接口。
- 从既有229116原NPZ保留1836训练窗+40开发窗的上下文与3个已有生成draw，提取1876条原连续开度并逐条匹配原SHA。读取既有211分片的状态字段、不解码图片或动作，约65.6秒；材料9.54MB。没有新编码、重采样位姿或模型训练。
- 独立部署包包含2048步训练、Adam/RNG断点、终点命令/事件评价及回读验证、防重复提交，以及完整策略加载器和可选一次有界LIBERO入口。

## 怎样保护已有改善

原229116权重文件不写入、不覆盖。夹爪训练不加载位姿网络，优化器只有新夹爪参数；源检查点SHA在训练前后核对。组合推理沿用原采样调用，只覆盖夹爪一列。

3项CPU测试已在源码与隔离包内通过（同一3项，不累计成6项）：实际调用原100步采样方法，经过独立夹爪一次synthetic更新后，相同输入/seed下的7D位姿、采样后RNG与源参数均逐值不变；另验证原9D/连续状态、工具相对几何、开合事件指标与同一观测绑定。这不是229116真实完整权重/DINO在线加载或物理回合验证。

**保护范围是相同输入下的位姿输出，不保证新夹爪执行后，后续场景/观测或整段闭环轨迹仍相同。** 旧PyBullet3/3和旧DINO开发改善仍分别有效，不能拼接成新增完整策略已经抓取成功。

## 一个固定训练预算

只训练新夹爪，seed42、batch64、Adam1e-4、wd0、clip1，2048更新，单A40预计1–4分钟、作业硬上限10分钟，进程480秒；每512完整头/Adam/计划/RNG断点，输出余量256MiB。无早停选权重、扫头/seed/阈值或自动续训。

使用原生成位姿训练夹爪，避免训练时只看干净专家位姿；3个既有draw不等于3个独立训练seed。终点只评价原训练/开发窗口；不使用LIBERO监督。

离线验收预先固定：开发开/闭平均召回率≥0.80且严格优于最佳简单基线；未来16步内部张开、闭合切换的精确步F1均≥0.50。当前测量阈值保持基线的平均召回约0.541、两个事件F1均0；它只是预测基线，不冒充已知先前命令。开发包含28个内部切换，覆盖两个方向；3draw重复计数，不是84个独立事件。完整报告两类召回、事件TP/FP/FN和整窗准确率。

不通过即收口，不自动改门槛或跑仿真。通过只表示这批源端条件下夹爪离线准入，不是抓取成功率。

## 接线准备和未完成项

`deployment/dino_gripper_sidecar_v1/load_policy.py`绑定原完整源权重/源码/配置/9D统计及通过门槛的gripper.pt。源权重本机仍没有下载，集群直接复用原路径，不要求先下载才训练夹爪。

`run_engineering.py`只有显式`--run`才启动：一个已排除LIBERO90任务、既有初态，最多200tick/50次调用、含加载600秒，不读取专家未来或中途纠正状态，已存在输出即拒绝。这个入口尚未执行，实际完整权重加载与物理接线尚待后续验收，不承诺会成功。

测量迁移仍采用披露的Panda宽度`sum(abs(qpos))/.08`及既有空间工程约定；没有把它当物理标定，也不再以未知参数阻止准备工作。

## 可审阅包与命令

代码/材料ZIP约9.94MB、28成员，逐成员SHA核对通过，不含529MB源权重或视觉缓存。完整说明见[包内README](../deployment/dino_gripper_sidecar_v1/README.md)。

本机PowerShell上传：

```powershell
scp "D:\ntu_related\dissertation\Zero_shot\cluster_packages\dino_gripper_sidecar_v1_20261030.zip" "USER@CLUSTER_HOST:/projects/Zeroshot/"
```

用户审阅10分钟预算后，在集群终端首次部署/提交：

```bash
cd /projects/Zeroshot
test ! -e dino_gripper_sidecar_v1
unzip -n dino_gripper_sidecar_v1_20261030.zip
cd dino_gripper_sidecar_v1
sha256sum -c SHA256SUMS
bash submit_once.sh
```

日志：

```bash
JOB=$(cat /projects/Zeroshot/dino_gripper_sidecar_v1/job_id.txt)
tail -n 60 -F /projects/Zeroshot/logs/dino-gripper-sidecar-${JOB}.out
```

尚未执行SSH/sbatch、真实数据训练或新仿真。本次交付解除“没有保护旧位姿成果的夹爪补全实现”的准备缺项，源端夹爪能力和完整闭环成果尚未新增。

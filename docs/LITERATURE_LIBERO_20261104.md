# 文献初查：用 LIBERO 测试的工作用什么训练、怎么处理图像差异（2026-11-04）

> 这是第一轮网上检索的整理，数字多来自论文摘要和别的论文的对比表，**引用前要回原论文核对**。

## 一句话结论

几乎所有在 LIBERO 上报高分的工作，都**用了 LIBERO 自己的示教数据做微调**。只用真实数据（OXE）、不碰 LIBERO 数据就去测 LIBERO，这一轮没找到成功的先例。另外，只要相机角度或初始状态稍微一变，这些模型就会大幅掉分，所以"图像差异"本身就是这个领域公认还没解决的难题。

## 1. 用 LIBERO 测试的工作，用什么训练

| 方法 | 预训练数据 | 在 LIBERO 上 | LIBERO 平均成功率（四个套件） |
|---|---|---|---|
| Diffusion Policy | 无 | 只用 LIBERO 示教从头训 | 约 72% |
| Octo | OXE | 用 LIBERO 示教微调 | 约 75% |
| OpenVLA | OXE（约 97 万条） | 用 LIBERO 示教微调；单张第三人称图，无 proprio | 约 76.5% |
| OpenVLA-OFT | OXE（沿用 OpenVLA） | 用 LIBERO 示教微调；加腕部相机和 proprio、动作块 | 约 97% |
| π0 | 自有数据 + OXE | 用 LIBERO 示教微调 | 约 94% |
| π0.5 | 同上，更大 | 用 LIBERO 示教微调 | 约 97% |
| LAPA / UniVLA | 无动作标签的视频学"潜在动作" | 用 LIBERO 示教微调 | 约 66–84% / 约 95% |

规律：**LIBERO 是"微调后测"的基准**。预训练数据（OXE、视频）的作用是让微调更省数据、更稳，而不是直接零样本迁移。

## 2. 有没有人做"不用 LIBERO 数据"的零样本测试

- 这一轮检索没找到"只用 OXE 训练、直接测原版 LIBERO"的成功结果。OpenVLA、Octo 论文里的 LIBERO 数字都是微调后的。
- **LIBERO-Plus**（2025，arXiv 2510.13626）：用 LIBERO 训练，再在扰动过的 LIBERO 上零样本测试。OpenVLA 在相机角度变化下从 76.5% 掉到约 1%，机器人初始状态变化下掉到约 4%。有腕部相机的模型（如 OpenVLA-OFT）对视角变化更稳。还发现很多模型"看起来稳"其实是因为**忽略了语言指令**。
- **LIBERO-PRO**（2025，arXiv 2510.03827）：换物体、换初始状态、改指令、换环境后，在原版 LIBERO 上 90% 以上的模型可以掉到 0%。作者认为这些模型主要是记住了训练轨迹和布局。
- **真实数据 → 仿真的零样本测试，领域里一般用 SimplerEnv，不用 LIBERO**（见下面 3a）。SimplerEnv 专门把仿真场景做得像 Bridge 和 Fractal 的真实画面。

**对我们的意义：** OXE → LIBERO 零样本几乎没有先例。连"同一个 LIBERO、只改相机角度"都能让模型崩掉，我们跨数据集、跨机器人、真实到仿真的差距要大得多。这可以作为论文的定位：系统地说明这个设定为什么难、难在哪。

## 3. 别人怎么处理图像差异（四类思路）

### 3a. 让测试画面像训练画面
- **SimplerEnv**（2024，arXiv 2405.05941）：把真实背景贴进仿真（绿幕），再把真实物体纹理投到仿真物体上，让用 Bridge/Fractal 训练的模型在仿真里测得准。作者发现只贴背景不够，机器人和物体的纹理也很关键。
- **Mirage**（RSS 2024，arXiv 2402.19249）：测试时把画面里的目标机器人抠掉，换成训练时那个机器人的渲染图（cross-painting），实现跨机器人零样本迁移。需要知道相机参数和机器人模型。

### 3b. 让训练画面更多样
- **RoVi-Aug**（CoRL 2024，arXiv 2409.03403）：用扩散模型把训练图里的机器人换成别的型号、把相机视角换掉，训练出的策略能零样本用到新机器人上。
- **SimplerEnv 的 Variant Aggregation**：思路相反，大量随机化场景外观（域随机化）。
- **LIBERO-Plus**：用 2 万多条扰动过的轨迹训练 OpenVLA-OFT，相机视角下的成功率升到约 93%。但用的仍然是 LIBERO 仿真里生成的数据。

### 3c. 用和外观无关的中间表示
- **HAMSTER**（ICLR 2025，arXiv 2502.05485）：上层视觉语言模型先在图上画出一条 2D 路径，下层策略照着路径执行。上层可以用仿真、视频、别的机器人等"异域"数据训练，跨域效果比一体式 VLA 好。
- **潜在动作（LAPA、UniVLA）**：从视频前后两帧学一个和机器人无关的"动作编码"。但最后仍要在目标环境上微调真实动作。
- **LAP**（2026，arXiv 2602.10556）：把动作写成文字（例如"向前 5 cm"），并随机切换参考坐标系（机器人底座或末端），在三种没见过的真实机器人上零样本平均成功率 50% 以上。只在真实机器人上测，没测 LIBERO。

### 3d. 换传感器或加训练数据
- **腕部相机**：LIBERO-Plus 发现，有腕部相机的模型对第三人称视角变化明显更稳。
- **仿真和真实数据一起训练**（RSS 2025，arXiv 2503.24361）：混合训练平均提升约 38%。但这需要目标仿真的数据，对我们来说属于"用 LIBERO 监督"，和主线规则冲突。

## 4. 和我们最近几个检查的联系

- **proprio**：OpenVLA 不用 proprio，只看单张图，微调后能到约 76%。OpenVLA-OFT 加了 proprio 和腕部相机，到约 97%。这和我们的发现一致：只看单帧缺"手臂此刻怎么动"的信息，加 proprio 或腕部相机会好很多。但他们都在目标环境上微调过，proprio 的坐标含义是对齐的；跨机器人零样本时没有这个条件。
- **语言**：LIBERO-Plus 和 LIBERO-PRO 都发现模型常常忽略指令。我们这边去掉文字后线性模型结果几乎不变，也是同一个现象。
- **可借鉴、且不违反"主线不用 LIBERO 监督"的方向**（需要和老师商量）：
  1. 3a 的思路：在 LIBERO 渲染时把画面处理得像 Bridge（背景、纹理、机器人外观）。只改测试时的输入，不训练。
  2. 3b 的思路：训练时对真实图像做机器人或视角替换增强。
  3. 3c 的思路：先预测和外观无关的中间量（如 2D 路径），再转成动作。

## 来源

- LIBERO-Plus: https://arxiv.org/abs/2510.13626
- LIBERO-PRO: https://arxiv.org/abs/2510.03827
- SimplerEnv: https://arxiv.org/abs/2405.05941 ，https://simpler-env.github.io
- Mirage: https://arxiv.org/abs/2402.19249
- RoVi-Aug: https://arxiv.org/abs/2409.03403
- HAMSTER: https://arxiv.org/abs/2502.05485
- UniVLA: https://arxiv.org/abs/2505.06111
- LAP: https://arxiv.org/abs/2602.10556
- OpenVLA: https://arxiv.org/abs/2406.09246
- OpenVLA-OFT: https://arxiv.org/abs/2502.19645
- Sim-and-Real Co-Training: https://arxiv.org/abs/2503.24361
- 成功率对比表来源之一（VLANeXt）: https://arxiv.org/abs/2602.18532

## 5. 除了 proprio，还能怎么改（2026-11-07，读了 HAMSTER、LIBERO-Plus、Shadow、SimplerEnv 全文后补充）

### 读到的关键事实

- **LIBERO-Plus 表 1（相机视角扰动）：** OpenVLA-OFT（第三人称 + 腕部相机）从 97.1% 掉到 59.7%；同一模型只用第三人称（OFT_w），从 95.3% 掉到 16.8%。π0 掉到 15.8%，UniVLA 4.3%，OpenVLA 1.1%。作者的解释：腕部相机提供近距离的几何线索，第三人称视角变了它也基本不变。
- **SimplerEnv：** 对 OXE 训练的模型来说，影响最大的是桌面纹理和相机位置，光照和干扰物影响较小。Octo 对机械臂颜色特别敏感：仿真里机械臂没调色时成功率 0%，调成真实颜色后 29.3%。只贴背景不够，背景、物体、机器人要一起匹配，差距才明显缩小（real-sim gap 0.272 → 0.136）。
- **Shadow（CoRL 2024）：** 训练和测试时都把画面里的机器人涂成黑色剪影，并叠上另一台机器人在同一末端位姿下的剪影，两边画面就一致了。仿真里直接换机器人几乎 0%，用 Shadow 后 6 个任务里 5 个和原机器人一样好。代价是需要两台机器人的模型、关节角和准确的相机标定；标定误差 1 cm / 5° 时成功率就明显下降。场景（背景、相机）要基本一致。
- **HAMSTER（ICLR 2025）：** 上层模型输出图像上的 2D 路径：一串归一化像素坐标 (x, y) 加夹爪开/合。它用 RLBench 仿真、Bridge、DROID 数据训练，不用目标环境的数据。下层策略把这条路径画在图上作为输入。新相机视角下，OpenVLA 成功率 0.23，HAMSTER 0.73–0.98。但下层策略仍用了约 320 条目标环境的示教。

### 对照我们的情况

我们已经知道的问题：
1. Bridge 和 LIBERO 的画面差别大（DINO 相似度 0.35；VIOLA→LIBERO 是 0.71）；
2. 各数据集坐标轴方向不同（交叉测试要试 48 种轴对齐）；
3. 单帧画面缺"手臂此刻怎么动"的信息（这次的检查）；
4. 文字几乎没用上。

| 改法 | 来源 | 解决哪个问题 | 是否用 LIBERO 监督 | 成本 |
|---|---|---|---|---|
| A. 测试时把 LIBERO 画面改得像 Bridge：机器人涂成剪影或调色、换桌面/背景纹理 | SimplerEnv、Shadow | 1 | 否，只改测试输入 | 低：LIBERO 仿真直接给机器人分割掩码和相机参数 |
| B. 加腕部相机 | LIBERO-Plus | 1（也可能部分帮 3） | 否 | 中：要找带腕部相机的 OXE 数据（如 DROID，也是 Franka 机械臂），要重做数据包和训练 |
| C. 改成预测图像上的 2D 路径，在 LIBERO 里用深度和相机参数换成 3D 目标点 | HAMSTER | 2（像素坐标不受机器人坐标系影响），部分 1 | 否（如果下层用固定的控制器，不训练） | 高：标签要用相机参数把末端位置投到图上，Bridge 没有标准标定；下层"不训练、直接控制"是我们自己的设想，HAMSTER 没做过 |
| D. 统一动作的参考坐标系（例如用末端坐标系或相机坐标系） | LAP（随机在底座/末端坐标系之间切换） | 2 | 否 | 中 |
| E. 生成式数据增强：换机器人外观、换视角 | RoVi-Aug、LIBERO-Plus | 1 | 否 | 高：要跑扩散模型生成大量图片 |

### 建议的顺序

1. **先做 A 的"画面相似度"检查（只在本机，不训练）：** 用我们已有的 DINO 相似度工具，比较 LIBERO 画面改造前后和 Bridge 的相似度（例如：机器人涂黑、桌面换成 Bridge 风格），看能不能从 0.35 往 0.7（VIOLA 的水平）靠。相似度没明显提高，就不用往下做；提高了，再拿现有模型去 LIBERO 测。
2. **B（腕部相机）**：先查清哪些 OXE 数据集有腕部相机、本机有没有，再决定。
3. **C（2D 路径）**：改动最大，但最直接针对"坐标轴对不上"。属于课题设计层面的决定，需要和老师商量。

注意：A、B、E 解决的是"跨域画面差异"，不能解决"单个数据集上都学不会"（问题 3）。问题 3 目前最直接的解法仍是 proprio 或过去的动作；C 和 D 也不直接解决它。

## 6. 哪些数据有腕部相机（方法 B 的数据检查，2026-11-07）

脚本 `tools/check_wrist_cameras_20261107.py`，结果和示例图在 `reports/wrist_camera_check_20261107/`。

**本机数据：**

| 数据集 | 腕部相机 | 说明 |
|---|---|---|
| Bridge v2（E:\dataset） | **没有** | 有 image_0–3 四个视角。image_0 每条都有，image_1/2 约 45%，image_3 约 12%。但看了 3 条示教的前、中、后三帧，image_3 也是固定的第三人称相机（机械臂在画面里移动，相机不动），不是腕部相机。`episode_metadata/has_image_k` 标志全是 0（连 image_0 也是），不能用，没有的视角是约 1.6 KB 的空白占位图 |
| Fanuc | **有** | `steps/observation/wrist_image` |
| Fractal、BC-Z、Language Table | 没有 | 只有一个相机 |
| VIOLA（本地是 robosuite 仿真副本） | 有 | `eye_in_hand_rgb` |
| LIBERO | 有 | `eye_in_hand_rgb` |

**OXE 里其他有腕部相机的数据集**（来自 OpenVLA/Octo 风格的 OXE 配置文件，第三方转载于 Hugging Face；机器人型号是我的记忆，下载前要按数据卡核实）：
- Franka 机械臂（和 LIBERO 同型号）：DROID（`wrist_image_left`，规模最大）、taco_play（`rgb_gripper`）、stanford_hydra、austin_buds、austin_sailor、austin_sirius、utaustin_mutex、iamlab_cmu_pickup_insert、furniture_bench、fmb；
- 其他机器人：jaco_play、berkeley_autolab_ur5、utokyo_xarm_pick_and_place、berkeley_mvp、berkeley_rpt、imperialcollege_sawyer_wrist_cam、roboset、berkeley_cable_routing、columbia_cairlab_pusht_real。

**结论：** 本机能直接用的真实腕部相机数据只有 Fanuc。要认真做方法 B，需要下载带腕部相机的 Franka 数据（例如 DROID 的一部分，或几个较小的 UT Austin Franka 数据集）。

来源：OXE 配置文件 https://huggingface.co/datasets/chenglongy/env_codebase/blob/main/data/oxe/configs.py

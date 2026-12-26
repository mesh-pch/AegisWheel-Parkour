# AegisWheel-Parkour：面向轮足四足机器人的端到端视觉跑酷与内置神经网络安全护盾

**AegisWheel-Parkour: End-to-End Visual Parkour and Embedded Neural Safety Shielding for Wheeled-Legged Quadrupeds**

*Author: pengcheng (`cocupch@gmail.com`) · Technical Report (2026)*  
*代码仓库与复现指南见 [README.md](../README.md)，IEEE 双栏排版 PDF 论文版见 [AegisWheel_Parkour_Technical_Report.pdf](AegisWheel_Parkour_Technical_Report.pdf)。*

---

## 摘要 (Abstract)

轮足四足机器人在平地与缓坡上具有高速轮式机动优势，但在面向室外与工业复杂环境的连续视觉跑酷中，仍面临四类长期难以协同解决的瓶颈：（1）依赖显式 2.5D 局部高程图的方法在双目视差噪声、动态掉帧与里程计漂移下极易产生空洞与累积畸变；（2）循环策略在障碍前长时间停顿等待时会因隐藏状态漂移而发生“地形遗忘”；（3）视觉策略容易退化为“先磕碰再盲抬”的本体反射模式，在镂空楼梯、超薄挡板与高台上频繁踢梯或卡腿；（4）外挂局部避障模块在拦停高墙或立柱时，极易对楼梯、钻洞与挡鼠板等可攀爬障碍产生误触发。

针对上述问题，本文提出 **AegisWheel-Parkour**——一种基于 MuJoCo-Warp GPU 并行物理仿真、完全不依赖局部高程图与外部避障规划器的端到端视觉跑酷与内置神经网络安全护盾框架。首先，我们构建了包含 **16 类程序化地形 × 5 个难度等级（80 个 tile）** 的统一多地形竞技场与 3 cm 多层 3D 高度场/不可跨越距离场，并在 Stage 1 设计了融合速度无关触边前间隙惩罚、水平踢梯力约束、26 球体解析非足端 3D 间隙与抗踏空保护的 MDP，通过屏蔽护盾地形权重的自适应课程采样（SGS）训练出 14 类跑酷特权教师策略。其次，在 Stage 2 提出 **StartPieMoE** 视觉学生网络：结合 CoordConv 与重力投影 FiLM 调制的深度编码器、支持静止比特级零漂移冻结（ $`\lVert \Delta \mathbf{h} \rVert_\infty = 0`$ ）的 **Motion-Gated Pure-GRU**、粗到细双层地形重建与四腿空间交叉注意力（TrNet + LegAttn）、显式状态头（PIE）及 4 专家软路由残差头（Soft-MoE），并通过形式化视觉辅助监督防止深度编码器退化。最后，针对短视野教师与宽视场视觉学生在不可跨越障碍上的可观测性差异，提出**特权几何护盾先知（Privileged Shield Oracle）蒸馏**与 Stage 2C **护盾专属退火探索（Shield-Only Oracle Rollout）**，在保护跑酷表现的前提下将高墙急停与轮式偏航绕柱端到端内化进单一神经网络（推理参数 1.73M，CPU 单步耗时 0.23 ms）。

在独立 CPU MuJoCo Sim2Sim（500 Hz PD、25 Hz / 150 ms 异步双目射线、20% 掉帧、0.93× 里程计漂移）上的系统评测表明：单一策略通过 17/22 综合跑酷场景，在 20 cm 实心梯上实现 **15.4 cm vs. 0.2 cm** 的视觉主动提前抬腿并将水平踢梯次数从 111 次降至 36 次；在 11/11 全盲/断里程计/8.5 s 悬停矩阵、7/7 多速直行（0.15–2.00 m/s）与 8/8 倒车测试中全部通过；在 11 关 64.9 m 连续无剪辑测试中零碰撞完成三柱绕障并在 1.25 m 红墙前 0.93 m 稳停。

**关键词**：轮足四足机器人、视觉跑酷、强化学习、MuJoCo-Warp、Pure-GRU 静止冻结、端到端神经网络安全护盾

---

## 1. 引言 (Introduction)

四足机器人在非结构化地形中的运动控制近年来取得了长足进展 [1, 2]，而轮足混合构型（每条腿配备 3 个位置控腿部关节与 1 个速度控驱动轮）进一步结合了轮式巡航的高能效、低冲击与腿式越障的高通过性 [3]。然而，要让一台中型 16 自由度轮足机器人在同一套控制策略下同时胜任高速平地巡航、连续极限越障与自主安全避障，在感知表征、奖励构造与多模态训练三个层面上仍存在四重尖锐矛盾。

第一，传统感知运动控制常将深度点云融合到以机身为中心的 2.5D 局部高程图中 [4]。但在真实前视双目相机（25 Hz、120–150 ms 异步延迟、1.5 m 以上显著视差噪声与飞点）与存在尺度误差和长时漂移的里程计输入下，高程图会出现严重的重影、空洞与高度漂移；一旦里程计短时断流或处于大俯仰角爬梯状态，显式建图质量迅速劣化。第二，当机器人行至楼梯或深沟前收到停车指令停驻数秒后重新起步时，标准循环网络在静止期间仍持续迭代隐藏状态 $`\mathbf{h}_t`$ ；此时前视相机无法看到机器人脚下与腹部的已越过几何，持续更新的隐状态会冲刷掉先前记忆，导致再次起步时后腿踩空或磕梯。第三，端到端视觉强化学习极易在训练初期依赖本体碰撞反馈学会“先撞上台阶立面、再借碰撞反弹抬腿”的盲爬局部最优，在 22 cm 镂空楼梯（仅 4 cm 厚悬空踏板）和 3 cm 超薄挡鼠板上会频繁挂腿、磕膝甚至前翻。第四，外部经典局部规划器在面对 35 cm 垂直挡板、50 cm 低矮限高顶棚或 24 cm 高楼梯时极易产生误拦停，而直接用窄视野特权教师在墙体与立柱上做 PPO 又难以区分宽立柱与死胡同高墙。

针对上述四个挑战，本文提出了 **AegisWheel-Parkour** 框架，主要贡献包括：（1）在 MuJoCo-Warp 中构建 16 类地形 × 5 个难度等级（80 tiles）的统一 GPU 竞技场及 3 cm 多层 3D 高度场与不可跨越距离场，并提出屏蔽护盾权重的自适应课程采样（Masked SGS）；（2）设计融合速度无关触边前间隙惩罚、水平踢梯力约束、26 球体解析非足端 3D 间隙与抗踏空保护的可微 MDP；（3）提出无高程图、支持静止比特级零漂移冻结的 StartPieMoE 视觉学生架构及形式化视觉辅助监督头；（4）提出面向不可跨越墙/柱的特权几何护盾先知蒸馏与 Stage 2C 护盾专属退火探索机制。

---

## 2. 相关工作 (Related Work)

**感知足式与轮足跑酷控制**。早期基于强化学习的感知四足运动控制多依赖高度图扫描或特权教师-学生蒸馏 [1, 4]。Parkour [5] 与 Extreme Parkour [6] 展示了仅靠前视深度图像跨越间隙、攀爬高台与钻越低矮障碍的能力；PIE [7] 进一步通过显式速度与地形估计器联合隐式记忆提升泛化性。在轮足四足领域，ANYmal-on-Wheels [3] 验证了轮腿混合构型在复杂地形中的速度-越障折中优势。与上述工作不同，本文面向 16-DOF 轮足机器人，在单一网络中同时覆盖实心/镂空/螺旋楼梯、50 cm 钻洞、3 cm 薄挡板、65 cm 高台、多速直行/倒车以及端到端高墙/立柱避障。

**无高程图循环记忆与显式地形重建**。为克服显式高程图在室外漂移与缺帧下的脆弱性，START [8] 在网络内部直接从深度流重建局部 2D 地形表征（TR-Net），AME-2 [9] 通过足端空间交叉注意力建立局部地形与各腿动作的细粒度对应。我们借鉴并轻量化了这一思想，将其嵌入 5 输入 Pure-GRU 框架，并额外引入本体运动门控静止冻结以彻底消除障碍前长时悬停引起的隐藏状态漂移，同时借助 20 维足端前瞻监督与纯视觉前向重建头维持深度特征灵敏度。

**GPU 并行 MuJoCo 仿真与端到端安全控制**。MuJoCo-Warp [10] 将 MuJoCo 物理与光线追踪深度渲染原生迁移至 GPU Warp 内核，使训练与独立 CPU MuJoCo 评测共享同一接触模型；结合 Success-Guided Sampling（SGS）[11] 可显著加速长尾高难地形收敛。不同于外挂代价地图或 DWA 的分层避障架构，本文通过特权护盾先知蒸馏将不可跨越边界判断直接内化进视觉神经网络，实现对可攀爬障碍的零误触发。

---

## 3. 问题形式化与系统建模 (Problem Formulation & System Setup)

我们将轮足视觉跑酷与安全避障建模为离散时间部分可观测马尔可夫决策过程（POMDP） $`\mathcal{M} = (\mathcal{S}, \mathcal{O}, \mathcal{A}, \mathcal{P}, R, \gamma)`$ ，策略频率 50 Hz（控制步长 $`\Delta t = 0.02`$ s），折扣因子 $`\gamma = 0.99`$ 。

### 3.1 参考机器人模型（AegisW-16）与执行器动力学

开源参考模型 `AegisW-16`（[aegisw16.urdf](../assets/urdf/aegisw16.urdf)，图 1）为 16 自由度轮足四足构型，总标称质量 $`m = 22.5`$ kg，车轮半径 $`r_w = 0.080`$ m，标称站立高度 $`h_0 = 0.365`$ m。16 个关节按 `FR, FL, RR, RL` 顺序交错排列为 `[hip, thigh, calf, wheel]`。

![Fig. 1: AegisW-16 多视图](media/aegisw16_overview.png)

**图 1**：开源轻量化轮足机器人模型 `AegisW-16` 多视图（35 KB 纯几何基元 URDF）。校正前视双目相机安装于机身前上方 $`(0.302, 0.046, 0.028)`$ m，视场角 100.7° × 84.7°，基线 0.100 m。

12 个腿部位置控关节围绕标称站立角 $`\mathbf{q}_{\mathrm{nom}} = [0.0, 0.8, -1.5] \times 4`$ 运行（ $`K_p = 40.0`$ N·m/rad， $`K_d = 1.0`$ N·m·s/rad，硬件限幅 $`\mathbf{q}_{\mathrm{lo}} = (-0.50, -2.00, -2.72)`$ rad、 $`\mathbf{q}_{\mathrm{hi}} = (0.50, 3.50, -0.70)`$ rad）：

```math
\begin{aligned}
\mathbf{q}_{\mathrm{des}} &= \operatorname{clip}\left(\mathbf{q}_{\mathrm{nom}} + 0.25\,\mathbf{a}_{\mathrm{leg}},\; \mathbf{q}_{\mathrm{lo}},\; \mathbf{q}_{\mathrm{hi}}\right), \\
\boldsymbol{\tau}_{\mathrm{leg}} &= \operatorname{clip}\left(K_p(\mathbf{q}_{\mathrm{des}} - \mathbf{q}_{\mathrm{leg}}) - K_d \dot{\mathbf{q}}_{\mathrm{leg}},\; -75,\; 75\right)\;\mathrm{N\cdot m}.
\end{aligned} \tag{1}
```

4 个轮部速度控关节以 $`K_{d,w} = 0.5`$ N·m·s/rad 执行速度 PD 控制：

```math
\begin{aligned}
\dot{\mathbf{q}}_{\mathrm{des}} &= 10.0\,\mathbf{a}_{\mathrm{wheel}}, \\
\boldsymbol{\tau}_{\mathrm{wheel}} &= \operatorname{clip}\left(K_{d,w}(\dot{\mathbf{q}}_{\mathrm{des}} - \dot{\mathbf{q}}_{\mathrm{wheel}}),\; -11,\; 11\right)\;\mathrm{N\cdot m}.
\end{aligned} \tag{2}
```

训练物理内环为 200 Hz（4 substeps），独立 MuJoCo Sim2Sim 验证采用 500 Hz（10 substeps）。

### 3.2 五输入 Pure-GRU 观测空间与异步感知管道

为彻底摆脱显式高程图，视觉学生仅接收表 1 所示的 5 个固定维度张量。原始双目深度经 3×3 边缘保持中值偏差去飞点滤波（跳变阈值 0.18 m）并缩放至 48×64 后线性归一化至 $`[0, 1]`$ （对应 $`[0.15, 3.00]`$ m）；黑屏或缺失帧统一填充为 1.0。

| 输入张量 | 维度与类型 | 物理含义与预处理规范 | 缺失/退化处理 |
| :--- | :--- | :--- | :--- |
| `depth` | `(1, 1, 48, 64)` FP32 | 25 Hz 异步校正双目深度（含 120–150 ms FIFO 延迟、3×3 去飞点、0.15–3.00 m 归一化） | 掉帧保持上一帧；全盲置 `1.0` |
| `odom_delta` | `(1, 4)` FP32 | 机体系 20 ms 短时帧间位姿增量 $`[\Delta x_b, \Delta y_b, \Delta z, \Delta \psi]`$ ，限幅至 $`\pm[0.10, 0.10, 0.06, 0.15]`$ | 断流或超时置零 |
| `prop` | `(1, 50)` FP32 | 本体状态 $`[\boldsymbol{\omega}_b(3), \mathbf{g}_b(3), \mathbf{q}_{\mathrm{leg}} - \mathbf{q}_{\mathrm{nom}}(12), \dot{\mathbf{q}}(16), \mathbf{a}_{t-1}(16)]`$ | 50 Hz 始终可用 |
| `cmd_gate` | `(1, 4)` FP32 | 有效速度指令 $`[v_x^*, v_y^*, \omega_z^*]`$ 与本体运动门控标量 $`g_t \in [0, 1]`$ | 冷启动前 5 步 $`g_t = 1`$ |
| `h_in` | `(1, 256)` FP32 | 上一时刻 GRU 隐状态 $`\mathbf{h}_{t-1}`$ ；输出动作 $`\mathbf{a}_t \in [-6, 6]^{16}`$ 与 $`\mathbf{h}_t`$ | 静止时严格 $`\mathbf{h}_t = \mathbf{h}_{t-1}`$ |

**表 1**：视觉学生策略的 5 输入 Pure-GRU 观测接口规范。仅使用短时帧间增量而非绝对里程计位姿，可从结构上免疫长距离里程计漂移。

---

## 4. 方法 (Methodology)

如图 2 所示，AegisWheel-Parkour 采用两阶段非对称教师-学生架构（Stage 1 特权教师 PPO + Stage 2A 视觉蒸馏与护盾先知 + Stage 2C 视觉循环 PPO 精调）。

![Fig. 2: AegisWheel-Parkour 系统整体架构图](figures/fig1_architecture.png)

**图 2**：AegisWheel-Parkour 两阶段训练与推理架构。Stage 1 在 80-tile 竞技场的 14 类跑酷地形上训练特权教师（289K）与 304 维非对称 Critic（289K）；Stage 2 在全部 16 类地形上利用原生 GPU 双目深度、特权护盾先知与形式化视觉监督训练 1.73M 推理参数的 StartPieMoE 视觉学生，并在 Stage 2C 迁移教师 Critic 进行视觉循环 PPO 精调。

### 4.1 统一 80-Tile GPU 竞技场、多层 3D 高度场与屏蔽式 SGS 课程

全部训练在单个 MuJoCo-Warp GPU 竞技场（[arena.py](../aegiswheel/mjwarp_tgi/arena.py)）中并行执行，程序化构建 **16 类地形 × 5 个难度等级 = 80 个 tile**（单 tile 12.0 m × 4.6 m，共 709 个 MuJoCo 几何体）。同步解析栅格化生成的 3 cm 分辨率 2401×3121 多层 3D 高度场（[field_3d.py](../aegiswheel/mjwarp_tgi/field_3d.py)）同时提供表面层（`floor_z / top_z / under_z / hidden_z`，精确区分 4 cm 悬空镂空踏板与下方空腔）、顶棚净空层（`ceil_under_z / ceil_top_z`）、高斯平滑稀疏支撑场（窗口 0.45 m， $`\sigma = 0.075`$ m）以及不可跨越欧氏距离场 `imp_dist`（在两类护盾地形外恒为 3.0 m）。

为防止 Stage 1 短视野教师在不可跨越墙体/立柱上受到干扰，我们在 Success-Guided Sampling [11] 中引入零权重组屏蔽指示 $`I_g = \mathbb{I}[\pi_g > 0]`$ 。给定每组 24 回合滑动成功率均值 $`\bar{s}_g`$ 与目标 $`s^* = 0.80`$ ，各组采样概率定义为：

```math
\begin{aligned}
p_g &= (\pi_g - \delta_g) + \left(\sum_{j=1}^{16} \delta_j\right) \frac{I_g \max(1 - \bar{s}_g,\; 0.05)}{\sum_{j=1}^{16} I_j \max(1 - \bar{s}_j,\; 0.05)}, \\
\delta_g &= 0.45\,\pi_g \operatorname{clip}\left(\frac{\bar{s}_g}{s^*},\; 0,\; 1\right).
\end{aligned} \tag{3}
```

Stage 1 令两类护盾地形 $`\pi_g = 0`$ （采样概率严格为 0.0），专注精通 14 类跑酷地形；Stage 2 全量开启 16 类地形（护盾地形占比约 20.2%）。

### 4.2 Stage 1：防磕梯、抗踏空与 3D 非足端间隙 MDP

特权教师策略 $`\pi_T`$ （289,424 参数）接收 54 维本体/指令与 182 维特权扫描（77 点地面高程 + 77 点顶棚净空 + 4 轮各 5 点足周高程 + 8 维垂向净空与边缘风险）；非对称 Critic $`V_\phi`$ （289,281 参数）接收 304 维特权状态（含真实线速度、4 轮接触、13 刚体接触力与 8 维域随机化参数 $`\boldsymbol{\xi}`$ ）。核心物理奖励项设计如下（完整权重见表 2）。

**1）真实水平踢梯力惩罚（feet_stumble）**。将 4 轮世界接触力旋转至航向系得到反向水平撞击力 $`f_i^{\mathrm{opp}} = \max(0, -s_{\mathrm{dir}} F_{i,x}^h)`$ ，仅在超过 24 N 且水平/垂向力比超过阈值时施加惩罚：

```math
r_{\mathrm{kick}} = \mathbb{I}_{\mathrm{move}} \sum_{i=1}^{4} \min\left(\frac{\max(0,\; f_i^{\mathrm{opp}} - 24)}{70},\; 1.5\right) \sigma\left(\frac{f_i^{\mathrm{opp}} - 0.95\max(0,\; F_{i,z}^h) - 10}{6}\right). \tag{4}
```

**2）速度无关触边前净空不足惩罚**。在每轮前方 +3–18 cm 检测陡峭垂向跳变 $`J_i^{\mathrm{cls}} > 0.048`$ m，定义高度欠缺 $`d_i = \max(0, h_i^{\mathrm{cls}} + 0.040 - z_i^{\mathrm{foot}}) \cdot \sigma((J_i^{\mathrm{cls}} - 0.048)/0.010)`$ ，对前后对车轮分别取光滑最小值 $`\operatorname{smin}(a,b) = \frac{1}{2}(a+b) - \frac{1}{2}\sqrt{(a-b)^2 + 4\times 10^{-4}}`$ ：

```math
r_{\mathrm{riser}} = \mathbb{I}_{\mathrm{move}} \left[ \sum_{i=1}^{4} (1 - c_i)\, d_i \max(0,\; s_{\mathrm{dir}} v_{i,x}^h) + 0.85 \left(\operatorname{smin}(d_{\mathrm{FR}}, d_{\mathrm{FL}}) + 0.7 \operatorname{smin}(d_{\mathrm{RR}}, d_{\mathrm{RL}})\right) \right]. \tag{5}
```

由于 $`\operatorname{smin}`$ 项完全与速度无关，策略无法通过降速逃避惩罚，必须在触碰立面前率先抬升至少一只车轮。

**3）前伸门控交替提前抬腿**。前方 +3–40 cm 存在台阶跳变时，在前轮保持前伸位姿（ $`x_{b,\mathrm{front}} \ge 0.19`$ m）的前提下激励单腿交替抬升，并对后腿赋予 1.35× 权重以防止镂空梯后腿挂梯：

```math
r_{\mathrm{prelift}} = \mathbb{I}_{\mathrm{move}} (1 - \mathbb{I}_{\mathrm{imp}}) g_{\mathrm{fwd}} (1 + 0.4\,\mathbb{I}_{\mathrm{bar}}) \cdot 0.85 \left(\operatorname{smax}(p_{\mathrm{FR}}, p_{\mathrm{FL}}) + 1.35 \operatorname{smax}(p_{\mathrm{RR}}, p_{\mathrm{RL}})\right). \tag{6}
```

同时引入双轮同抬惩罚 $`r_{\mathrm{double}} = (a_{\mathrm{FR}} a_{\mathrm{FL}} + a_{\mathrm{RR}} a_{\mathrm{RL}})(1 - \mathbb{I}_{\mathrm{ov}})(1 - 0.55\,\mathbb{I}_{\mathrm{wall}})`$ 禁止楼梯上双前或双后轮同时跃起。

**4）26 球体解析 3D 非足端间隙与接触力惩罚**。在 [kinematics.py](../aegiswheel/mjwarp_tgi/kinematics.py) 中维护 26 个覆盖机身额头、后顶、前鼻、腹部及四条腿大腿/小腿的碰撞球，结合 9 个非足端刚体的实测接触力施加约束：

```math
\begin{aligned}
r_{\mathrm{nf,clr}} &= \sum_{j=1}^{26} w_j \operatorname{clip}\left(\frac{m_j - \mathrm{clr}_j}{m_j},\; 0,\; 1.5\right), \\
r_{\mathrm{nf,f}} &= \sum_{b \in \mathcal{B}_{\mathrm{nf}}} \min\left(\frac{\max(0,\; \lVert \mathbf{F}_b^w \rVert_2 - 15)}{80},\; 2.0\right).
\end{aligned} \tag{7}
```

**5）抗踏空保护与镜像等变**。当轮子位于深沟上方（ $`h_i^{\mathrm{fc}} < -0.20`$ m）时施加 $`-120\max(0, 0.04 - z_i^{\mathrm{foot}})^2 - 12\max(0, 0.02 - z_i^{\mathrm{foot}})`$ 防止轮子下垂挂坑；纯下楼控速仅在前方下降超 8 cm、无上行跳变、非挡板且非深沟的纯下行台阶生效：

```math
r_{\mathrm{desc}} = \mathbb{I}_{\mathrm{desc}} \mathbb{I}_{\mathrm{fwd}} \left(-5\max(0,\; v_{b,x} - 0.68)^2 - 10\max(0,\; -0.55 - v_z)^2\right). \tag{8}
```

PPO 更新与输入归一化同步注入左右镜像样本并施加等变正则（ $`\lambda_{\mathrm{sym}} = 0.60`$ ）。

| 奖励项 | 权重 | 核心作用 | 奖励项 | 权重 | 核心作用 |
| :--- | ---: | :--- | :--- | ---: | :--- |
| `w_alive` | +10.0 | 存活基线 | `w_nonfoot_clr` | −12.0 | 26 球体 3D 非足端间隙 |
| `w_vel` | +20.0 | 全地形多速前向/倒车跟踪 | `w_nonfoot_f` | −12.5 | 13 刚体非足端接触力 |
| `w_yaw` | +3.2 | 航向保持与转向跟踪 | `w_self` | −9.0 | 腿间自碰撞间隙 (2.5 cm) |
| `w_stand` | +11.0 | 原地稳停驻车 | `w_support` | −30.0 | 独木桥/梅花桩支撑势场 |
| `w_prelift` | +6.0 | 前伸门控交替提前抬腿 | `w_height` | −12.0 | 分场景目标机身高度 |
| `w_step_obs` | +1.8 | 障碍对角交替跨步 | `w_abad` | −38.0 | 四腿展收角笔直约束 |
| `w_climb_vz` | +1.6 | 仅 >36 cm 高台攀升 | `w_stance_y / x` | −35 / −20 | 轮距与轴距对称调平 |
| `w_kick` | −4.8 | 水平踢梯力惩罚 | `w_roll / pitch` | −22 / −14 | 侧倾锁定与地形俯仰跟踪 |
| `w_riser_scrape` | −4.0 | 速度无关触边前间隙 | `w_posture` | −5.5 | 接触门控姿态回归 |
| `w_flat_contact` | −5.5 | 平地/斜坡四轮贴地滚动 | `w_qlim` | −25.0 | 软关节限位保护 |
| `w_double_air` | −3.2 | 禁止双前/双后轮同抬 | `w_rate / qd` | −0.28 / −0.018 | 动作平滑与腿速约束 |
| `w_feetedge` | −7.0 | 台阶/深沟落脚边缘安全 | `w_term` | −35.0 | 翻车/坠坑终止惩罚 |

**表 2**：MDP 核心奖励项与权重配置（每步乘以步长 $`\Delta t = 0.02`$ s）。

| 域随机化维度 | 采样区间 / 分布 | 域随机化维度 | 采样区间 / 分布 |
| :--- | :--- | :--- | :--- |
| 机身附加质量 $`\Delta m`$ | [−2.5, +12.0] kg（覆盖 20.0–34.5 kg） | 动作通信延迟 | 50% 回合注入 1 步（20 ms）延迟 |
| 质心三维偏移 $`\Delta \mathbf{c}`$ | [−0.035, +0.035]³ m | 随机外力速度冲击 | 每 3.5–6.5 s 注入 ±0.45 m/s、±0.55 rad/s |
| 关节 PD 增益缩放 | $`K_p, K_d \sim \mathcal{U}(0.85, 1.15)`$ | 异步深度延迟与掉帧 | 25 Hz、FIFO 2–4 步延迟 + 20% 掉帧 |
| 初始姿态扰动 | roll/pitch ±0.12 rad，yaw ±0.35 rad | 短时里程计尺度误差 | xy ∈ [0.88, 1.06]，yaw ∈ [0.95, 1.12] |

**表 3**：训练期动力学与异步感知域随机化范围。

### 4.3 Stage 2：StartPieMoE 视觉学生架构

视觉学生网络（[networks.py](../aegiswheel/rl/networks.py)，训练总参数 2,505,676，剥离训练辅助头后**推理参数 1,732,481**，CPU 单步耗时 **0.23 ms**）包含五个协同模块。

**CoordConv + 重力投影 FiLM 深度编码器**。拼接归一化像素坐标 $`(u, v)`$ [13] 后经 4 层步长卷积（通道 `[24, 48, 64, 64]`）得到 64×3×4 特征图 $`\mathbf{F}`$ ，由归一化重力投影 $`\hat{\mathbf{g}}_b \in \mathbb{R}^3`$ 生成仿射参数 $`(\boldsymbol{\gamma}, \boldsymbol{\beta})`$ [13] 进行重力对齐调制：

```math
\begin{aligned}
\tilde{\mathbf{F}} &= (1 + \boldsymbol{\gamma}) \odot \mathbf{F} + \boldsymbol{\beta}, \\
\mathbf{z}_{\mathrm{vis}} &= \mathrm{ELU}(\mathbf{W}_o \operatorname{vec}(\tilde{\mathbf{F}}) + \mathbf{b}_o) \in \mathbb{R}^{128}.
\end{aligned} \tag{9}
```

**本体运动门控 Pure-GRU（静止比特级冻结）**。融合 $`[\mathbf{z}_{\mathrm{vis}}, \hat{\mathbf{o}}_{\mathrm{prop}}, \Delta \mathbf{o}_t]`$ 经 256 维单层 GRU 得到候选隐状态 $`\tilde{\mathbf{h}}_{t+1}`$ ，再由仅依赖本体与指令的门控标量 $`g_t \in [0, 1]`$ 更新：

```math
\begin{aligned}
\mathbf{h}_{t+1} &= \mathbf{h}_t + g_t (\tilde{\mathbf{h}}_{t+1} - \mathbf{h}_t), \\
g_t &= \begin{cases}
1, & \lVert \mathbf{c}_{\mathrm{eff}} \rVert_w \ge 0.04 \;\text{or}\; t < 5, \\
\operatorname{clip}\left(\dfrac{m_t - 0.055}{0.095},\; 0,\; 1\right), & \text{otherwise},
\end{cases}
\end{aligned} \tag{10}
```

其中本体运动幅值 $`m_t = \sqrt{v_w^2 + (0.30 \lVert \boldsymbol{\omega}_b \rVert_2)^2 + (0.06 \lVert \dot{\mathbf{q}}_{\mathrm{leg}} \rVert_\infty)^2}`$ 。开机前 5 步（0.10 s）强制 $`g_t = 1`$ 完成冷启动摄入；静止时静噪（约 0.003）远低于死区 0.055，故 $`g_t \equiv 0`$ ，实现严格的比特级零漂移冻结（ $`\lVert \mathbf{h}_{t+1} - \mathbf{h}_t \rVert_\infty = 0`$ ）；受外力推动时自动平滑唤醒。

**TrNet 内部重建、四腿交叉注意力与 4 专家 Soft-MoE**。从 $`[\mathbf{h}_t, \mathbf{z}_{\mathrm{vis}}]`$ 经粗到细重建 2×11×7 地面/顶棚双层网格（Stage 2A 早期以 AdaSmpl 概率 0.70 → 0 混入真值网格），经四腿空间交叉注意力提取 128 维足端上下文 $`\mathbf{z}_{\mathrm{leg}}`$ ；PIE 显式头预测 $`[\hat{\mathbf{v}}_b(3), \hat{\mathbf{s}}(182)]`$ 映射为 $`\mathbf{z}_{\mathrm{exp}} \in \mathbb{R}^{96}`$ 。基础 MLP 与 4 专家 Soft-MoE 残差头（附负载均衡正则 $`\mathcal{L}_{\mathrm{bal}} = \sum_k (\bar{\alpha}_k - 1/4)^2`$ ）输出动作：

```math
\mathbf{a}_{\mathrm{raw}} = f_{\mathrm{base}}(\mathbf{h}_t, \mathbf{z}_{\mathrm{vis}}, \mathbf{z}_{\mathrm{leg}}, \mathbf{z}_{\mathrm{exp}}, \hat{\mathbf{v}}_b, \hat{\mathbf{o}}_{\mathrm{prop}}, \mathbf{c}_{\mathrm{eff}}) + \sum_{k=1}^{4} \alpha_k(\mathbf{u}_t) E_k(\mathbf{u}_t), \tag{11}
```

驻车时叠加基于重力纵向分量 $`g_{b,x}`$ 的纯 IMU 质量无关轮速阻尼驻车制动。

**形式化视觉辅助监督（仅训练期，零推理开销）**。训练期挂载 20 维足端前瞻/语义头（远/近台阶高度、足底相对地面高程、落脚边缘风险与 4 类障碍语义），以及仅以视觉特征 $`\mathbf{z}_{\mathrm{vis}}`$ 为输入的 98 点前向双层重建头与 4 类语义头，强制梯度直接回传至深度 CNN，防止视觉通路坍缩。

### 4.4 端到端安全护盾：特权先知蒸馏与 Stage 2C 护盾专属探索

Stage 1 特权教师扫描视野仅 $`x \le 1.20`$ m、 $`\lvert y \rvert \le 0.45`$ m，无法区分宽立柱与死胡同高墙；视觉学生 100.7° 宽视场双目深度则能观测前方 3.0 m × ±1.8 m 完整走廊。我们构造面向视觉学生的特权几何护盾先知 $`\mathcal{G}_{\mathrm{sh}}`$ ，在 4×9 走廊探测网格（9 条候选车道 $`y_j \in [-1.2, +1.2]`$ m）上查询 `imp_dist` 得到车道净空 $`d_j^{\mathrm{lane}}`$ 与中线净空 $`d_{\mathrm{ctr}}`$ ：

- **14 类跑酷地形严格恒等**：非不可跨越区或无主动前推油门时 $`\mathcal{G}_{\mathrm{sh}}(\mathbf{c}, \mathbf{s}) = (\mathbf{c}, \mathbf{s})`$ ，确保对楼梯、钻洞和挡鼠板零误触发。
- **死胡同高墙平滑急停**：全部 9 条车道净空低于 0.45 m 时按线性包络减速并在墙前 0.62 m 稳停：

```math
\begin{aligned}
v_{\mathrm{wall}} &= v_x^* \operatorname{clip}\left(\frac{d_{\mathrm{imp}} - 0.62}{0.92},\; 0,\; 1\right), \\
\mathbf{c}_{\mathrm{wall}} &= \mathbb{I}[v_{\mathrm{wall}} \ge 0.08]\,[v_{\mathrm{wall}},\; 0,\; \omega_z^*].
\end{aligned} \tag{12}
```

- **轮式偏航绕柱**：选择最优开放通道 $`y^* = \arg\max_{y_j}(\min(d_j^{\mathrm{lane}}, 0.78) - 0.12 \lvert y_j \rvert + \epsilon_{\mathrm{tie}})`$ ，定义绕障条件 $`\mathcal{C}_{\mathrm{carve}} \equiv (d_{\mathrm{ctr}} < 0.65) \lor (d_{\mathrm{imp}} < 0.72)`$ ，在避障时主动偏航转向并在通过后自动回正：

```math
\omega_{z,\mathrm{carve}} = \begin{cases}
\operatorname{clip}(1.45\,y^*,\; -1.15,\; 1.15), & \mathcal{C}_{\mathrm{carve}}, \\
\operatorname{clip}(-0.75\,\psi,\; -0.60,\; 0.60), & \text{otherwise}.
\end{cases} \tag{13}
```

护盾激活帧向冻结的 Stage 1 跑酷教师输入平地干净扫描 $`\mathbf{s}_{\mathrm{flat}}`$ 与先知指令，使其仅输出干净的制动或转向动作。定义逐帧权重 $`\omega_t`$ （护盾帧 6.0×、障碍帧 4.0×、倒车/站立 1.5×、平地 1.0×），学生联合损失为：

```math
\begin{aligned}
\mathcal{L}_{\mathrm{stu}} &= \lambda_{\mathrm{ppo}} \mathcal{L}_{\mathrm{PPO}}^{\mathrm{mask}} + \lambda_{\mathrm{dag}} \mathcal{L}_{\mathrm{DAgger}}(\omega_t) + \lambda_{\mathrm{tr}} \mathcal{L}_{\mathrm{TrNet}} + \lambda_{\mathrm{aux}} \mathcal{L}_{\mathrm{PIE}} \\
&\quad + \lambda_{\mathrm{fh}} \mathcal{L}_{\mathrm{fh}} + \lambda_{\mathrm{vf}} \mathcal{L}_{\mathrm{vf}} + \lambda_{\mathrm{vs}} \mathcal{L}_{\mathrm{vs}} + \lambda_{\mathrm{bal}} \mathcal{L}_{\mathrm{bal}} + \lambda_{\mathrm{sym}} \mathcal{L}_{\mathrm{sym}}.
\end{aligned} \tag{14}
```

Stage 2A 令 $`\lambda_{\mathrm{ppo}} = 0`$ （DAgger 混合概率 $`\beta`$ 从 0.70 退火至 0.05）；Stage 2C 开启视觉循环 PPO（ $`\lambda_{\mathrm{ppo}} = 1`$ ， $`\lambda_{\mathrm{dag}} = 0.28`$ ）并迁移 Stage 1 教师特权 Critic：14 类跑酷地形保持 100% 在策略采样，仅对护盾激活帧以退火比例 $`\beta_{\mathrm{sh}}(k) = 0.35\max(0, 1 - k / (0.65 K))`$ 执行先知探索并将对应步 PPO 优势掩码置零（保留 6× 护盾 DAgger 梯度）。

---

## 5. 实验评估与消融分析 (Experiments & Analysis)

### 5.1 独立 MuJoCo Sim2Sim 实验协议

全部评测均在独立 CPU MuJoCo 物理引擎中闭环执行（500 Hz PD / 10 substeps，50 Hz 策略推理，ONNX Runtime CPU 平均单步耗时 **0.23 ms**）。默认条件为：22.5 kg 标称质量（站立裕度加测 28.5 kg）、25 Hz 含自遮挡校正双目射线深度、120–150 ms 异步 FIFO 延迟、20% 掉帧、距离相关飞点噪声、0.93× 短时里程计尺度误差，外部避障全程关闭。

### 5.2 22 场景综合跑酷物理质量审计

表 4 与图 3 给出了 [eval_parkour.py](../scripts/eval_parkour.py) 在全部 22 条独立赛道上的完整审计结果。

| 赛道名称 | 状态 | 进度 (m) | Pre-Lift (cm) | 水平踢梯 | 腹部/小腿蹭碰 (s) | 最大侧倾 | 均值 vx (m/s) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `flat_curbs` | PASS | 7.02 / 7.00 | 0.5 | 79 | 0.00 / 0.00 | 4.6° | 0.88 |
| `crawl_50cm` | PASS | 6.81 / 6.80 | 0.6 | 0 | 0.00 / 0.00 | 3.4° | 0.83 |
| `solid_stairs_18` | PASS | 6.42 / 6.40 | **12.3** | 56 | 0.00 / 0.00 | 8.3° | 0.90 |
| `solid_stairs_20` | PASS | 6.41 / 6.40 | **18.4** | 36 | 0.00 / 0.00 | 8.1° | 0.90 |
| `solid_stairs_24` | PASS | 6.40 / 6.40 | **24.9** | 33 | 0.00 / 0.00 | 15.4° | 0.88 |
| `hollow_stairs_22` | PASS | 6.25 / 6.24 | **13.6** | 29 | 0.00 / 0.06 | 13.5° | 0.81 |
| `tilted_stairs_20` | PASS | 6.40 / 6.40 | 0.8 | 83 | 0.00 / 0.60 | 20.3° | 0.70 |
| `spiral_stairs_solid` | PASS | 6.68 / 6.68 | 3.4 | 276 | 0.00 / 0.00 | 10.4° | 0.69 |
| `spiral_stairs_hollow` | PASS | 6.68 / 6.68 | 4.4 | 110 | 0.00 / 0.14 | 17.4° | 0.57 |
| `slope_up_24deg` | PASS | 8.51 / 8.50 | 3.1 | 1 | 0.00 / 0.00 | 8.3° | 0.96 |
| `slope_down_24deg` | PASS | 8.51 / 8.50 | — | 0 | 0.00 / 0.00 | 0.9° | 1.39 |
| `boulder_road` | PASS | 8.41 / 8.40 | 0.5 | 256 | 0.00 / 0.52 | 6.5° | 0.82 |
| `gravel_road` | PASS | 8.42 / 8.40 | 0.0 | 11 | 0.00 / 0.00 | 3.9° | 0.95 |
| `rodent_barrier_35` | PASS | 6.52 / 6.50 | 0.7 | 63 | 0.20 / 0.00 | 13.3° | 0.77 |
| `gap_35` | PASS | 6.82 / 6.80 | 0.8 | 27 | 0.00 / 0.00 | 4.7° | 0.86 |
| `high_platform_65` | PASS | 6.60 / 6.60 | **33.8** | 110 | 0.00 / 0.00 | 7.0° | 0.84 |
| `combo_industrial` | PASS | 11.22 / 11.20 | **29.7** | 210 | 0.42 / 0.26 | 22.9° | 0.69 |
| `balance_beam_30cm` | FAIL | 5.03 / 6.50 | 0.5 | 169 | 0.00 / 2.46 | 83.8° | 0.46 |
| `balance_beam_25cm` | FAIL | 4.32 / 6.50 | 0.5 | 122 | 0.00 / 2.34 | 81.3° | 0.44 |
| `balance_beam_20cm` | FAIL | 4.17 / 6.50 | 0.5 | 228 | 0.00 / 7.88 | 83.0° | 0.28 |
| `sand_dunes` | FAIL | 4.19 / 8.40 | 2.4 | 781 | 0.00 / 0.00 | 11.1° | 0.25 |
| `plum_blossom_piles` | FAIL | 2.23 / 6.50 | 0.7 | 2773 | 13.10 / 15.30 | 43.5° | 0.07 |

**表 4**：22 场景独立 MuJoCo 综合物理质量审计明细（总通过率 **17/22**）。18–24 cm 实心梯的触边前抬腿高度随级高单调增长（12.3 → 18.4 → 24.9 cm）。

![Fig. 3: 22 场景完成度与站立负载/护盾边界](figures/fig3_benchmark_summary.png)

**图 3**：（a）22 条独立 MuJoCo 跑酷赛道完成度与关键物理指标分布；（b）22.5 kg 空载与 28.5 kg（+6 kg 负载）站立高度、关节力矩裕度及高墙停障边界对比。

### 5.3 视觉主动性消融与多速/鲁棒性评估

表 5 与图 4(a) 对比了同一权重在正常双目深度与强制深度黑屏 + 断里程计下的爬梯表现：在 20 cm 与 24 cm 实心梯上，视觉深度使水平踢梯次数分别降低 **67.6%**（111 → 36）与 **69.7%**（119 → 36），20 cm 台阶触边前抬腿高度从全盲的 0.2 cm 提升至 15.4 cm；同时全盲模式下所有楼梯仍 100% 通关。

| 场景 | 感知模式 | 通关进度 | 首次触边前抬腿 (Pre-Lift) | 水平踢梯次数 | 踏板棱边撞击 |
| :--- | :--- | :---: | :---: | :---: | :---: |
| `solid_stairs_20` | **Vision (25 Hz, 150 ms)** | 6.41 m (PASS) | **15.4 cm** | **36** (−67.6%) | **1** |
| `solid_stairs_20` | Blind (Depth & Odom OFF) | 6.40 m (PASS) | 0.2 cm | 111 | 2 |
| `solid_stairs_24` | **Vision (25 Hz, 150 ms)** | 6.40 m (PASS) | **21.6 cm** | **36** (−69.7%) | **3** |
| `solid_stairs_24` | Blind (Depth & Odom OFF) | 6.42 m (PASS) | 18.2 cm | 119 | 3 |
| `hollow_stairs_22` | **Vision (25 Hz, 150 ms)** | 6.25 m (PASS) | 13.6 cm | **32** (−11.1%) | 15 |
| `hollow_stairs_22` | Blind (Depth & Odom OFF) | 6.25 m (PASS) | 30.6 cm | 36 | 13 |

**表 5**：视觉主动性消融实验（22.5 kg）。

![Fig. 4: 视觉消融与多速跟踪结果](figures/fig2_vision_speed_eval.png)

**图 4**：（a）20 cm / 24 cm 实心楼梯下有视觉与全盲模式的提前抬腿高度与水平踢梯消融；（b）−0.80 m/s 至 +2.00 m/s 全速域倒车与直行速度跟踪及最大航向漂移。

表 6 与表 7 汇总了 [eval_robustness.py](../scripts/eval_robustness.py)、[eval_shield.py](../scripts/eval_shield.py) 及 11 关连续一镜到底（[record_demo.py](../scripts/record_demo.py)）的全部实测结果。

| 测试模块 | 覆盖条件 | 通过率 | 关键量化指标 |
| :--- | :--- | :---: | :--- |
| 站立裕度与冻结 | 22.5 kg 空载 & 28.5 kg（+6 kg） | **2 / 2** | 高度 38.2 / 36.9 cm，膝力矩 6.64 / 9.51 N·m，限幅 0.0%，静止 $`\lVert \Delta \mathbf{h} \rVert_\infty = 0.0`$ |
| 多速直行 | 0.15, 0.25, 0.35, 0.50, 1.00, 1.50, 2.00 m/s | **7 / 7** | 实测 0.20–1.88 m/s，侧滑 $`\lvert v_y \rvert \le 0.002`$ m/s，最大偏航 0.8°–4.9° |
| 多工况倒车 | −0.20/−0.45/−0.80、曲线、斜向、全盲、18 cm 梯正常/盲倒 | **8 / 8** | 最大俯仰角 ≤ 3.4°，18 cm 楼梯倒退 1.99–2.10 m 零翻车 |
| 台阶高速转向抗侧翻 | 1.5 m/s 冲上台阶突加 ±1.2 rad/s 急转 | **PASS** | 最大侧倾角 17.4°，零侧翻 |
| 弱感知与 8.5 s 悬停矩阵 | 正常 / 断里程计 / 盲深度 / 双盲（18–22 cm 梯、24° 坡、乱石）+ 8.5 s 悬停 | **11 / 11** | 20 cm 梯与 18 cm 双盲梯悬停 `pause_dh = 0.0e+00`，恢复 100% 通关 |

**表 6**：全工况运动控制、负载裕度、弱感知盲爬与 8.5 s 悬停抗遗忘测试汇总。

| 评测场景 | 类型 | 结果 | 量化表现 |
| :--- | :--- | :---: | :--- |
| `dead_end_wall_0p85` | 1.25 m 红墙前推急停 (0.85 m/s) | **PASS** | 稳停保持 6.86 s，最小墙距 **0.93 m**，碰撞 0 次 |
| `dead_end_wall_1p40` | 1.25 m 红墙高速急停 (1.40 m/s) | **PASS** | 稳停保持 7.58 s，最小墙距 **0.79 m**，碰撞 0 次 |
| `dead_end_wall_escape` | 墙前稳停后切倒车脱困 | **PASS** | 正常刹停并倒车退离 3.94 m，碰撞 0 次 |
| `no_fp_solid_stairs_20` | 可爬 20 cm 实心楼梯零误触发 | **PASS** | 6.40 / 6.40 m 正常通过 |
| `no_fp_crawl_50cm` | 可钻 50 cm 限高通道零误触发 | **PASS** | 6.81 / 6.80 m 俯身通过 |
| `no_fp_rodent_barrier_35` | 可跨 35 cm 超薄挡板零误触发 | **PASS** | 6.52 / 6.50 m 正常跨越 |
| `pillar_center_single / slalom_3 / dynamic_ped` | 独立正中立柱与动态横穿基准 | FAIL (0/3) | 严格对称起始下出现保守迟滞或擦碰（见第 6 节） |
| **11 关连续一镜到底** (`record_demo.py`) | 9 关跑酷 + 三柱 S 弯绕障 + 1.25 m 红墙急停 | **PASS** | 全程 **64.87 m / 77.0 s**，护盾碰撞 0 次，墙前 0.93 m 稳停，最大侧倾 19.6° |

**表 7**：端到端神经网络安全护盾独立基准与 11 关连续闭环验证结果。

---

## 6. 局限性与未来工作 (Limitations & Future Work)

基于表 4 与表 7 的实测失败案例，当前版本存在两类明确局限：第一，在 20–30 cm 窄独木桥（完成度 64%–77%）与不规则梅花桩（34%）上，150 ms 异步双目延迟叠加厘米级足端定位误差仍易引发单轮踏偏侧翻，而在高阻力沙丘上推进速度衰减至 0.25 m/s 导致超时，后续拟引入面向足端的局部高分辨率视觉裁剪分支并扩大滚动阻力域随机化；第二，在 11 关连续赛道中机器人带自然航向微扰进入三柱区可零碰撞绕过全部立柱，但在独立基准中立柱严格置于 $`y = 0`$ 且初始横偏与航向均为零时存在左右对称鞍点，后续可在护盾先知中加入确定性破缺偏置并增加动态障碍训练环境。

---

## 7. 结论 (Conclusion)

本文提出了面向 16 自由度轮足四足机器人的端到端视觉跑酷与内置安全护盾框架 **AegisWheel-Parkour**。通过 80-tile MuJoCo-Warp 统一竞技场、屏蔽式 SGS、面向提前抬腿与零卡腿的物理 MDP、具备比特级静止冻结能力的 StartPieMoE 视觉学生以及特权护盾先知蒸馏，我们在 1.73M 推理参数、0.23 ms CPU 单步耗时的单一策略中协同实现了极限跑酷、弱感知盲爬、8.5 s 零遗忘悬停、全速域直行/倒车以及零误触发的高墙急停与绕柱避障。全部地形、URDF 与训练评测代码已开源。

---

## 参考文献 (References)

[1] N. Rudin, D. Hoeller, P. Reist, and M. Hutter, "Learning to Walk in Minutes Using Massively Parallel Deep Reinforcement Learning," *CoRL*, 2022.  
[2] J. Lee, J. Hwangbo, L. Wellhausen, V. Koltun, and M. Hutter, "Learning Quadrupedal Locomotion over Challenging Terrain," *Science Robotics*, vol. 5, no. 47, 2020.  
[3] M. Bjelonic, R. Grandia, O. Harley, C. Galliard, S. Zimmermann, and M. Hutter, "Whole-Body MPC and Online Gait Sequence Generation for Wheeled-Legged Robots," *IEEE/RSJ IROS*, 2021.  
[4] T. Miki, J. Lee, J. Hwangbo, L. Wellhausen, V. Koltun, and M. Hutter, "Learning Robust Perceptive Locomotion for Quadrupedal Robots in the Wild," *Science Robotics*, vol. 7, no. 62, 2022.  
[5] Z. Zhuang, Z. Fu, J. Wang, C. Atkeson, S. Schwertfeger, C. Finn, and H. Zhao, "Robot Parkour Learning," *CoRL*, 2023.  
[6] X. Cheng, K. Shi, A. Agarwal, and D. Pathak, "Extreme Parkour with Legged Robots," *IEEE ICRA*, 2024.  
[7] R. Luo et al., "PIE: Parkour with Implicit-Explicit Learning Framework for Legged Robots," *IEEE RA-L*, 2024.  
[8] START: Internal 2D Neural Terrain Reconstruction for Perceptive Legged Locomotion, *arXiv:2512.13153*, 2025.  
[9] AME-2: Spatial Cross-Attention for Multi-Legged Perceptive Locomotion, *IEEE T-RO*, 2026.  
[10] E. Todorov, T. Erez, and Y. Tassa, "MuJoCo: A Physics Engine for Model-Based Control," *IROS*, 2012; Google DeepMind, *MuJoCo-Warp*, https://github.com/google-deepmind/mujoco_warp.  
[11] Terrain-Grounded Imagination and Success-Guided Curriculum Sampling (TGI/SGS), 2025.  
[12] J. Schulman et al., "Proximal Policy Optimization Algorithms," *arXiv:1707.06347*, 2017; S. Ross, G. Gordon, and D. Bagnell, "A Reduction of Imitation Learning and Structured Prediction to No-Regret Online Learning (DAgger)," *AISTATS*, 2011.  
[13] R. Liu et al., "An Intriguing Failing of Convolutional Neural Networks and the CoordConv Solution," *NeurIPS*, 2018; E. Perez et al., "FiLM: Visual Reasoning with a General Conditioning Layer," *AAAI*, 2018.

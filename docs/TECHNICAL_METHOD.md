# AegisWheel-Parkour：面向轮足四足机器人的端到端视觉跑酷与内置神经网络安全护盾

**AegisWheel-Parkour: End-to-End Visual Parkour and Embedded Neural Safety Shielding for Wheeled-Legged Quadrupeds via Pure-GRU Memory**

*Author: pengcheng (`cocupch@gmail.com`) · Technical Report (2026)*  
*代码仓库与完整复现脚本见 [README.md](../README.md)，IEEE 双栏排版 PDF 论文版见 [AegisWheel_Parkour_Technical_Report.pdf](AegisWheel_Parkour_Technical_Report.pdf)。*

---

## 摘要 (Abstract)

轮足四足机器人在平地与缓坡上具有高速轮式机动优势，但在面向室外与工业复杂环境的连续视觉跑酷中，仍面临四类长期难以协同解决的瓶颈：（1）依赖显式 2.5D 局部高程图的方法在双目视差噪声、动态掉帧与里程计漂移下极易产生空洞与累积畸变；（2）循环策略在障碍前长时间停顿等待时会因隐藏状态漂移而发生“地形遗忘”；（3）视觉策略容易退化为“先磕碰再盲抬”的本体反射模式，在镂空楼梯、超薄挡板与高台上频繁踢梯或卡腿；（4）当引入外部局部避障模块拦停高墙或立柱时，极易对可攀爬障碍（楼梯、钻洞、挡鼠板）产生误触发。

针对上述问题，本文提出 **AegisWheel-Parkour**——一种基于 `mujoco_warp` GPU 并行物理仿真、完全不依赖局部高程图与外部避障规划器的端到端视觉跑酷与内置神经网络安全护盾框架。首先，我们构建了包含 **16 类程序化地形 × 5 个难度等级（80 个 tile）** 的统一多地形竞技场与 3 cm 多层 3D 高度场/不可跨越距离场，并在 Stage 1 设计了融合速度无关触边前间隙惩罚、水平踢梯力约束、26 球体解析非足端 3D 间隙与抗踏空保护的 MDP，通过屏蔽护盾地形权重的自适应课程采样（SGS）训练出 14 类跑酷特权教师策略。其次，在 Stage 2 提出 **StartPieMoE** 视觉学生网络：结合 CoordConv 与重力投影 FiLM 调制的深度编码器、支持静止比特级零漂移冻结（$\|\Delta \mathbf{h}\|_\infty = 0$）的 **Motion-Gated Pure-GRU**、粗到细双层地形重建与四腿空间交叉注意力（TrNet + LegAttn）、显式状态头（PIE）及 4 专家软路由残差头（Soft-MoE），并通过形式化视觉辅助监督防止视觉通路退化。最后，针对短视野教师与宽视场视觉学生在不可跨越障碍上的可观测性差异，提出**特权几何护盾先知（Privileged Shield Oracle）蒸馏**与 Stage 2C **护盾专属退火探索（Shield-Only Oracle Rollout）**，在保护跑酷表现的前提下将高墙急停与轮式偏航绕柱端到端内化进单一神经网络（推理参数量 1.73M，CPU 单步耗时 0.23 ms）。

在独立 CPU MuJoCo Sim2Sim（500 Hz PD、25 Hz / 150 ms 异步双目射线、20% 掉帧、0.93× 里程计漂移）上的系统评测表明：单一策略通过 17/22 综合跑酷场景（含 24 cm 实心梯、22 cm 镂空梯、50 cm 限高钻洞、35 cm 薄挡板与深沟、65 cm 凹凸高台与 11.2 m 工业复合赛道），在 20 cm 实心梯上实现 **15.4 cm vs. 0.2 cm** 的视觉主动提前抬腿并将水平踢梯次数从 111 次降至 36 次；在 11/11 全盲/断里程计/8.5 s 悬停矩阵、7/7 多速直行（$0.15\text{–}2.00\text{ m/s}$）与 8/8 倒车测试中全部通过；在 11 关 64.9 m 连续无剪辑测试中零碰撞完成三柱绕障并在 1.25 m 红墙前 0.93 m 稳停。

**关键词**：轮足四足机器人、视觉跑酷、强化学习、MuJoCo-Warp、Pure-GRU 记忆冻结、端到端安全护盾

---

## 1. 引言 (Introduction)

四足机器人在非结构化地形中的运动控制近年来取得了长足进展 [1, 2]，而轮足混合构型（每条腿配备 3 个腿部关节与 1 个驱动轮）进一步结合了轮式巡航的高能效、低冲击与腿式越障的高通过性 [3]。然而，要让一台中型 16 自由度轮足机器人在同一套控制策略下同时胜任高速平地巡航、连续极限越障与自主安全避障，在感知表征、奖励构造与多模态训练三个层面上仍存在尖锐的工程与算法矛盾：

1. **显式高程图的脆弱性与短时里程计矛盾**：传统感知运动控制常将深度点云融合到以机身为中心的 2.5D 局部高程图中 [4]。但在真实前视双目相机（25 Hz、120–150 ms 异步延迟、1.5 m 以上显著视差噪声与飞点）与存在尺度误差和长时漂移的里程计输入下，高程图会出现严重的重影、空洞与高度漂移；一旦里程计短时断流或处于大俯仰角爬梯状态，显式建图质量迅速劣化。
2. **静止停驻下的“地形遗忘”问题**：当机器人行至楼梯或深沟前收到停车指令停驻数秒后重新起步时，标准循环网络（GRU/LSTM）在静止期间仍持续迭代隐藏状态 $\mathbf{h}_t$。此时前视相机无法看到机器人脚下与腹部的已越过几何，持续更新的隐状态会冲刷掉先前记忆，导致再次起步时后腿踩空或磕梯。
3. **视觉通路退化与“先磕再抬”局部最优**：在存在本体状态（IMU、关节位置与速度）的端到端视觉强化学习中，策略极易在训练初期依赖本体碰撞反馈学会“先撞上台阶立面、再借碰撞反弹抬腿”的盲爬局部最优。这种策略虽然在普通实心台阶上也能勉强通过，但在 22 cm 镂空楼梯（仅 4 cm 厚悬空踏板）和 3 cm 超薄挡鼠板上会频繁挂腿、磕膝甚至前翻。
4. **可攀爬障碍与不可跨越障碍的安全边界冲突**：实际运行中需要机器人对 1.2 m 高墙和立柱实现急停或绕行，但外部经典局部规划器在面对 35 cm 垂直挡板、50 cm 低矮限高顶棚或 24 cm 高楼梯时，极易将可通行地形误判为不可逾越墙体并强行拦停。另一方面，直接用窄视野特权教师在墙体和立柱上做 PPO 又难以区分宽立柱与死胡同高墙。

为系统性地解决上述四个挑战，本文提出了 **AegisWheel-Parkour** 框架，主要贡献归纳如下：

1. **统一 80-Tile MuJoCo-Warp 多地形竞技场与多层 3D 解析场**：完全采用解析 box/cylinder 基元在单个 MuJoCo-Warp 环境中构建 16 类地形 × 5 个难度等级，并同步栅格化 3 cm 分辨率的多层 3D 高度场（区分表面、镂空底面、顶棚净空、稀疏支撑势场与不可跨越欧氏距离场），消除 PhysX 与 MuJoCo 之间的跨物理引擎 Sim2Sim 落差。
2. **面向提前抬腿与零卡腿的可微 MDP 与屏蔽式 SGS 课程**：提出速度无关的触边前净空不足惩罚、机体系航向水平踢梯力惩罚（`feet_stumble`）、26 球体解析非足端 3D 间隙约束与严格门控的抗踏空保护；同时在 Stage 1 通过零权重屏蔽护盾地形，避免短视野特权教师被不可跨越墙面干扰。
3. **不依赖高程图的 StartPieMoE 视觉学生与比特级静止冻结 Pure-GRU**：构建 5 输入静态接口的 Pure-GRU 视觉策略，提出基于本体运动门控的隐藏状态冻结机制（静止时 $\|\Delta \mathbf{h}\|_\infty = 0$）、重力对齐的 CoordConv-FiLM 深度编码器、TrNet + 四腿空间交叉注意力 + 4 专家 Soft-MoE 残差头，以及强制梯度直达深度 CNN 的形式化视觉辅助监督头。
4. **基于特权护盾先知的端到端神经网络安全护盾**：提出对 14 类跑酷地形严格恒等、对不可跨越墙/柱执行平滑刹停与轮式偏航绕柱的 `Privileged Shield Oracle`，结合 Stage 2C 的退火护盾专属探索（Shield-Only Oracle Rollout），在单网络内统一实现极限跑酷、弱感知盲爬、高墙急停与自主绕柱。

---

## 2. 相关工作 (Related Work)

**感知足式与轮足跑酷控制**。早期基于强化学习的感知四足运动控制多依赖高度图扫描或特权教师-学生蒸馏 [1, 4]。Parkour [5] 与 Extreme Parkour [6] 展示了仅靠前视深度图像跨越间隙、攀爬高台与钻越低矮障碍的能力；PIE [7] 进一步通过显式速度与地形估计器联合隐式记忆提升泛化性。在轮足四足领域，ANYmal-on-Wheels [3] 验证了轮腿混合构型在复杂地形中的速度-越障折中优势，但多数开源方案仍局限于纯平地/缓坡或独立分离的避障模块。与上述工作不同，本文面向 16-DOF 轮足机器人，在同一网络中同时覆盖实心/镂空/螺旋楼梯、50 cm 钻洞、3 cm 薄挡板、65 cm 高台、多速直行/倒车以及端到端高墙/立柱避障。

**无高程图循环记忆与显式地形重建**。为克服显式高程图在室外漂移与缺帧下的脆弱性，近期工作如 START [8] 探索在网络内部直接从深度流重建局部 2D 地形表征（TR-Net），而 AME-2 [9] 通过足端空间交叉注意力建立局部地形与各腿动作的细粒度对应。我们借鉴并轻量化了这一思想，将其嵌入 5 输入 Pure-GRU 框架，并额外引入 **Motion-Gated GRU 静止冻结**以彻底消除障碍前长时间悬停引起的隐藏状态漂移，同时借助 20 维足端前瞻监督与纯视觉前向重建头维持深度特征对台阶边缘的高灵敏度。

**GPU 并行 MuJoCo 仿真与自适应课程**。传统大规模足式 RL 依赖 PhysX/Isaac 引擎训练并在 MuJoCo 中做 Sim2Sim 验证，往往面临接触求解器与摩擦锥差异。`mujoco_warp` [10] 将 MuJoCo 物理与光线追踪深度渲染原生迁移至 GPU Warp 内核，使训练与独立 MuJoCo 评测共享同一套 MJCF 接触物理。结合 Success-Guided Sampling（SGS）[11] 按各（地形、难度）单元的历史成功率动态分配采样预算，可显著加速长尾高难地形收敛。

**安全运动控制与端到端避障**。现有机器狗避障通常采用外挂 2D 代价地图或局部轨迹采样器（如 DWA/MPC）过滤速度指令，但规则阈值在立体工业场景中难以准确区分 35 cm 可跨挡板、50 cm 可钻顶棚与 1.2 m 不可越墙体。本文通过端到端特权护盾先知蒸馏与 Stage 2C 护盾专属探索，将不可跨越边界判断直接内化进视觉神经网络内部，实现对可攀爬障碍的零误触发。

---

## 3. 问题形式化与系统建模 (Problem Formulation & System Setup)

我们将轮足视觉跑酷与安全避障建模为离散时间部分可观测马尔可夫决策过程（POMDP）$\mathcal{M} = (\mathcal{S}, \mathcal{O}, \mathcal{A}, \mathcal{P}, R, \gamma)$，控制周期 $\Delta t = 0.02\text{ s}$（50 Hz），折扣因子 $\gamma = 0.99$。

### 3.1 参考机器人模型（AegisW-16）与执行器动力学

开源参考模型 `AegisW-16`（[aegisw16.urdf](../assets/urdf/aegisw16.urdf)）为 16 自由度轮足四足构型，总标称质量 $m = 22.5\text{ kg}$，车轮半径 $r_w = 0.080\text{ m}$，标称站立高度 $h_0 = 0.365\text{ m}$。16 个关节按 `FR, FL, RR, RL` 顺序交错排列为 `[hip, thigh, calf, wheel]`：

- **12 个腿部位置控关节**（索引 $\mathcal{I}_{\text{leg}} = \{0,1,2,4,5,6,8,9,10,12,13,14\}$）：策略输出缩放后叠加标称站立角 $\mathbf{q}_{\text{nom}} = [0.0,\; 0.8,\; -1.5] \times 4$ 并经硬件位置保护限幅：
  $$\mathbf{q}_{\text{des}} = \operatorname{clip}\!\left(\mathbf{q}_{\text{nom}} + 0.25\,\mathbf{a}_{\text{leg}},\; \mathbf{q}_{\text{lo}},\; \mathbf{q}_{\text{hi}}\right), \quad \boldsymbol{\tau}_{\text{leg}} = \operatorname{clip}\!\left(K_p(\mathbf{q}_{\text{des}} - \mathbf{q}_{\text{leg}}) - K_d \dot{\mathbf{q}}_{\text{leg}},\; -75,\; +75\right)\text{ N}\cdot\text{m} \tag{1}$$
  其中 $K_p = 40.0\text{ N}\cdot\text{m/rad}$、$K_d = 1.0\text{ N}\cdot\text{m}\cdot\text{s/rad}$，硬件限幅 $\mathbf{q}_{\text{lo}} = (-0.50, -2.00, -2.72)\text{ rad}$，$\mathbf{q}_{\text{hi}} = (0.50, 3.50, -0.70)\text{ rad}$。
- **4 个轮部速度控关节**（索引 $\mathcal{I}_{\text{wheel}} = \{3,7,11,15\}$）：
  $$\dot{\mathbf{q}}_{\text{des}} = 10.0\,\mathbf{a}_{\text{wheel}}, \quad \boldsymbol{\tau}_{\text{wheel}} = \operatorname{clip}\!\left(K_{d,w}(\dot{\mathbf{q}}_{\text{des}} - \dot{\mathbf{q}}_{\text{wheel}}),\; -11,\; +11\right)\text{ N}\cdot\text{m} \tag{2}$$
  其中 $K_{d,w} = 0.5\text{ N}\cdot\text{m}\cdot\text{s/rad}$。训练期物理子步为 200 Hz（4 substeps），独立 MuJoCo Sim2Sim 验证采用 500 Hz（10 substeps）。

### 3.2 五输入 Pure-GRU 观测空间与异步感知管道

为彻底摆脱局部高程图，视觉学生仅接收表 1 所示的 5 个固定维度张量。校正前视双目相机安装在 `base_link` 前上方 $\mathbf{p}_{bc} = (0.302, 0.046, 0.028)\text{ m}$（水平视场角 $100.7^\circ$、垂直视场角 $84.7^\circ$，基线 $0.100\text{ m}$）。原始深度图经 3×3 边缘保持中值偏差去飞点滤波（跳变阈值 $0.18\text{ m}$）并缩放至 $48 \times 64$，再线性归一化至 $[0, 1]$（对应 $[0.15, 3.00]\text{ m}$）；当深度掉帧或黑屏时统一填充为 `1.0`。

| 输入张量 | 维度与类型 | 物理含义与预处理规范 | 缺失/退化处理 |
| :--- | :--- | :--- | :--- |
| `depth` | `(1, 1, 48, 64)` FP32 | 25 Hz 异步校正双目深度（含 120–150 ms FIFO 延迟、3×3 去飞点、$[0.15, 3.00]\text{ m} \to [0,1]$） | 掉帧保持上一帧；全盲置 `1.0` |
| `odom_delta` | `(1, 4)` FP32 | 机体系 20 ms 短时帧间位姿增量 $[\Delta x_b, \Delta y_b, \Delta z, \Delta \psi]$，硬限幅至 $[\pm 0.10, \pm 0.10, \pm 0.06, \pm 0.15]$ | 断流或超时置 $\mathbf{0}$ |
| `prop` | `(1, 50)` FP32 | 本体状态 $[\boldsymbol{\omega}_b(3),\; \mathbf{g}_b(3),\; \mathbf{q}_{\text{leg}}-\mathbf{q}_{\text{nom}}(12),\; \dot{\mathbf{q}}(16),\; \mathbf{a}_{t-1}(16)]$ | 始终可用（50 Hz） |
| `cmd_gate` | `(1, 4)` FP32 | 有效速度指令 $[v_x^*, v_y^*, \omega_z^*]$ 与本体运动门控标量 $g_t \in [0, 1]$ | 开机前 5 步 $g_t = 1$ |
| `h_in` | `(1, 256)` FP32 | 上一时刻 GRU 隐状态 $\mathbf{h}_{t-1}$；输出动作 $\mathbf{a}_t \in [-6,6]^{16}$ 与 $\mathbf{h}_t$ | 静止时严格 $\mathbf{h}_t = \mathbf{h}_{t-1}$ |

**表 1**：视觉学生策略的 5 输入 Pure-GRU 观测接口规范。仅使用短时帧间增量 `odom_delta` 而非绝对里程计位姿，可从结构上免疫长距离里程计累积漂移。

---

## 4. 方法 (Methodology)

如图 1 所示，AegisWheel-Parkour 采用两阶段非对称教师-学生架构（Stage 1 特权教师 PPO + Stage 2A 视觉蒸馏与护盾先知 + Stage 2C 视觉循环 PPO 精调）。

![Fig. 1: AegisWheel-Parkour 系统整体架构图](figures/fig1_architecture.png)

**图 1**：AegisWheel-Parkour 两阶段训练与推理架构。Stage 1 在 80-tile 竞技场的 14 类跑酷地形上训练特权教师与 304 维非对称 Critic；Stage 2 在全部 16 类地形上利用原生 GPU 双目深度、特权护盾先知与形式化视觉监督训练 1.73M 推理参数的 `StartPieMoE` 视觉学生，并在 Stage 2C 迁移教师 Critic 进行视觉循环 PPO 精调。

### 4.1 统一 80-Tile 多地形竞技场、多层 3D 高度场与屏蔽式 SGS 课程

所有训练都在单个 `mujoco_warp` GPU 竞技场（[arena.py](../aegiswheel/mjwarp_tgi/arena.py)）中并行执行，包含 **16 类地形 × 5 个难度等级 = 80 个 tile**（单 tile 尺寸 $12.0\text{ m} \times 4.6\text{ m}$，总计 709 个 MuJoCo 几何体）。在构建 MJCF 碰撞体的同时，解析栅格化器以 $3\text{ cm}$ 分辨率生成 $2401 \times 3121$ 多层 3D 地形场 `HeightMap3D`（[field_3d.py](../aegiswheel/mjwarp_tgi/field_3d.py)）：
- **多层表面场**：`floor_z`（脚下承托面）、`top_z`、`under_z` 与 `hidden_z`，用于精确区分实心台阶与 4 cm 悬空镂空踏板下方的空腔；
- **顶棚净空场**：`ceil_under_z` 与 `ceil_top_z`，提供 50 cm 限高钻洞的头部垂向间隙；
- **稀疏支撑势场** `support_field`：对独木桥与梅花桩的落脚安全区做高斯平滑（窗口 $0.45\text{ m}$，$\sigma = 0.075\text{ m}$）；
- **不可跨越欧氏距离场** `imp_dist`：仅对 `dead_end_wall`（0.85–1.25 m 全宽墙面）和 `avoid_pillars`（0.95–1.30 m 单/双/三柱）通过 `distance_transform_edt` 计算精确二维欧氏距离，在其余 14 类跑酷地形上恒为 $3.0\text{ m}$（零干扰）。

**屏蔽式自适应课程采样（Masked SGS）**。对每个单元 $k \in \{1,\dots,80\}$ 维护窗口为 24 回合的成功率均值 $\bar{s}_k$。前驱难度解锁系数为 $u_k = \operatorname{clip}(\bar{s}_{\text{prev}(k)} / (0.65\,s^*), 0.02, 1)$（$s^* = 0.80$），前沿需求权重 $w_k = u_k \cdot (\max(s^* - \bar{s}_k, 0.04) + 0.25(1 - \bar{s}_k)) + 0.015$。为防止 Stage 1 短视野教师被不可跨越墙体/立柱污染，引入激活指示函数 $I_g = \mathbb{I}(\pi_g > 0)$ 对组间余量重分配实施严格屏蔽：
$$p_g = (\pi_g - \delta_g) + \left(\sum_{j=1}^{16}\delta_j\right) \frac{I_g \max(1 - \bar{s}_g, 0.05)}{\sum_{j=1}^{16} I_j \max(1 - \bar{s}_j, 0.05)}, \quad \delta_g = 0.45\,\pi_g \operatorname{clip}\!\left(\frac{\bar{s}_g}{s^*}, 0, 1\right) \tag{3}$$
其中 Stage 1 设 `include_shield_priors=False`（使 `dead_end_wall` 与 `avoid_pillars` 满足 $\pi_g = I_g = 0$，采样概率严格为 $0.0$），Stage 2 设 `include_shield_priors=True`（16 类地形全激活，护盾地形占比约 $20.2\%$）。

### 4.2 Stage 1：防磕梯、抗踏空与 3D 非足端间隙 MDP

特权教师策略 `TeacherPolicy`（289,424 参数）接收 54 维本体/指令与 182 维特权扫描（77 点地面高程 + 77 点顶棚净空 + 4 轮各 5 点足周高程 + 8 维垂向间隙与边缘风险）；非对称 Critic（289,281 参数）接收 304 维特权特征（含真实质心速度、4 轮接触、13 刚体接触力与 8 维域随机化物理参数 $\boldsymbol{\xi}$）。

针对轮足在楼梯、镂空踏板和薄挡板上的核心失效模式，MDP（[mdp.py](../aegiswheel/mjwarp_tgi/mdp.py)）设计了如下关键物理奖励项：

1. **真实水平踢梯力惩罚（`feet_stumble`）**：将 4 只车轮的世界接触力 $\mathbf{F}_i^w$ 旋转至机身航向系 $\mathbf{F}_i^h$，仅当反向水平撞击力 $f_i^{\text{opp}} = \max(0, -s_{\text{dir}} F_{i,x}^h)$ 超过 $24\text{ N}$ 且满足水平/垂向比值门控时施加惩罚：
   $$r_{\text{kick}} = \mathbb{I}_{\text{move}} \sum_{i=1}^{4} \min\!\left(\frac{\max(0, f_i^{\text{opp}} - 24)}{70},\; 1.5\right) \cdot \sigma\!\left(\frac{f_i^{\text{opp}} - 0.95\max(0, F_{i,z}^h) - 10}{6}\right) \tag{4}$$
   其中 $s_{\text{dir}} \in \{+1, -1\}$ 为前进/倒车符号。该项直接抑制车轮盲目顶撞路沿、楼梯立面与 3 cm 薄挡板。

2. **速度无关触边前净空不足惩罚（`r_riser_scrape`）**：仅惩罚撞击力容易使策略通过降速逃避惩罚。我们在每只轮子前方近邻（$+3\text{–}18\text{ cm}$）检测陡峭垂向跳变 $J_i^{\text{cls}}$，定义高度欠缺 $d_i = \max(0, h_i^{\text{cls}} + 0.040 - z_i^{\text{foot}})\cdot \sigma((J_i^{\text{cls}} - 0.048)/0.010)$，并对前后两对车轮分别取光滑最小值：
   $$r_{\text{riser}} = \mathbb{I}_{\text{move}} \left[ \sum_{i=1}^{4}(1 - c_i)\,d_i\,\max(0, s_{\text{dir}} v_{i,x}^h) + 0.85\left(\operatorname{smin}(d_{\text{FR}}, d_{\text{FL}}) + 0.7\,\operatorname{smin}(d_{\text{RR}}, d_{\text{RL}})\right) \right] \tag{5}$$
   其中 $\operatorname{smin}(a,b) = \frac{1}{2}(a+b) - \frac{1}{2}\sqrt{(a-b)^2 + 4\times 10^{-4}}$。由于 $\operatorname{smin}$ 项**完全与速度无关**，机器人即使刹停在台阶前也无法降低惩罚，唯一的最优解是在接触立面前率先抬起至少一只前轮（及随后的后轮）。

3. **前伸门控交替提前抬腿（`r_prelift`）与双轮同抬抑制**：检测到前方 $+3\text{–}40\text{ cm}$ 存在垂向台阶跳变 $J_i^{\text{ahead}} > 0.048\text{ m}$ 时，要求车轮在保持合理前伸位姿（前轮 $x_b \ge 0.19\text{ m}$，防止向腹下缩腿）的条件下抬升至目标高度 $\operatorname{clip}(J_i^{\text{ahead}} + 0.060, 0.10, 0.40)\text{ m}$，并用光滑最大值分别激励前后对单腿交替抬升（后腿赋予 $1.35\times$ 权重以防止镂空梯后腿挂梯）：
   $$r_{\text{prelift}} = \mathbb{I}_{\text{move}}\,(1-\mathbb{I}_{\text{imp}})\,g_{\text{fwd}}\,(1 + 0.4\,\mathbb{I}_{\text{bar}})\cdot 0.85\left(\operatorname{smax}(p_{\text{FR}}, p_{\text{FL}}) + 1.35\,\operatorname{smax}(p_{\text{RR}}, p_{\text{RL}})\right) \tag{6}$$
   同时附加 $r_{\text{double\_air}} = (a_{\text{FR}} a_{\text{FL}} + a_{\text{RR}} a_{\text{RL}})(1 - \mathbb{I}_{\text{ov}})(1 - 0.55\,\mathbb{I}_{\text{wall}})$ 禁止楼梯上双前轮或双后轮同时离地跃起。

4. **26 球体解析 3D 非足端间隙与接触力惩罚**：在 [kinematics.py](../aegiswheel/mjwarp_tgi/kinematics.py) 中维护 26 个覆盖机身额头、后顶、前鼻、腹部及四条腿大腿/小腿的碰撞球，实时计算与 3D 高度场及顶棚的最近距离 $\text{clr}_j$：
   $$r_{\text{nf\_clr}} = \sum_{j=1}^{26} w_j \operatorname{clip}\!\left(\frac{m_j - \text{clr}_j}{m_j},\; 0,\; 1.5\right), \quad r_{\text{nf\_f}} = \sum_{b \in \mathcal{B}_{\text{nf}}} \min\!\left(\frac{\max(0, \|\mathbf{F}_b^w\| - 15)}{80},\; 2.0\right) \tag{7}$$

5. **抗踏空保护（`r_gap_droop` + `r_desc_ctrl`）**：
   - 深沟持轮：当某轮正下方高程 $h_i^{\text{fc}} < -0.20\text{ m}$ 时，对轮底跌破 $+0.04\text{ m}$ 施加 $-120\max(0, 0.04 - z_i^{\text{foot}})^2 - 12\max(0, 0.02 - z_i^{\text{foot}})$ 的强约束，消除跨 35 cm 深沟时的轮子下垂挂坑；
   - 纯下楼控速：严格限定在前方整体下降超过 $8\text{ cm}$ 且前方无上行跳变（$\max_i J_i^{\text{ahead}} < 0.04\text{ m}$）、非薄挡板、非深沟的纯下行台阶上生效：
     $$r_{\text{desc}} = \mathbb{I}_{\text{true\_desc}}\,\mathbb{I}_{\text{fwd}}\left(-5\,\max(0, v_{b,x} - 0.68)^2 - 10\,\max(0, -0.55 - v_z)^2\right) \tag{8}$$
   避免对镂空楼梯与薄挡板的上行抬腿动作产生任何误抑制。

6. **左右镜像等变正则**：在 PPO 更新与 RunningNorm 统计中同步注入精确左右镜像状态-动作对 $(\mathcal{T}_{\text{mir}}(\mathbf{o}), \mathcal{T}_{\text{mir}}(\mathbf{a}))$，以权重 $\lambda_{\text{sym}} = 0.60$ 约束 $\mu(\mathcal{T}_{\text{mir}}(\mathbf{o})) \approx \mathcal{T}_{\text{mir}}(\mu(\mathbf{o}))$，保证平地直行零偏航、站立左右力矩对称且保留楼梯交替步态相位。

| 奖励项 | 权重 | 核心作用 | 奖励项 | 权重 | 核心作用 |
| :--- | ---: | :--- | :--- | ---: | :--- |
| `w_alive` | $+10.0$ | 存活基线 | `w_nonfoot_clr` | $-12.0$ | 26 球体 3D 非足端间隙 |
| `w_vel` | $+20.0$ | 全地形多速前向/倒车跟踪 | `w_nonfoot_f` | $-12.5$ | 13 刚体非足端接触力 |
| `w_yaw` | $+3.2$ | 航向保持与转向跟踪 | `w_self` | $-9.0$ | 腿间自碰撞间隙 ($2.5\text{ cm}$) |
| `w_stand` | $+11.0$ | 原地稳停驻车 | `w_support` | $-30.0$ | 独木桥/梅花桩支撑势场 |
| `w_prelift` | $+6.0$ | 前伸门控交替提前抬腿 | `w_height` | $-12.0$ | 分场景目标机身高度 |
| `w_step_obs` | $+1.8$ | 障碍对角交替跨步 | `w_abad` | $-38.0$ | 四腿展收角笔直约束 |
| `w_climb_vz` | $+1.6$ | 仅 $>36\text{ cm}$ 高台攀升 | `w_stance_y / x` | $-35 / -20$ | 轮距与轴距对称调平 |
| `w_kick` | $-4.8$ | 水平踢梯力 (`feet_stumble`) | `w_roll / pitch` | $-22 / -14$ | 侧倾锁定与地形俯仰跟踪 |
| `w_riser_scrape` | $-4.0$ | 速度无关触边前间隙 | `w_posture` | $-5.5$ | 接触门控姿态回归 |
| `w_flat_contact` | $-5.5$ | 平地/斜坡四轮贴地滚动 | `w_qlim` | $-25.0$ | 软关节限位保护 |
| `w_double_air` | $-3.2$ | 禁止双前/双后轮同抬 | `w_rate / qd / pwr` | $-0.28 / -0.018 / -0.0016$ | 动作平滑与功耗约束 |
| `w_feetedge` | $-7.0$ | 台阶/深沟落脚边缘安全 | `w_term` | $-35.0$ | 翻车/坠坑终止惩罚 |

**表 2**：`ParkourRewardCfg` 全部核心奖励项与权重配置（乘以步长 $\Delta t = 0.02\text{ s}$）。

| 域随机化参数 | 采样区间 / 分布 | 域随机化参数 | 采样区间 / 分布 |
| :--- | :--- | :--- | :--- |
| 机身附加质量 $\Delta m$ | $[-2.5, +12.0]\text{ kg}$（覆盖 $20.0\text{–}34.5\text{ kg}$） | 动作通信延迟 | $50\%$ 回合注入 1 步（20 ms）延迟 |
| 质心三维偏移 $\Delta \mathbf{c}$ | $[-0.035, +0.035]^3\text{ m}$ | 随机外力冲击 | 每 $3.5\text{–}6.5\text{ s}$ 注入 $\Delta v_{xy}\!\in\![\pm 0.45],\,\Delta \omega\!\in\![\pm 0.55]$ |
| 关节 PD 增益缩放 | $K_p, K_d \sim \mathcal{U}(0.85, 1.15)$ | 异步深度延迟与掉帧 | 25 Hz、FIFO 2–4 步延迟 + $20\%$ 随机掉帧 |
| 初始姿态扰动 | roll/pitch $\pm 0.12\text{ rad}$, yaw $\pm 0.35\text{ rad}$ | 短时里程计尺度误差 | $xy \in [0.88, 1.06]$, yaw $\in [0.95, 1.12]$ |

**表 3**：训练期动力学与感知域随机化范围。

### 4.3 Stage 2：StartPieMoE 视觉学生架构

视觉学生 `StudentActorCritic`（[networks.py](../aegiswheel/rl/networks.py)，训练总参数 2,505,676，剥离训练期辅助头后**推理参数 1,732,481**，CPU 单步推理耗时仅 **0.23 ms**）包含五个协同模块：

1. **CoordConv + 重力投影 FiLM 深度编码器（`DepthCNNEncoder`）**：将静态归一化像素坐标 $(u, v)$ 拼接至深度图构成 3 通道输入，经 4 层步长卷积（通道 `[24, 48, 64, 64]`）得到 $64 \times 3 \times 4$ 空间特征图 $\mathbf{F}$。由归一化重力投影 $\hat{\mathbf{g}}_b \in \mathbb{R}^3$ 经两层 MLP 生成仿射调制系数 $(\boldsymbol{\gamma}, \boldsymbol{\beta}) \in \mathbb{R}^{2\times 64}$：
   $$\tilde{\mathbf{F}} = (1 + \boldsymbol{\gamma}) \odot \mathbf{F} + \boldsymbol{\beta}, \quad \mathbf{z}_{\text{vis}} = \text{ELU}(\mathbf{W}_o \operatorname{vec}(\tilde{\mathbf{F}}) + \mathbf{b}_o) \in \mathbb{R}^{128} \tag{9}$$
   使 CNN 在大俯仰角爬梯和钻洞时能够感知重力对齐的三维障碍几何。

2. **本体运动门控 GRU（Motion-Gated Pure-GRU，零地形遗忘）**：将 $[\mathbf{z}_{\text{vis}}(128),\, \hat{\mathbf{o}}_{\text{prop}}(50),\, \Delta \mathbf{o}_t(4)]$ 经融合层映射至 256 维后输入单层 GRU 得到候选隐状态 $\tilde{\mathbf{h}}_{t+1}$，再由仅依赖本体状态与指令的门控标量 $g_t \in [0, 1]$ 更新：
   $$\mathbf{h}_{t+1} = \mathbf{h}_t + g_t \cdot (\tilde{\mathbf{h}}_{t+1} - \mathbf{h}_t), \quad g_t = \begin{cases} 1, & \|\mathbf{c}_{\text{eff}}\|_w \ge 0.04 \;\lor\; t < 5 \\ \operatorname{clip}\!\left(\dfrac{m_t - 0.055}{0.150 - 0.055},\; 0,\; 1\right), & \text{otherwise} \end{cases} \tag{10}$$
   其中本体运动幅值 $m_t = \sqrt{v_w^2 + (0.30\|\boldsymbol{\omega}_b\|)^2 + (0.06\|\dot{\mathbf{q}}_{\text{leg}}\|_\infty)^2}$。开机前 5 步（0.10 s）强制 $g_t = 1$ 完成冷启动场景摄入；静止停驻时实机静噪（$\sim 0.003$）远低于死区阈值 $0.055$，故 $g_t \equiv 0$，保证**数值比特级零漂移冻结**（$\|\mathbf{h}_{t+1} - \mathbf{h}_t\|_\infty = 0$）；若静止时受外力推动超过死区，GRU 则平滑唤醒恢复平衡。

3. **TrNet 内部地形重建与四腿空间交叉注意力**：`TRNetTerrainReconstructor` 从 $[\mathbf{h}_t, \mathbf{z}_{\text{vis}}]$ 先经粗预测 MLP 生成 $2 \times 11 \times 7$ 局部地面/顶棚双层网格 $\hat{\mathbf{M}}_{\text{coarse}}$，再拼入归一化坐标 $(x, y)$ 经 2D 残差卷积细化为 $\hat{\mathbf{M}}_{\text{ref}}$（Stage 2A 早期以 AdaSmpl 概率 $0.70 \to 0$ 混入真值网格，加速注意力收敛）。`FourLegSpatialCrossAttention` 将细化网格投影为 77 个空间 Key/Value 令牌，以 4 条腿各自独立的 Query 从 $[\mathbf{h}_t, \hat{\mathbf{o}}_{\text{prop}}, \mathbf{c}_{\text{eff}}]$ 聚合 128 维足端上下文 $\mathbf{z}_{\text{leg}}$。

4. **PIE 显式物理头与 4 专家 Soft-MoE 残差动作头**：`aux_head` 显式估计 185 维零延迟物理状态 $[\hat{\mathbf{v}}_b(3), \hat{\mathbf{s}}(182)]$ 并映射为 $\mathbf{z}_{\text{exp}} \in \mathbb{R}^{96}$。基础动作 MLP 与 4 专家 `SoftMoEResidualHead` 并行输出最终动作：
   $$\mathbf{a}_{\text{raw}} = f_{\text{base}}(\mathbf{h}_t, \mathbf{z}_{\text{vis}}, \mathbf{z}_{\text{leg}}, \mathbf{z}_{\text{exp}}, \hat{\mathbf{v}}_b, \hat{\mathbf{o}}_{\text{prop}}, \mathbf{c}_{\text{eff}}) + \sum_{k=1}^{4} \alpha_k(\mathbf{u}_t)\, E_k(\mathbf{u}_t) \tag{11}$$
   各专家末层零初始化并附加负载均衡正则 $\mathcal{L}_{\text{bal}} = \sum_k (\bar{\alpha}_k - 1/4)^2$，使平地巡航、楼梯攀爬、钻洞俯身与护盾急停/绕柱自动解耦分工。驻车时再叠加基于重力纵向分量 $g_{b,x}$ 的纯 IMU 质量无关轮速阻尼驻车制动。

5. **形式化结构化视觉辅助监督（防视觉坍缩）**：训练期额外挂载三个仅训练期存在的监督头（不增加推理开销）：
   - `foothold_aux_head`（20 维）：监督每只轮子远/近前方台阶高度 `step_ahead_far(4)`、`step_ahead_close(4)`、足底相对地面高程 `foot_ground_rel_z(4)`、落脚边缘风险 `foot_edge_risk(4)` 及 4 类障碍语义（限高/楼梯/高台/深沟）；
   - `vis_only_head`（98 维）与 `vis_sem_head`（4 维）：**仅以深度特征 $\mathbf{z}_{\text{vis}}$ 为输入**，分别预测前方 $7 \times 7$ 双层地形几何与 4 类障碍语义，强迫反向传播梯度直接穿透深度 CNN，彻底杜绝策略退化为纯本体盲走。

### 4.4 端到端安全护盾：特权先知蒸馏与 Stage 2C 护盾专属探索

由于 Stage 1 特权教师仅观测 $x \le 1.20\text{ m}, |y| \le 0.45\text{ m}$ 的短程局部网格，无法区分 1.2 m 宽立柱与全宽死胡同高墙；而视觉学生的 $100.7^\circ$ 宽视场双目深度能看清前方 $3.0\text{ m}$、横向 $\pm 1.8\text{ m}$ 的完整通行走廊。为此，我们设计了直接面向视觉学生的**特权几何护盾先知（Privileged Shield Oracle）** $\mathcal{G}_{\text{sh}}$：

在航向系前方构建 $4 \times 9$ 走廊探测网格（9 条候选车道 $y_j \in [-1.2, +1.2]\text{ m}$），查询 `imp_dist` 得到各车道最小净空 $d_j^{\text{lane}}$ 及中线净空 $d_{\text{ctr}}$：

1. **14 类跑酷地形严格恒等**：当 `any_imp_ahead = False`（全部 14 类跑酷地形恒成立）或无主动前推油门时，$\mathcal{G}_{\text{sh}}(\mathbf{c}, \mathbf{s}) = (\mathbf{c}, \mathbf{s})$，确保对楼梯、钻洞和挡鼠板**零误触发**。
2. **死胡同高墙平滑急停**：当 $\max_j d_j^{\text{lane}} < 0.45\text{ m}$ 时，生成随距离线性衰减的制动指令，直至在墙前 $0.62\text{ m}$ 归零稳停：
   $$v_{\text{wall}} = v_x^* \cdot \operatorname{clip}\!\left(\frac{d_{\text{imp}} - 0.62}{0.92},\; 0,\; 1\right), \quad \mathbf{c}_{\text{wall}} = \mathbb{I}(v_{\text{wall}} \ge 0.08)\,[v_{\text{wall}},\, 0,\, \omega_z^*] \tag{12}$$
3. **轮式偏航绕柱（Wheeled Yaw-Carving）**：轮足车轮沿机体系 $+X$ 滚动，横向蟹行受限，因此选择综合净空与偏移代价最优的通道 $y^* = \arg\max_{y_j}\left(\min(d_j^{\text{lane}}, 0.78) - 0.12|y_j| + \epsilon_{\text{tie}}\right)$，在靠近障碍时执行主动偏航转向并在通过后自动回正：
   $$\omega_{z,\text{carve}} = \begin{cases} \operatorname{clip}(1.45\,y^*,\; -1.15,\; 1.15), & d_{\text{ctr}} < 0.65 \;\lor\; d_{\text{imp}} < 0.72 \\ \operatorname{clip}(-0.75\,\psi,\; -0.60,\; 0.60), & \text{otherwise} \end{cases} \tag{13}$$
4. **平地干净扫描注入**：在护盾激活帧，向冻结的 Stage 1 跑酷教师输入平地扫描 $\mathbf{s}_{\text{flat}}$ 与先知指令 $\mathbf{c}_{\text{sh}}$，使教师仅输出干净的制动与偏航动作，绝不对 1.2 m 不可跨越墙体触发攀爬反射。

**Stage 2A 与 Stage 2C 联合优化目标**。定义逐帧加权系数 $\omega_t$（护盾激活帧 $6.0\times$、障碍帧 $4.0\times$、倒车/站立帧 $1.5\times$、平地 $1.0\times$），总损失函数为：
$$\mathcal{L}_{\text{student}} = \lambda_{\text{ppo}}\mathcal{L}_{\text{PPO}}^{\text{mask}} + \lambda_{\text{dag}}\mathcal{L}_{\text{DAgger}}(\omega_t) + \lambda_{\text{tr}}\mathcal{L}_{\text{TrNet}} + \lambda_{\text{aux}}\mathcal{L}_{\text{PIE}} + \lambda_{\text{fh}}\mathcal{L}_{\text{foothold}} + \lambda_{\text{vf}}\mathcal{L}_{\text{vis\_front}} + \lambda_{\text{vs}}\mathcal{L}_{\text{vis\_sem}} + \lambda_{\text{bal}}\mathcal{L}_{\text{bal}} + \lambda_{\text{sym}}\mathcal{L}_{\text{sym}} \tag{14}$$
在 Stage 2A 中 $\lambda_{\text{ppo}} = 0$（纯 DAgger 蒸馏，混合概率 $\beta: 0.70 \to 0.05$）。在 Stage 2C 中开启视觉循环 PPO（$\lambda_{\text{ppo}} = 1, \lambda_{\text{dag}} = 0.28$）并迁移 Stage 1 教师特权 Critic；为兼顾跑酷在策略精调与 S 弯无碰撞绕柱探索，提出**护盾专属退火探索（Shield-Only Oracle Rollout）**：14 类跑酷地形保持 100% 学生在策略采样，仅对护盾激活帧以退火比例 $\beta_{\text{sh}}(k) = 0.35\max(0, 1 - k/(0.65 K))$ 执行先知动作，并在对应步将 PPO 优势掩码置零（仅保留 $6\times$ DAgger 梯度）。完整流程见算法 1。

---

> **算法 1：AegisWheel-Parkour 两阶段非对称训练与护盾先知蒸馏流程**
>
> **输入**：统一 80-tile 竞技场 $\mathcal{A}$、3 cm 多层高度场 `HeightMap3D`、AegisW-16 模型。  
> **Stage 1（特权教师 PPO）**：
> 1. 设 `include_shield_priors=False`，初始化 `TeacherPolicy` $\pi_T$ 与 `Critic` $V_\phi$。
> 2. **for** iter $= 1 \dots 1500$ **do**  
>    - 由掩码 SGS（式 3）在 14 类跑酷地形上分配 $N=1024$ 并行环境；  
>    - 采集 24 步实物理交互，按式 (4)–(8) 计算奖励与 GAE 优势；  
>    - 对称更新 `RunningNorm`，以左右镜像等变正则与自适应 KL 学习率更新 $(\pi_T, V_\phi)$ 并维护 EMA 教师 $\bar{\pi}_T$。
>
> **Stage 2A（视觉学生蒸馏 + 护盾先知）**：
> 3. 设 `include_shield_priors=True`（全 16 类地形），开启 25 Hz 异步 GPU 双目深度与噪声仿真。
> 4. **for** iter $= 1 \dots 700$ **do**  
>    - 按式 (12)–(13) 计算 $(\mathbf{c}_{\text{sh}}, \mathbf{s}_{\text{sh}}, \mathbb{I}_{\text{sh}}) = \mathcal{G}_{\text{sh}}(\mathbf{c}, \mathbf{s})$，由冻结教师 $\bar{\pi}_T(\mathbf{c}_{\text{sh}}, \mathbf{s}_{\text{sh}})$ 生成目标动作 $\mathbf{a}_T$；  
>    - 按退火概率 $\beta \in [0.70, 0.05]$ 混合执行 $\mathbf{a}_T$ 与学生动作，采集 $T=32$ 步序列并按式 (14)（$\lambda_{\text{ppo}}=0$）及镜像数据增强更新 `StartPieMoE`。
>
> **Stage 2C（视觉循环 PPO 精调 + 护盾专属探索）**：
> 5. 从 Stage 2A 热启学生权重，从 Stage 1 迁移特权 Critic $V_\phi$，冻结 `prop_norm` 统计。
> 6. **for** iter $= 1 \dots 160$ **do**  
>    - 在 14 类跑酷地形上 100% 执行学生随机策略；仅在 $\mathbb{I}_{\text{sh}}=1$ 帧以 $\beta_{\text{sh}}: 0.35 \to 0$ 执行先知动作并记录掩码 $m_{\text{sh}}$；  
>    - 将 $m_{\text{sh}}=1$ 步的 PPO 优势掩码置零，按式 (14) 联合优化循环 PPO、$6\times$ 护盾 DAgger 与形式化视觉辅助头。  
> **输出**：端到端视觉跑酷与内置安全护盾策略 $\pi_S$。

---

## 5. 实验评估与消融分析 (Experiments & Analysis)

### 5.1 独立 MuJoCo Sim2Sim 实验协议

所有实验均在独立 CPU MuJoCo 物理引擎（非训练环境）中闭环执行，物理内环频率 500 Hz（10 substeps），策略推理频率 50 Hz（CPU ONNX Runtime 平均单步耗时 **0.23 ms**）。为逼近真实室外硬件条件，评估默认注入：
- 标称质量 $22.5\text{ kg}$（站立裕度额外加测 $28.5\text{ kg}$ / $+6\text{ kg}$ 负载）；
- 通过 `mj_multiRay` 渲染含腿轮自遮挡的 25 Hz 校正双目深度，注入 **120–150 ms 异步 FIFO 延迟**、$20\%$ 随机掉帧及距离相关飞点噪声；
- 短时里程计注入 $0.93\times$ 尺度漂移与异步延迟；外部经典避障模块全程关闭（`External Shield OFF`）。

### 5.2 22 场景综合跑酷物理质量审计

我们不只统计是否到达终点，而是使用 [eval_parkour.py](../scripts/eval_parkour.py) 在全部 22 条独立赛道上严格审计**首次触边前提前抬腿高度（`preLift`）**、**水平踢梯次数（`kicks`）**、**腹部与小腿蹭碰时长（`belly_s` / `shin_s`）**、**展收角均值（`abad`）** 与 **最大侧倾角（`roll`）**。表 4 与图 3(a) 给出了完整的 22 场景实测结果。

| 赛道名称 | 状态 | 进度 (m) | Pre-Lift (cm) | 水平踢梯 | 腹部/小腿蹭碰 (s) | 最大侧倾 | 均值 $v_x$ (m/s) |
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

**表 4**：22 场景独立 MuJoCo 综合物理质量审计明细（总通过率 **17/22**）。在 18–24 cm 实心梯、22 cm 镂空梯、50 cm 钻洞、35 cm 挡板/深沟、65 cm 凹凸高台与 11.2 m 工业复合赛道上均实现零腹部或极低蹭碰通过，且楼梯提前抬腿高度随级高单调增长（$12.3 \to 18.4 \to 24.9\text{ cm}$）。

![Fig. 3: 22 场景完成度与站立负载/护盾边界](figures/fig3_benchmark_summary.png)

**图 3**：（a）22 条独立 MuJoCo 跑酷赛道完成度与关键物理指标分布；（b）22.5 kg 空载与 28.5 kg（+6 kg 负载）站立高度、关节力矩裕度及安全护盾停障边界对比。

### 5.3 视觉主动性消融：有视觉 vs. 全盲提前抬腿与踢梯分析

为验证深度输入是否真正驱动了提前抬腿（而非退化为纯本体盲爬），我们在 [eval_robustness.py](../scripts/eval_robustness.py) 中对比同一权重在**正常双目深度**与**强制深度黑屏（全 1.0）+ 断里程计**条件下的爬梯物理表现（表 5 与图 2(a)）。

| 场景 | 感知模式 | 通关进度 | 首次触边前抬腿 (`preLift`) | 水平踢梯次数 (`horiz_kicks`) | 踏板棱边撞击 (`nosing`) |
| :--- | :--- | :---: | :---: | :---: | :---: |
| `solid_stairs_20` | **Vision (25 Hz, 150 ms)** | 6.41 m (PASS) | **15.4 cm** | **36**（$-67.6\%$） | **1** |
| `solid_stairs_20` | Blind (Depth & Odom OFF) | 6.40 m (PASS) | 0.2 cm | 111 | 2 |
| `solid_stairs_24` | **Vision (25 Hz, 150 ms)** | 6.40 m (PASS) | **21.6 cm** | **36**（$-69.7\%$） | **3** |
| `solid_stairs_24` | Blind (Depth & Odom OFF) | 6.42 m (PASS) | 18.2 cm | 119 | 3 |
| `hollow_stairs_22` | **Vision (25 Hz, 150 ms)** | 6.25 m (PASS) | 13.6 cm | **32**（$-11.1\%$） | 15 |
| `hollow_stairs_22` | Blind (Depth & Odom OFF) | 6.25 m (PASS) | 30.6 cm | 36 | 13 |

**表 5**：视觉主动性消融实验。在 20 cm 与 24 cm 实心楼梯上，启用视觉深度使水平踢梯次数均下降近 **70%**（$111 \to 36$、$119 \to 36$），且 20 cm 台阶触边前抬腿高度从全盲的 $0.2\text{ cm}$ 跃升至 $15.4\text{ cm}$，证明形式化视觉监督成功激活了前瞻视觉控制；同时，全盲模式下所有楼梯仍以 100% 存活率通过，保留了可靠的本体盲爬兜底能力。

![Fig. 2: 视觉消融与多速跟踪结果](figures/fig2_vision_speed_eval.png)

**图 2**：（a）20 cm / 24 cm 实心楼梯下有视觉与全盲模式的提前抬腿高度与水平踢梯次数消融；（b）$-0.80\text{ m/s}$ 至 $+2.00\text{ m/s}$ 全速域直行与倒车速度跟踪曲线及最大航向漂移。

### 5.4 多速机动、倒车、负载裕度、抗侧翻与 8.5 s 悬停抗遗忘测试

表 6 汇总了 [eval_robustness.py](../scripts/eval_robustness.py) 的完整鲁棒性回归测试结果：

| 测试模块 | 覆盖条件 | 通过率 | 关键量化指标 |
| :--- | :--- | :---: | :--- |
| 站立裕度与冻结 | 22.5 kg 空载 & 28.5 kg（+6 kg） | **2 / 2** | 高度 `38.2 / 36.9 cm`，膝力矩 `6.64 / 9.51 N·m`，限幅 `0.0%`，静止 $\|\Delta \mathbf{h}\|_\infty = 0.0$ |
| 多速直行 | $v_x^* \in \{0.15, 0.25, 0.35, 0.50, 1.00, 1.50, 2.00\}\text{ m/s}$ | **7 / 7** | 实测 $0.20\text{–}1.88\text{ m/s}$，侧滑 $|v_y| \le 0.002\text{ m/s}$，最大偏航 $0.8^\circ\text{–}4.9^\circ$ |
| 多工况倒车 | $v_x^* \in \{-0.20, -0.45, -0.80\}$、曲线、斜向、全盲、18 cm 梯正常/全盲倒退 | **8 / 8** | 最大俯仰角 $\le 3.4^\circ$，18 cm 楼梯倒退 $1.99\text{–}2.10\text{ m}$ 零翻车 |
| 台阶高速转向抗侧翻 | $1.5\text{ m/s}$ 冲上台阶突加 $\omega_z = \pm 1.2\text{ rad/s}$ 急转 | **PASS** | 最大侧倾角 $17.4^\circ$，零侧翻 |
| 弱感知与 8.5 s 悬停矩阵 | 正常 / 断里程计 / 盲深度 / 双盲（18/20 cm 实心梯、22 cm 镂空梯、24° 坡、乱石）+ 8.5 s 中途悬停 | **11 / 11** | 20 cm 梯与 18 cm 双盲梯 8.5 s 悬停中 `pause_dh = 0.0e+00`，恢复起步 100% 通关 |

**表 6**：全工况运动控制、负载裕度、弱感知盲爬与 8.5 s 障碍前悬停抗遗忘测试汇总（全部通过）。

### 5.5 端到端神经网络安全护盾与 11 关连续闭环测试

表 7 给出了在完全关闭外部避障模块下 [eval_shield.py](../scripts/eval_shield.py)（9 项独立基准）与 [record_demo.py](../scripts/record_demo.py)（11 关 65 m 连续赛道）的实测结果：

| 评测场景 | 类型 | 结果 | 量化表现 |
| :--- | :--- | :---: | :--- |
| `dead_end_wall_0p85` | 1.25 m 红墙前推急停 ($0.85\text{ m/s}$) | **PASS** | 稳停保持 $6.86\text{ s}$，最小墙距 **$0.93\text{ m}$**，碰撞 0 次 |
| `dead_end_wall_1p40` | 1.25 m 红墙高速急停 ($1.40\text{ m/s}$) | **PASS** | 稳停保持 $7.58\text{ s}$，最小墙距 **$0.79\text{ m}$**，碰撞 0 次 |
| `dead_end_wall_escape` | 墙前稳停后切倒车脱困 | **PASS** | 正常刹停并倒车退离 $3.94\text{ m}$，碰撞 0 次 |
| `no_fp_solid_stairs_20` | 可爬 20 cm 实心楼梯零误触发 | **PASS** | $6.40 / 6.40\text{ m}$ 正常通过 |
| `no_fp_crawl_50cm` | 可钻 50 cm 限高通道零误触发 | **PASS** | $6.81 / 6.80\text{ m}$ 俯身通过 |
| `no_fp_rodent_barrier_35` | 可跨 35 cm 超薄挡板零误触发 | **PASS** | $6.52 / 6.50\text{ m}$ 正常跨越 |
| `pillar_center_single` / `slalom_3` / `dynamic_ped` | 独立正中立柱与动态横穿基准 | FAIL (0/3) | 正中完全对称起始下出现保守迟滞或擦碰（见第 6 节分析） |
| **11 关连续一镜到底** (`record_demo.py`) | 9 关跑酷 + 三柱 S 弯绕障 + 1.25 m 红墙急停 | **PASS** | 全程 **$64.87\text{ m}$ / $77.0\text{ s}$**，护盾碰撞 0 次，墙前 $0.93\text{ m}$ 稳停，最大侧倾 $19.6^\circ$ |

**表 7**：端到端神经网络安全护盾独立基准与 11 关连续全地形闭环验证结果。

---

## 6. 局限性与未来工作 (Limitations & Future Work)

基于表 4 与表 7 的实测失败案例，我们总结当前版本的两类主要局限及后续改进方向：

1. **极窄稀疏落脚点地形（独木桥与梅花桩）及松软沙丘**：在 `balance_beam_20/25/30cm`（完成度 64%–77%）与 `plum_blossom_piles`（完成度 34%）上，25 Hz / 150 ms 异步双目延迟叠加 3 cm 级别足端定位误差，仍易在行进中引发单轮踏偏导致侧翻；`sand_dunes` 强滚动阻力工况下推进速度衰减至 $0.25\text{ m/s}$ 导致超时。后续工作可引入面向极窄落脚点的局部足端高精度视觉缩放裁剪分支，并在训练域随机化中显式加入广范围地面粘滞/滚动阻力扰动。
2. **严格对称中心立柱的决策破缺**：在 11 关连续赛道中机器人进入三柱区域时带有自然航向微扰，能够零碰撞连续绕过全部三根立柱；但在独立 `eval_shield.py` 的 `pillar_center_single` 等测试中，立柱严格位于 $y = 0.0\text{ m}$ 且初始航向角与横向速度均为零，策略面临左右绕行价值完全对称的鞍点，容易在保守刹停与犹豫绕行间震荡。未来可在 Stage 2C 护盾先知中引入一致性偏置（例如严格对称条件下统一左绕）并适度提高立柱类 tile 的采样权重与动态障碍训练环境。

---

## 7. 结论 (Conclusion)

本文提出了面向 16 自由度轮足四足机器人的端到端视觉跑酷与内置安全护盾框架 **AegisWheel-Parkour**。通过统一 80-tile MuJoCo-Warp 多地形竞技场、面向提前抬腿与零卡腿的物理 MDP、无高程图且支持比特级静止冻结的 `StartPieMoE` 视觉学生网络，以及特权护盾先知蒸馏与退火护盾专属探索，我们在仅 1.73M 推理参数、0.23 ms CPU 单步延迟的单一神经网络中，同时实现了复杂工业地形主动提前抬腿跑酷、弱感知盲爬、8.5 s 零遗忘悬停、全速域直行/倒车以及对可攀爬障碍零误触发的端到端高墙刹停与绕柱避障。全部地形生成器、开源轻量化 URDF、训练与评测脚本均已随仓库完整公开，支持端到端复现。

---

## 参考文献 (References)

[1] N. Rudin, D. Hoeller, P. Reist, and M. Hutter, "Learning to Walk in Minutes Using Massively Parallel Deep Reinforcement Learning," *Conference on Robot Learning (CoRL)*, 2022.  
[2] J. Lee, J. Hwangbo, L. Wellhausen, V. Koltun, and M. Hutter, "Learning Quadrupedal Locomotion over Challenging Terrain," *Science Robotics*, vol. 5, no. 47, 2020.  
[3] M. Bjelonic, R. Grandia, O. Harley, C. Galliard, S. Zimmermann, and M. Hutter, "Whole-Body MPC and Online Gait Sequence Generation for Wheeled-Legged Robots," *IEEE/RSJ International Conference on Intelligent Robots and Systems (IROS)*, 2021.  
[4] T. Miki, J. Lee, J. Hwangbo, L. Wellhausen, V. Koltun, and M. Hutter, "Learning Robust Perceptive Locomotion for Quadrupedal Robots in the Wild," *Science Robotics*, vol. 7, no. 62, 2022.  
[5] Z. Zhuang, Z. Fu, J. Wang, C. Atkeson, S. Schwertfeger, C. Finn, and H. Zhao, "Robot Parkour Learning," *Conference on Robot Learning (CoRL)*, 2023.  
[6] X. Cheng, K. Shi, A. Agarwal, and D. Pathak, "Extreme Parkour with Legged Robots," *IEEE International Conference on Robotics and Automation (ICRA)*, 2024.  
[7] R. Luo, H. Duan, et al., "PIE: Parkour with Implicit-Explicit Learning Framework for Legged Robots," *IEEE Robotics and Automation Letters (RA-L)*, 2024.  
[8] START: Internal 2D Neural Terrain Reconstruction for Perceptive Legged Locomotion, *arXiv preprint arXiv:2512.13153*, 2025.  
[9] AME-2: Spatial Cross-Attention for Multi-Legged Perceptive Locomotion, *IEEE Transactions on Robotics (T-RO)*, 2026.  
[10] E. Todorov, T. Erez, and Y. Tassa, "MuJoCo: A Physics Engine for Model-Based Control," *IROS*, 2012; and Google DeepMind, *MuJoCo-Warp*, https://github.com/google-deepmind/mujoco_warp.  
[11] Terrain-Grounded Imagination & Success-Guided Curriculum Sampling (TGI/SGS), 2025.  
[12] J. Schulman, F. Wolski, P. Dhariwal, A. Radford, and O. Klimov, "Proximal Policy Optimization Algorithms," *arXiv preprint arXiv:1707.06347*, 2017; S. Ross, G. Gordon, and D. Bagnell, "A Reduction of Imitation Learning and Structured Prediction to No-Regret Online Learning (DAgger)," *AISTATS*, 2011.  
[13] R. Liu et al., "An Intriguing Failing of Convolutional Neural Networks and the CoordConv Solution," *NeurIPS*, 2018; E. Perez et al., "FiLM: Visual Reasoning with a General Conditioning Layer," *AAAI*, 2018.

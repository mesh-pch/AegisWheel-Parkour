# AegisWheel-Parkour

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-informational.svg)](pyproject.toml)
[![MuJoCo](https://img.shields.io/badge/Sim-MuJoCo%20%2F%20mujoco__warp-orange.svg)](https://github.com/google-deepmind/mujoco_warp)

**AegisWheel-Parkour** 是一个面向 16 自由度轮足四足机器人的端到端视觉跑酷与内置神经网络安全护盾训练框架。策略仅使用机载前视双目深度（25 Hz、含 150 ms 异步延迟）、短时里程计增量和本体状态，通过单一 Pure-GRU 网络同时实现复杂地形攀爬、弱感知盲爬以及无外部局部规划器的高墙刹停与绕柱避障。

所有训练地形、评测赛道和机器人模型均已随仓库提供，无需下载额外地形资产。完整论文级技术报告见 [docs/TECHNICAL_METHOD.md](docs/TECHNICAL_METHOD.md)（Markdown 版）与 [docs/AegisWheel_Parkour_Technical_Report.pdf](docs/AegisWheel_Parkour_Technical_Report.pdf)（PDF 排版版）。

---

## Demo

### 11 关连续全地形 + 端到端安全护盾（单策略无剪辑一镜到底，3.5× 加速）

<p align="center">
  <img src="docs/media/oneshot_parkour.gif" alt="Continuous 11-stage parkour and neural safety shield rollout" width="760" />
</p>

包含 10/15 cm 路沿、20 cm 实心楼梯、22 cm 镂空楼梯、50 cm 限高钻洞、双 35 cm 深沟、双 35 cm 超薄挡板、24 cm 高楼梯、65 cm 凹凸高台、22° 陡坡上下、三柱自主绕障以及 1.25 m 高墙自动急停（全程 64.9 m，外部避障关闭）。

### 端到端神经网络避障与高墙刹停（1.4× 加速）

<p align="center">
  <img src="docs/media/safety_shield.gif" alt="End-to-end neural obstacle carving and high-wall hard stop" width="760" />
</p>

---

## 核心特性

- **全程序化 GPU 多地形竞技场（MuJoCo-Warp）**：内置 16 类地形 × 5 个难度等级（共 80 个 tile），同步生成 3 cm 多层 3D 高度场与不可跨越距离场，配合 SGS 自适应课程采样。
- **不依赖局部高程图的 Pure-GRU 视觉记忆**：输入为 5 个固定维度张量（`depth[1,1,48,64]`、`odom_delta[1,4]`、`prop[1,50]`、`cmd_gate[1,4]`、`h_in[1,256]`），静止停驻时通过 Motion-Gated GRU 实现隐藏状态零漂移冻结（ $`\lvert \Delta h \rvert = 0`$ ），避免在障碍前停顿数秒后遗忘脚下地形。
- **形式化视觉监督 + 提前抬腿**：通过 20 维足端前瞻/语义辅助头与纯视觉前向重建头维持深度特征灵敏度；MDP 中显式约束水平踢梯力与 26 球体非足端间隙。
- **端到端内置安全护盾**：在视觉学生蒸馏与 Stage 2C 视觉循环 PPO 中注入特权几何护盾先知（Shield-Only Oracle Rollout），使策略在对楼梯/钻洞/挡板零误触发的同时，自主完成高墙急停与轮式偏航绕柱。
- **独立 MuJoCo Sim2Sim 闭环验证**：内置 41 条独立 MuJoCo 评测赛道 + 9 项安全护盾场景 + 11 关连续赛道，500 Hz PD + 25 Hz / 150 ms 异步双目射线仿真，直接支持 `.onnx` 与训练期 PyTorch `.pt` 权重验证。

---

## 内置模型与全量地形

### 参考机器人模型（AegisW-16）

仓库内置轻量级开源轮足模型 [assets/urdf/aegisw16.urdf](assets/urdf/aegisw16.urdf)（35 KB，纯几何基元，无外部网格依赖），标称质量 22.5 kg，轮半径 0.080 m，关节按 `FR, FL, RR, RL` 的 `[hip, thigh, calf, wheel]` 顺序排列；校正双目内外参位于 [assets/camera_calibration.yaml](assets/camera_calibration.yaml)。

<p align="center">
  <img src="docs/media/aegisw16_overview.png" alt="AegisW-16 URDF multi-view overview" width="700" />
</p>

### 训练地形（80 个 GPU 并行 Tile，[arena.py](aegiswheel/mjwarp_tgi/arena.py)）

训练启动时自动在内存构建全部 16 类地形 × 5 个难度等级（Level 0–4）及对应 3 cm 多层 3D 高度场（[field_3d.py](aegiswheel/mjwarp_tgi/field_3d.py)）：

| 类别 | 地形族名称 | 参数覆盖范围（Level 0 → Level 4） | 使用阶段 |
| :--- | :--- | :--- | :--- |
| 常规巡航 | `flat_and_curbs` | 平地 + 6–18 cm 路沿台阶 | Stage 1 & 2 |
| 实心楼梯 | `solid_stairs` | 10–26 cm 级高，对称上下梯 | Stage 1 & 2 |
| 镂空楼梯 | `hollow_stairs` | 12–24 cm 级高，4 cm 厚悬空无立面踏板 | Stage 1 & 2 |
| 倾斜楼梯 | `tilted_stairs` | 横倾/侧斜台阶，至 22 cm | Stage 1 & 2 |
| 螺旋楼梯 | `spiral_stairs` | 左/右旋实心与镂空螺旋楼梯 | Stage 1 & 2 |
| 连续陡坡 | `slope_up_down` | 8°–24° 上下坡道 | Stage 1 & 2 |
| 非结构路面 | `rough_outdoor` | 乱石、凹凸碎石与起伏地形 | Stage 1 & 2 |
| 限高钻洞 | `crawl_tunnel` | 72 → 50 cm 净空低矮通道 | Stage 1 & 2 |
| 超薄挡板 | `rodent_barrier` | 3 cm 厚直立挡鼠板，16–38 cm 高 | Stage 1 & 2 |
| 凹凸高台 | `high_platform` | 30–65 cm 崎岖斜坡/石阶高台 | Stage 1 & 2 |
| 悬空深沟 | `terrain_gaps` | 15–45 cm 宽、-0.85 m 深沟 | Stage 1 & 2 |
| 窄独木桥 | `balance_beam` | 56 → 20 cm 宽悬空窄桥 | Stage 1 & 2 |
| 梅花桩 | `plum_blossom_piles` | 错位柱阵（悬空 -0.85 m） | Stage 1 & 2 |
| 工业复合 | `combo_industrial` | 路沿 + 实心/镂空梯 + 钻洞 + 挡板串联 | Stage 1 & 2 |
| 死胡同高墙 | `dead_end_wall` | 0.85–1.25 m 全宽不可跨越墙面 | Stage 2（护盾） |
| 立柱避障 | `avoid_pillars` | 0.95–1.30 m 单柱 / 双柱交错 / 三柱 S 弯 / 窄门 | Stage 2（护盾） |

> Stage 1 特权教师训练默认自动屏蔽最后 2 类护盾地形的采样权重（`include_shield_priors=False`），专注掌握全部 14 类跑酷地形；Stage 2 视觉学生训练开启全部 16 类地形与特权护盾先知蒸馏。

### 独立 MuJoCo 评测地形（无需外部地图）

- **41 条 Sim2Sim 单项赛道**（[sim2sim.py](scripts/sim2sim.py)）：涵盖 `solid_stairs_12..30`、`solid_stairs_15step_up/down`、`hollow_stairs_22`、`tilted_stairs_20`、`spiral_stairs_*`、`slope_up/down_24deg`、`boulder_road`、`gravel_road`、`sand_dunes`、`crawl_50cm`、`rodent_barrier_35/48`、`high_platform_55/65`、`gap_35/50`、`balance_beam_30/25/20cm`、`plum_blossom_piles/hard`、`combo_industrial`、`avoid_*`。
- **22 场景综合质量基准**（[eval_parkour.py](scripts/eval_parkour.py)）：从上述赛道中选取的 22 个核心场景，统一审计通过率、首次触边前提前抬腿高度（`preLift`）、水平踢梯次数与腹部/小腿蹭碰时长。
- **9 项端到端安全护盾基准**（[eval_shield.py](scripts/eval_shield.py)）：0.85 / 1.40 m/s 高墙急停、墙前倒车脱困、单柱/三柱绕障、动态横穿障碍及 3 项可攀爬障碍（楼梯/钻洞/挡板）零误触发测试。
- **11 关连续一镜到底赛道**（[record_demo.py](scripts/record_demo.py)）：65 m 连续串联跑酷 + 三柱绕障 + 高墙急停。

---

## 环境要求与安装

- **仅评测 / Sim2Sim**：Linux + Python 3.10–3.12（纯 CPU 即可运行预训练模型）。
- **从零 GPU 训练**：NVIDIA GPU + CUDA 12.x/13.x（`--num-envs 1024` 约占 18–22 GB 显存；16 GB 显卡可降至 `--num-envs 512`）。
- **视频录制（可选）**：系统需安装 `ffmpeg`；无显示器服务器请设置环境变量 `MUJOCO_GL=egl`。

```bash
git clone https://github.com/mesh-pch/AegisWheel-Parkour.git
cd AegisWheel-Parkour

# 1. 创建虚拟环境并安装基础仿真与推理依赖
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
pip install -e .

# 2. 若需 GPU 从零训练，按本机 CUDA 版本安装 PyTorch 与 MuJoCo-Warp
pip install torch --index-url https://download.pytorch.org/whl/cu124
pip install git+https://github.com/google-deepmind/mujoco_warp.git
```

安装完成后运行冒烟测试（CPU 约 3 秒），确认 URDF、正运动学、相机标定与预训练策略静止冻结正常：

```bash
python tests/test_smoke.py
# 预期输出：All smoke tests passed.
```

---

## 快速复现：使用预训练模型评测（CPU 可跑）

仓库内置了完整训练得到的 5 输入 Pure-GRU 权重 [pretrained/aegiswheel_parkour_v1.onnx](pretrained/aegiswheel_parkour_v1.onnx)（5.4 MB），可直接复现本文全部评测指标与演示视频：

```bash
# 1. 22 场景跑酷质量与提前抬腿评测（约 25 秒）
PYTHONPATH=. python scripts/eval_parkour.py --model pretrained/aegiswheel_parkour_v1.onnx

# 2. 9 场景端到端安全护盾基准（外部避障关闭）
PYTHONPATH=. python scripts/eval_shield.py --model pretrained/aegiswheel_parkour_v1.onnx

# 3. 站立、多速直行、倒车、抗侧翻、全盲爬楼与 8.5 s 悬停鲁棒性测试
PYTHONPATH=. python scripts/eval_robustness.py --model pretrained/aegiswheel_parkour_v1.onnx

# 4. 单场景 / 多场景 MuJoCo Sim2Sim（支持 --gui 桌面交互或 --web 浏览器交互）
PYTHONPATH=. python scripts/sim2sim.py \
    --model pretrained/aegiswheel_parkour_v1.onnx \
    --courses solid_stairs_24 hollow_stairs_22 crawl_50cm --cmd-vx 0.85

# 5. 录制 11 关连续演示视频（输出 16:9 / 3:4 MP4 及关键帧拼图）
PYTHONPATH=. MUJOCO_GL=egl python scripts/record_demo.py \
    --model pretrained/aegiswheel_parkour_v1.onnx \
    --include-shield --out-dir outputs/demo
```

---

## 完整复现：从零训练到闭环验证

完整训练分为 **3 个串联阶段**，全部在单张 NVIDIA GPU 上通过 `mujoco_warp` 完成。若想先验证训练链路可跑通，可将各阶段的 `--num-envs` 改为 `128`、`--iterations` 改为 `5` 快速试跑（全程不到 1 分钟）。

### Step 1：训练 Stage 1 特权教师策略（MuJoCo-Warp PPO）

在 14 类跑酷地形上训练特权教师策略与 304 维非对称 Critic（RTX 4080 上 1500 iter 约 1.5–2 小时；16 GB 显存请改为 `--num-envs 512`）：

```bash
PYTHONPATH=. python scripts/train_teacher.py \
    --device cuda:0 \
    --num-envs 1024 \
    --iterations 1500 \
    --log-dir runs/teacher_v1
```

- **训练产出**：`runs/teacher_v1/mjwarp_ppo_best.pt`（第 50 轮后按平均成功率保存最优）、`runs/teacher_v1/mjwarp_ppo_final.pt`、`runs/teacher_v1/metrics_mjwarp_ppo.jsonl`。
- **可选模式**：若需启用自动巡航死区（指令低于 `0.48 m/s` 保持原地站立），附加 `--auto-pace`。
- **进入 Step 2 前验收教师策略**（在独立 MuJoCo 22 场景中检查教师本身是否达标）：

```bash
PYTHONPATH=. python scripts/eval_parkour.py \
    --mjwarp-teacher runs/teacher_v1/mjwarp_ppo_best.pt
```

### Step 2：训练 Stage 2A 视觉学生蒸馏（含安全护盾先知）

加载 Step 1 的教师权重，在全部 **16 类地形（80 tiles）** 上开启原生 GPU 48×64 异步深度渲染、20% 掉帧、短时里程计抖动与特权护盾先知蒸馏，训练 `StartPieMoE` 视觉学生（700 iter 约 1.5–2 小时）：

```bash
PYTHONPATH=. python scripts/train_student.py \
    --device cuda:0 \
    --stage 2a \
    --teacher-ckpt runs/teacher_v1/mjwarp_ppo_best.pt \
    --num-envs 1024 \
    --iterations 700 \
    --moe-experts 4 \
    --log-dir runs/student_2a
```

- **关键观察指标**：终端日志中 `dag`（动作蒸馏误差）、`tr`（TrNet 双层网格重建误差）持续下降；`visDiff`（有深度 vs 遮挡深度输出差）保持显著非零，表明视觉通路处于活跃状态。
- **训练产出**：`runs/student_2a/student_best.pt` 与 `runs/student_2a/student_final.pt`。

### Step 3：Stage 2C 视觉循环 PPO 精调（提前抬腿 + 零卡腿 + 端到端护盾）

加载 Stage 2A 学生权重，并自动从 Stage 1 教师迁移 304 维非对称特权 Critic 进行视觉循环 PPO 精调。跑酷地形 100% 在策略（on-policy）优化提前抬腿与姿态，不可跨越墙/柱帧自动启用退火护盾先知探索（160 iter 约 30–40 分钟）：

```bash
PYTHONPATH=. python scripts/train_student.py \
    --device cuda:0 \
    --stage 2c_ppo \
    --teacher-ckpt runs/teacher_v1/mjwarp_ppo_best.pt \
    --warm-start runs/student_2a/student_final.pt \
    --num-envs 1024 \
    --iterations 160 \
    --lr 8.5e-5 \
    --moe-experts 4 \
    --log-dir runs/student_2c
```

- **训练产出**：每 40 轮保存 `student_iter_00040.pt` / `00080.pt` / `00120.pt` / `00160.pt`，以及 `student_best.pt` 和 `student_final.pt`。

### Step 4：用自训练 `.pt` 权重跑全套 MuJoCo 闭环验收

`StudentPolicyRunner` 原生支持 PyTorch `.pt` 权重，训练完直接对 `runs/student_2c/student_best.pt`（或 `student_final.pt`）跑全部评测与录制：

```bash
# 22 场景跑酷质量与提前抬腿审计
PYTHONPATH=. python scripts/eval_parkour.py --model runs/student_2c/student_best.pt

# 9 场景端到端安全护盾基准
PYTHONPATH=. python scripts/eval_shield.py --model runs/student_2c/student_best.pt

# 站立、多速、倒车、抗侧翻、全盲爬楼与 8.5 s 悬停鲁棒性全检
PYTHONPATH=. python scripts/eval_robustness.py --model runs/student_2c/student_best.pt

# 录制 11 关连续演示视频
PYTHONPATH=. MUJOCO_GL=egl python scripts/record_demo.py \
    --model runs/student_2c/student_best.pt \
    --include-shield --out-dir outputs/my_repro_demo
```

---

## 基准评测结果（`pretrained/aegiswheel_parkour_v1.onnx` @ AegisW-16）

以下指标均在独立 MuJoCo Sim2Sim（22.5 kg、500 Hz PD、25 Hz / 150 ms 异步双目射线深度、20% 掉帧、0.93× 里程计尺度误差）下实测得到：

| 测试项 | 结果 | 备注 |
| :--- | :--- | :--- |
| 22 场景综合跑酷 (`eval_parkour.py`) | **17 / 22 PASS** | 通过 18–24 cm 实心/镂空/螺旋楼梯、50 cm 钻洞、35 cm 挡板/深沟、65 cm 高台、24° 陡坡、复合工业场景 (`11.21/11.20 m`) |
| 视觉提前抬腿（20 cm 梯，视觉 vs 全盲） | **15.4 cm vs 0.2 cm** | 水平踢梯次数从 111 次降至 36 次；24 cm 梯抬腿 `21.6 cm`（踢梯 `119 → 36`） |
| 11 关连续一镜到底 (`record_demo.py`) | **PASS (64.87 m, 77.0 s)** | 三柱与 1.25 m 红墙全 0 碰撞，距红墙 `0.93 m` 稳停，最大侧倾 `19.6°` |
| 盲爬 / 断里程计 / 8.5 s 悬停矩阵 | **11 / 11 PASS** | 含全盲 20 cm 实心梯、22 cm 镂空梯、24° 陡坡、乱石路及 8.5 s 中途悬停 (`pause_dh = 0.0`) |
| 多速直行 (`0.15 ~ 2.00 m/s`) | **7 / 7 PASS** | 最大偏航漂移 `0.8° ~ 4.9°`，侧滑 `|vy| <= 0.002 m/s` |
| 倒车（平地 / 曲线 / 斜向 / 全盲 / 18 cm 楼梯倒退） | **8 / 8 PASS** | 最大俯仰角 `<= 3.4°` |
| 站立裕度（22.5 kg & 28.5 kg）与抗侧翻转向 | **PASS** | 关节限幅 `0.0%`，静止冻结 `|dh| = 0.0`，台阶转向最大侧倾 `17.4°` |
| 端到端安全护盾独立基准 (`eval_shield.py`) | **6 / 9 PASS** | 0.85/1.40 m/s 高墙急停、倒车脱困与 3 项可爬障碍零误触发全过（纯直推正中柱仍有局限，见下文） |

**已知局限**：
1. 20–25 cm 窄独木桥与非规则梅花桩在异步深度噪声下通过率仍不稳定；
2. 独立绕柱基准中当立柱严格位于 $`y = 0`$ 对称中心且完全无航向扰动时，个别起步条件会触发保守停车而非主动偏航，后续可通过增大绕柱训练采样权重或引入少量横向对称破缺改进。

---

## 目录结构

```text
AegisWheel-Parkour/
├── aegiswheel/
│   ├── calibration.py            # 双目内参与外参加载
│   ├── robot_cfg.py              # AegisW-16 关节、限位与 PD 配置
│   ├── mjwarp_tgi/               # MuJoCo-Warp 80-tile 竞技场、3D 高度场、MDP、Teacher/Student 训练器
│   ├── rl/                       # StartPieMoE 网络结构与 MuJoCo 策略运行封装
│   └── sensors/                  # 双目深度噪声模拟与 3x3 去飞点滤波
├── assets/
│   ├── urdf/aegisw16.urdf        # 轻量开源轮足 URDF（无外部网格依赖）
│   └── camera_calibration.yaml   # 校正双目相机参数
├── docs/
│   ├── TECHNICAL_METHOD.md                       # 完整论文版技术报告（Markdown）
│   ├── AegisWheel_Parkour_Technical_Report.pdf   # 完整论文版技术报告（PDF）
│   ├── figures/                                  # 论文架构与实验消融图
│   └── media/                                    # README 演示 GIF 与模型多视图
├── pretrained/
│   └── aegiswheel_parkour_v1.onnx
├── scripts/                      # 训练、评测与演示录制入口
└── tests/test_smoke.py           # 基础单元与 GRU 静止冻结测试
```

---

## License

本项目采用 [MIT License](LICENSE) 开源。

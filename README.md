# Tactile-Augmented Robot Learning Baselines

基于 [LeRobot](https://github.com/huggingface/lerobot) 的触觉增强机器人操作策略训练与推理框架。

支持 6 种 baseline 策略，统一数据集格式、训练流程和实机部署架构。

## 支持的策略

| 策略 | 类型 | 骨干网络 | 特点 |
|------|------|----------|------|
| **Diffusion Policy** | DP | UNet/Transformer | 扩散过程动作生成, 历史观测 |
| **ACT** | ACT | Transformer | Action Chunking, 历史观测 |
| **PI0.5** | PI0.5 | PaliGemma + Expert | 非触觉, 语言条件 |
| **PI0.5 + Tactile** | PI0.5 Tac | PaliGemma + Expert | 触觉增强, 刚度联合预测 |
| **Wall-X** | VLA | Qwen2.5-VL MoE | 跨体型, flow matching, LoRA |
| **LingBot-VA** | World Model | Wan2.2 VAE | 视频-动作世界模型, 流式推理 |

## 项目结构

```
scripts/
├── rotation_utils.py          # 6D 连续旋转表示 (axis-angle <-> 6D)
├── policy/                    # PI0.5 触觉策略模型包
│   ├── modeling_pi05_tac.py   #   触觉增强 PI0.5 模型
│   ├── pi05_tac_config.py     #   配置 (注册 pi05_tac 类型)
│   ├── tactile_dataset.py     #   TactileAugmentedDataset (npz 触觉 + action/stiffness 拆分)
│   └── past_tactile_encoder.py#   多尺度 GRU + FiLM 触觉编码器
├── train/                     # 训练脚本
│   ├── train.py               #   主入口
│   ├── trainer.py             #   训练循环
│   ├── config_loader.py       #   YAML -> TrainPipelineConfig
│   ├── action_split_dataset.py#   action 19D -> 7D 拆分 + 6D 旋转转换
│   ├── offline_validator.py   #   离线验证
│   ├── run_train.sh           #   启动脚本
│   └── configs/               #   YAML 配置 (6 种策略)
├── infer/                     # 推理脚本
│   ├── infer.py               #   PI0.5 触觉主入口
│   ├── infer_dp.py            #   DP 主入口
│   ├── infer_pi05.py          #   PI0.5 非触觉主入口
│   ├── infer_wall_x.py        #   Wall-X 主入口
│   ├── infer_lingbot_va.py    #   LingBot-VA 主入口
│   ├── pi05_tac_runner.py     #   PI0.5 触觉 Runner
│   ├── dp_runner.py           #   DP Runner
│   ├── pi05_runner.py         #   PI0.5 Runner
│   ├── wall_x_runner.py       #   Wall-X Runner
│   ├── lingbot_va_runner.py   #   LingBot-VA Runner
│   ├── observation.py         #   ObservationCollector (双模式: 32D/10D)
│   ├── async_inference_loop.py#   异步推理循环 (推理与执行并行)
│   ├── infer_config.py        #   推理配置加载器
│   └── config/                #   推理 YAML 配置
├── hardware/                  # 硬件驱动包
│   ├── hardware.py            #   HardwareInterface (UR5 RTDE + Robotiq + RealSense)
│   ├── dual_tactile_reader.py #   双 M2020 触觉传感器读取
│   ├── m2020.py               #   M2020 触觉传感器串口驱动
│   └── robotiq.py             #   Robotiq 2F-85 夹爪 Modbus 驱动
└── vic/                       # 柔顺控制包
    ├── compliance_loop.py     #   ComplianceLoop @200Hz
    ├── cc.py                  #   ComplianceController
    ├── pose_utils.py          #   工具坐标系位姿转换
    └── adaptive_stiffness.py  #   自适应刚度调度
```

## 安装

```bash
# 1. 创建虚拟环境
uv venv .venv --python 3.12

# 2. 安装依赖
uv pip install --python .venv/bin/python -e .

# 3. flash-attn (Wall-X 训练可选, 推理不需要)
uv pip install --python .venv/bin/python flash-attn --no-build-isolation
```

## 数据集

LeRobot v3.0 格式, 包含:
- `action` (19D): 6 TCP + 6 joints + 1 gripper + 6 stiffness
- `observation.state` (32D): 含 12D tactile.wrench
- `observation.images.{wrist,global}`: 480x640
- `tactile/*.npz`: 分布式力 (9 points x 3 axes x 2 sensors = 54D)

## 训练

```bash
# 单卡训练
./scripts/train/run_train.sh diffusion       # Diffusion Policy
./scripts/train/run_train.sh act             # ACT
./scripts/train/run_train.sh pi05            # PI0.5 (无触觉)
./scripts/train/run_train.sh pi05_tac        # PI0.5 (触觉增强)
./scripts/train/run_train.sh wall_x          # Wall-X
./scripts/train/run_train.sh lingbot_va      # LingBot-VA

# 多卡训练
./scripts/train/run_train.sh pi05 4          # 4 GPU
```

## 推理

```bash
# Dummy 模式 (无硬件, 用于验证)
uv run scripts/infer/infer.py                # PI0.5 触觉
uv run scripts/infer/infer_dp.py             # DP
uv run scripts/infer/infer_pi05.py           # PI0.5 非触觉
uv run scripts/infer/infer_wall_x.py         # Wall-X
uv run scripts/infer/infer_lingbot_va.py     # LingBot-VA

# 真实硬件
uv run scripts/infer/infer.py --real
```

## 关键技术

### 6D 连续旋转表示

使用 Zhou et al. 的 6D 连续表示替代 axis-angle, 消除周期性问题 (179° 和 -179° 物理差 2° 但数值差 358°)。

- 7D action `[xyz, rotvec, gripper]` -> 10D `[xyz, rot_6d, gripper]`
- `scripts/rotation_utils.py` 提供 `axis_angle_to_6d` / `rotation_6d_to_axis_angle`

### 触觉 Cross5 选择

从 54D (2 sensors x 9 points x 3 axes) 中选取 5 个关键点 (indices [1,3,4,5,7]) -> 30D, 降维去冗余。

### 实机部署架构

```
HardwareInterface (中心枢纽)
├── ComplianceLoop @200Hz       ← 柔顺控制
└── ObservationCollector @~30Hz ← 模型推理
```

- wrench 缓存: ComplianceLoop 200Hz 写, ObservationCollector 30Hz 读, 避免重复读取
- 模型输出: actions (chunk_size, 7) + stiffness (chunk_size, 6), 均已反归一化
- 异步推理: 推理与执行并行, 自动测量推理延迟 k, 从 chunk[k] 开始执行

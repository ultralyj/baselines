# 触觉数据集 Baseline 训练脚本 - 工作记录

## 任务目标
为带触觉的 LeRobot 数据集 (`ultralyj_remove_stopper`) 编写 diffusion policy 和 ACT 的训练脚本。

## 约束条件
- 不修改 .venv 内的 lerobot 代码
- 代码放在 `scripts/train/` 目录
- 代码按功能拆分为不同 .py 脚本
- 配置文件与代码分离
- 代码有详细中文注释

## 数据集结构 (ultralyj_remove_stopper)
- LeRobot v3.0, 100 episodes, 39340 frames, 30 fps
- `meta/info.json` features:
  - `action`: 19 维 = 6 TCP pose + 6 joints + 1 gripper + 6 stiffness
  - `observation.state`: 32 维 = 6 joint pos + 6 tcp pose + 1 gripper + 12 tactile.wrench_lr + 6 compliance.stiffness + 1 compliance.loop_count
  - `observation.images.wrist`: 480x640x3 video (av1)
  - `observation.images.global`: 480x640x3 video (av1)
- `tactile/episode_XXXXXX.npz`: 100 个文件, ~100Hz
  - `distributed_force_left_N`: (N, 9, 3) 左侧分布式力
  - `distributed_force_right_N`: (N, 9, 3) 右侧分布式力
  - 展平拼接后 = 54 维 (9*3*2), 对应 PI05TacConfig.tactile_input_dim=54

## 现有代码 (仅针对 PI0.5)
- `my_dataset_tac.py`: TactileAugmentedDataset, 包装 LeRobotDataset, 注入 54 维触觉 + 拆分 action 为 7 维控制 + 6 维刚度. 与 PI05TacConfig 强耦合.
- `my_pi05_tac_config.py`: PI05TacConfig, 扩展 PI05Config 增加触觉参数
- `lerobot_train_tac_offline_val.py`: PI0.5 自定义训练脚本, 含离线验证
- `lerobot_train_tac.py`: PI0.5 自定义训练脚本
- `merge_lerobot_tactile_datasets.py`: 合并多个数据集

## LeRobot 库关键信息 (位于 .venv, 不可修改)
- 策略目录: `.venv/.../lerobot/policies/{act,diffusion,...}`
- 训练脚本: `.venv/.../lerobot/scripts/lerobot_train.py`
- `make_dataset(cfg)`: 创建 LeRobotDataset, 自动处理 delta_timestamps
- `make_train_eval_datasets(cfg)`: 支持 eval_split 按剧集划分训练/验证
- 训练入口: `@parser.wrap()` + `TrainPipelineConfig`
- 策略通过 CLI 配置: `--policy.type=diffusion` 或 `--policy.type=act`
- DiffusionConfig: n_obs_steps=2, horizon=64, n_action_steps=32, drop_n_last_frames=7
- ACTConfig: n_obs_steps=1, chunk_size=100, n_action_steps=100
- 两个策略都需要: observation.state 输入 + 至少一个图像 + action 输出

## 待确认问题
1. action 空间维度选择 (19维全量 / 7维控制 / 13维控制+刚度)
2. 触觉输入来源 (npz 54维 / observation.state 12维 / 两者都要)
3. 是否需要离线验证集

## 重要动作日志
- [2026-07-08] 探索数据集结构, 读取 info.json, stats.json, 触觉 npz 文件
- [2026-07-08] 阅读现有 PI0.5 触觉训练代码 (my_dataset_tac.py, my_pi05_tac_config.py, lerobot_train_tac_offline_val.py)
- [2026-07-08] 阅读 LeRobot 库 diffusion/act 配置和标准训练脚本
- [2026-07-08] 创建本记录文件, 准备向用户确认关键设计问题
- [2026-07-08] 用户确认: action=7维控制, 触觉=state 12维, 训练=自定义脚本+离线验证
- [2026-07-08] 创建 YAML 配置文件 (diffusion_baseline.yaml, act_baseline.yaml)
- [2026-07-08] 实现 action_split_dataset.py (19维→7维 action 拆分)
- [2026-07-08] 实现 offline_validator.py (episode 划分 + val loss 计算)
- [2026-07-08] 实现 config_loader.py (YAML → TrainPipelineConfig + CustomTrainParams)
- [2026-07-08] 实现 trainer.py (训练循环 + checkpoint + 日志)
- [2026-07-08] 实现 train.py (主入口) + run_train.sh (启动脚本)
- [2026-07-08] 安装缺失依赖: datasets, av (PyAV), diffusers, accelerate
- [2026-07-08] 修复 action_split_dataset.py: meta.info 是 DatasetInfo 对象, 用属性访问
- [2026-07-08] 修复 offline_validator.py: diffusion/act 不支持 reduction="none", 改用标准 forward
- [2026-07-08] 修复 train.py: init_logging 在 lerobot.utils.utils 中
- [2026-07-08] Diffusion 短训练测试通过 (10步, loss 1.22→1.03, val_loss 1.10→1.08)
- [2026-07-08] ACT 短训练测试通过 (10步, loss 69.4→20.4, val_loss 0.73→0.65)
- [2026-07-08] Checkpoint 结构验证通过 (pretrained_model/ + training_state/)
- [2026-07-08] 用户要求整合 PI0.5 触觉策略到现有架构
- [2026-07-08] 阅读 modeling_pi05_tac.py, past_tactile_encoder.py, lerobot_train_tac.py, lerobot_train_tac_offline_val.py
- [2026-07-08] 创建 scripts/policy/ 包, 将 PI0.5 模型文件复制并修复导入 (相对->绝对)
- [2026-07-08] 修复 modeling_pi05_tac.py: PreTrainedPolicy 导入路径 lerobot.policies.pretrained
- [2026-07-08] 修复 tactile_dataset.py: meta.info 是 DatasetInfo 对象, 用 .features 属性访问
- [2026-07-08] 创建 configs/pi05_baseline.yaml (PI0.5 完整训练配置)
- [2026-07-08] 修改 config_loader.py: action_indices/action_names 改为可选 (PI0.5 不需要)
- [2026-07-08] 修改 config_loader.py: 注册 pi05_tac 策略类型 (导入 scripts.policy)
- [2026-07-08] 修改 offline_validator.py: 自动检测 reduction="none" 支持 (PI0.5 支持, diffusion/act 不支持)
- [2026-07-08] 修改 trainer.py: 添加 _expand_wandb_sequence_metrics 展开 PI0.5 列表指标
- [2026-07-08] 修改 train.py: 添加 PI0.5 辅助函数 (_is_pi05_tac, _make_train_dataset, _ensure_tactile_policy_features, _make_processors, _log_policy_info)
- [2026-07-08] 修改 train.py: 数据集创建分支 (diffusion/act=ActionSplitDataset, PI0.5=TactileAugmentedDataset)
- [2026-07-08] 修改 train.py: PI0.5 处理器创建支持 preprocessor_overrides/postprocessor_overrides
- [2026-07-08] 修改 run_train.sh: 添加 pi05 选项
- [2026-07-08] 验证: PI0.5 配置加载成功, diffusion/act 向后兼容, 所有模块导入正常

## 最终文件结构
```
scripts/
├── policy/                          # PI0.5 觶觉策略模型包
│   ├── __init__.py                  # 导出 PI05TacConfig, make_dataset_tac 等
│   ├── past_tactile_encoder.py      # 多尺度 GRU + FiLM 觶觉编码器
│   ├── modeling_pi05_tac.py         # PI0.5 觶觉策略模型 (PI05TacPytorch + PI05TacPolicy)
│   ├── pi05_tac_config.py           # PI05TacConfig 配置类 (注册 pi05_tac 类型)
│   └── tactile_dataset.py           # TactileAugmentedDataset 觶觉增强数据集
└── train/
    ├── configs/
    │   ├── diffusion_baseline.yaml  # Diffusion Policy 配置
    │   ├── act_baseline.yaml        # ACT 配置
    │   └── pi05_baseline.yaml       # PI0.5 觶觉策略配置
    ├── action_split_dataset.py      # Action 拆分数据集 (19维->7维, diffusion/act 用)
    ├── offline_validator.py         # 离线验证 (支持 reduction=none)
    ├── config_loader.py             # YAML配置加载 (支持 diffusion/act/pi05_tac)
    ├── trainer.py                   # 训练循环 (含 _expand_wandb_sequence_metrics)
    ├── train.py                     # 主入口 (含 PI0.5 辅助函数)
    └── run_train.sh                 # 启动脚本 (diffusion/act/pi05)
```

## 使用方法
```bash
# 训练 Diffusion Policy baseline
./scripts/train/run_train.sh diffusion

# 训练 ACT baseline
./scripts/train/run_train.sh act

# 训练 PI0.5 触觉策略 baseline
./scripts/train/run_train.sh pi05

# 或直接调用
python scripts/train/train.py --config scripts/train/configs/diffusion_baseline.yaml
python scripts/train/train.py --config scripts/train/configs/act_baseline.yaml
python scripts/train/train.py --config scripts/train/configs/pi05_baseline.yaml
```

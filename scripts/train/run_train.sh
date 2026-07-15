#!/bin/bash
# =============================================================================
# Baseline 训练启动脚本
# =============================================================================
# 用法:
#   ./scripts/train/run_train.sh diffusion          # 单卡训练 Diffusion Policy
#   ./scripts/train/run_train.sh pi05 4             # 4 卡训练 PI0.5 (无触觉)
#   ./scripts/train/run_train.sh pi05_tac 4         # 4 卡训练 PI0.5 (触觉增强)
#   ./scripts/train/run_train.sh act 2              # 2 卡训练 ACT
#   ./scripts/train/run_train.sh                    # 显示用法
#
# 参数:
#   $1 - 策略类型: diffusion | act | pi05 | pi05_tac | wall_x | lingbot_va
#   $2 - GPU 数量 (可选, 默认 1)
# =============================================================================

set -e  # 任何命令失败则退出

# 切换到项目根目录
cd "$(dirname "$0")/../.."

# 激活虚拟环境
source .venv/bin/activate

# 根据参数选择配置文件
POLICY_TYPE="$1"
NUM_GPUS="${2:-1}"  # 默认单卡
SCRIPT_DIR="scripts/train"

case "$POLICY_TYPE" in
    diffusion)
        CONFIG="${SCRIPT_DIR}/configs/diffusion_baseline.yaml"
        ;;
    act)
        CONFIG="${SCRIPT_DIR}/configs/act_baseline.yaml"
        ;;
    pi05)
        CONFIG="${SCRIPT_DIR}/configs/pi05_baseline.yaml"
        ;;
    pi05_tac)
        CONFIG="${SCRIPT_DIR}/configs/pi05_tac_baseline.yaml"
        ;;
    wall_x)
        CONFIG="${SCRIPT_DIR}/configs/wall_x_baseline.yaml"
        ;;
    lingbot_va)
        CONFIG="${SCRIPT_DIR}/configs/lingbot_va_baseline.yaml"
        ;;
    *)
        echo "用法: $0 {diffusion|act|pi05|pi05_tac|wall_x|lingbot_va} [GPU数量]"
        echo "  diffusion   - 训练 Diffusion Policy baseline"
        echo "  act         - 训练 ACT (Action Chunking Transformer) baseline"
        echo "  pi05        - 训练 PI0.5 baseline (无触觉)"
        echo "  pi05_tac    - 训练 PI0.5 触觉增强策略 baseline"
        echo "  wall_x      - 训练 Wall-X baseline (Qwen2.5-VL + flow matching)"
        echo "  lingbot_va  - 训练 LingBot-VA baseline (Wan2.2 视频-动作世界模型)"
        echo ""
        echo "示例:"
        echo "  $0 pi05         # 单卡训练"
        echo "  $0 pi05 4       # 4 卡训练"
        echo "  $0 wall_x       # 单卡训练 Wall-X"
        echo "  $0 lingbot_va   # 单卡训练 LingBot-VA"
        exit 1
        ;;
esac

echo "============================================"
echo "  Baseline 训练"
echo "  策略: ${POLICY_TYPE}"
echo "  配置: ${CONFIG}"
echo "  GPU数: ${NUM_GPUS}"
echo "============================================"

# 启动训练 (单卡用 python, 多卡用 accelerate launch)
if [ "$NUM_GPUS" -gt 1 ]; then
    accelerate launch --num_processes="$NUM_GPUS" --multi_gpu \
        "${SCRIPT_DIR}/train.py" --config "${CONFIG}"
else
    python "${SCRIPT_DIR}/train.py" --config "${CONFIG}"
fi

#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
compliance_loop.py
==================
高频柔顺控制器 - 200Hz 触觉闭环。

复用 vic.cc.ComplianceController, 在 200Hz 后台线程中:
  1. 读取参考位姿 (来自模型输出) + 触觉 wrench (来自 HardwareInterface)
  2. 通过 ComplianceController 计算柔顺偏移
  3. 发送 servoL 到 UR5 + 设置夹爪目标

与 teleop/app.py 的区别:
  - 无 GELLO 遥操作, 参考位姿来自 PI0.5 模型输出
  - 无 AdaptiveStiffnessScheduler, 刚度直接来自模型输出
  - 硬件访问通过 HardwareInterface, 不直接操作硬件

用法:
    comp_cfg = load_compliance_config()
    loop = ComplianceLoop(hw, comp_cfg)
    loop.start()
    loop.set_reference_pose(model_tcp_pose)
    loop.set_stiffness(model_stiffness)
    loop.set_gripper_target(model_gripper)
    ...
    loop.stop()
"""

from __future__ import annotations

import logging
from dataclasses import dataclass

import numpy as np

from .cc import ComplianceController
from .pose_utils import tool_delta_pose_to_base_pose

logger = logging.getLogger(__name__)


@dataclass
class ComplianceConfig:
    """柔顺控制配置。"""
    # 初始刚度 (6维, 用于 observation.state 反馈)
    initial_stiffness: list[float]
    # 平移刚度 (3维, 正/负方向)
    stiffness_positive: list[float]
    stiffness_negative: list[float]
    # 旋转刚度 (3维, 固定值)
    rotation_stiffness: list[float]
    # 控制器频率
    freq: float
    # 阻尼 / 惯性 (6维)
    damping: list[float]
    inertia: list[float]
    # 限位 (6维)
    max_offset: list[float]
    max_velocity: list[float]
    max_acceleration: list[float]
    # 力投影矩阵 (6x6, null = 零矩阵)
    force_projection_left: list[list[float]] | None
    force_projection_right: list[list[float]]
    force_projection_scale: float
    # 偏移缩放 (工具坐标系)
    translation_scale: list[float]
    rotation_scale: list[float]
    # UR5 servoL 参数
    servo_speed: float
    servo_acc: float
    servo_lookahead: float
    servo_gain: int
    # wrench 低通滤波
    filter_alpha: float
    filter_decay: float


class ComplianceLoop:
    """高频柔顺控制器 (200Hz 触觉闭环)。

    封装 ComplianceController, 通过 HardwareInterface 读取触觉数据并控制 UR5。

    主循环 (200Hz, 由 ComplianceController.start_loop 驱动):
      - _read_cb:  返回 (参考位姿, 滤波后 wrench)
      - _write_cb: 计算柔顺偏移 -> servoL -> 设置夹爪

    外部接口 (由推理主循环在 ~30Hz 调用):
      - set_reference_pose(pose):  设置参考位姿 (模型输出的 TCP pose)
      - set_stiffness(stiffness):  设置刚度 (模型输出的 6 维 stiffness)
      - set_gripper_target(grip):  设置夹爪目标 (模型输出的 gripper, 0=open 1=closed)

    Args:
        hardware: HardwareInterface 对象 (已连接)。
        config: ComplianceConfig 数据类 (由 config_loader 加载)。
    """

    def __init__(self, hardware, config: ComplianceConfig):
        self.hw = hardware
        self.config = config

        self.freq = config.freq
        self._servo_time = 1.0 / config.freq
        self.translation_scale = np.array(config.translation_scale, dtype=float)
        self.rotation_scale = np.array(config.rotation_scale, dtype=float)
        self.filter_alpha = config.filter_alpha
        self.filter_decay = config.filter_decay

        # servoL 参数
        self._servo_params = dict(
            speed=config.servo_speed,
            acc=config.servo_acc,
            servo_time=self._servo_time,
            lookahead=config.servo_lookahead,
            gain=config.servo_gain,
        )

        # 构建力投影矩阵 P_LR (6x12)
        P_L = (
            np.array(config.force_projection_left, dtype=float)
            if config.force_projection_left is not None
            else np.zeros((6, 6), dtype=float)
        )
        P_R = np.array(config.force_projection_right, dtype=float)
        P_LR = config.force_projection_scale * np.hstack([P_L, P_R])

        # 合成完整刚度 (平移 + 旋转)
        k_positive = list(config.stiffness_positive) + list(config.rotation_stiffness)
        k_negative = list(config.stiffness_negative) + list(config.rotation_stiffness)

        # 创建柔顺控制器
        self.controller = ComplianceController(
            control_dim=6,
            force_dim=12,
            stiffness=k_positive,
            stiffness_negative=k_negative,
            damping=list(config.damping),
            inertia=list(config.inertia),
            force_projection=P_LR,
            freq=config.freq,
            max_offset=list(config.max_offset),
            max_velocity=list(config.max_velocity),
            max_acceleration=list(config.max_acceleration),
        )

        # 参考位姿 (由模型输出设置, start() 时初始化为当前 TCP 位姿)
        self._ref_pose: np.ndarray | None = None
        # 夹爪目标 (由模型输出设置, 0=open 1=closed)
        self._gripper_target: float = 0.0

        # wrench 滤波状态
        self._wrench_filtered = np.zeros(12, dtype=float)

    # ------------------------------------------------------------------
    # 公开接口
    # ------------------------------------------------------------------

    def start(self) -> None:
        """启动 200Hz 柔顺控制循环。

        若未设置参考位姿, 自动使用当前 TCP 位姿作为初始参考。
        """
        if self._ref_pose is None:
            self._ref_pose = self.hw.get_tcp_pose()
            logger.info("ComplianceLoop initial ref_pose=%s", self._ref_pose.round(4))
        logger.info("Starting compliance loop at %.0f Hz ...", self.freq)
        self.controller.start_loop(self._read_cb, self._write_cb)

    def stop(self) -> None:
        """停止柔顺控制循环。"""
        logger.info("Stopping compliance loop ...")
        try:
            self.controller.stop_loop()
        except Exception:
            logger.exception("Failed to stop compliance loop.")

    def set_reference_pose(self, pose: np.ndarray) -> None:
        """设置参考位姿 (来自模型输出的 TCP pose, 6维绝对位姿)。"""
        self._ref_pose = np.asarray(pose, dtype=float).reshape(6).copy()

    def set_stiffness(self, stiffness: np.ndarray) -> None:
        """设置刚度 (来自模型输出, 6维)。

        正负方向使用相同刚度 (与 teleop/app.py update_stiffness 一致)。
        """
        k = np.asarray(stiffness, dtype=float).reshape(6)
        self.controller.set_stiffness(k, stiffness_negative=k)

    def set_gripper_target(self, gripper_01: float) -> None:
        """设置夹爪目标位置 (0=open, 1=closed)。"""
        self._gripper_target = float(gripper_01)

    # ------------------------------------------------------------------
    # 柔顺控制器回调 (200Hz)
    # ------------------------------------------------------------------

    def _read_cb(self) -> tuple[np.ndarray, np.ndarray]:
        """读取回调: 返回 (参考位姿, 滤波后 wrench)。

        通过 hw.read_and_cache_wrench() 读取触觉 wrench 并缓存到 HardwareInterface,
        使 ObservationCollector 能通过 get_cached_wrench() 读取而无需重复访问传感器。
        """
        x_cmd = self._ref_pose.copy()

        wrench = self.hw.read_and_cache_wrench()
        if wrench is not None:
            wrench = np.asarray(wrench, dtype=float)
            self._wrench_filtered = (
                self.filter_alpha * wrench
                + (1.0 - self.filter_alpha) * self._wrench_filtered
            )
        else:
            self._wrench_filtered *= self.filter_decay

        return x_cmd, self._wrench_filtered.copy()

    def _write_cb(self, x_out: np.ndarray) -> None:
        """写入回调: 计算柔顺偏移, 发送 servoL + 夹爪。

        流程 (与 teleop/app.py arm_write_callback 一致):
          1. offset = x_out - ref_pose (柔顺控制器输出的偏移)
          2. 缩放偏移 (translation_scale / rotation_scale)
          3. 将工具坐标系偏移叠加到基坐标系参考位姿
          4. 发送 servoL + 设置夹爪
        """
        x_out = np.asarray(x_out, dtype=float).reshape(6)

        # 计算相对于参考位姿的偏移
        offset = x_out - self._ref_pose

        d_tool_xyz = offset[0:3] * self.translation_scale
        d_tool_rotvec = offset[3:6] * self.rotation_scale

        # 将工具坐标系偏移叠加到基坐标系参考位姿
        target_pose = tool_delta_pose_to_base_pose(
            self._ref_pose,
            d_tool_xyz,
            d_tool_rotvec,
        )

        # 发送给机械臂
        self.hw.servoL(target_pose, **self._servo_params)

        # 控制夹爪
        self.hw.set_gripper_position_01(self._gripper_target)

#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
rotation_utils.py
=================
6D 连续旋转表示 (Zhou et al.) 转换工具。

axis-angle (3D) <-> rotation_6d (6D) 的双向转换,
基于纯 torch 实现, 支持 CPU/GPU 和任意 batch 维度。

6D 表示取旋转矩阵的前两列, 在全旋转空间连续, 无周期性问题。

逆向转换使用四元数作为中间表示 (Shepperd 分支选择法),
在 angle≈0 和 angle≈π 时均数值稳定。
"""

from __future__ import annotations

import torch

_EPS = 1e-8


def axis_angle_to_6d(rot_vec: torch.Tensor) -> torch.Tensor:
    """axis-angle 旋转向量 -> 6D 连续表示。

    通过 Rodrigues 公式计算旋转矩阵, 取前两列按列优先展平。

    Args:
        rot_vec: (..., 3) axis-angle 旋转向量

    Returns:
        (..., 6) 6D 表示 (旋转矩阵前两列: [col0(3), col1(3)])
    """
    orig_dtype = rot_vec.dtype
    *batch_shape, _ = rot_vec.shape
    rot_vec = rot_vec.to(torch.float64).reshape(-1, 3)  # (N, 3)

    angle = rot_vec.norm(dim=-1, keepdim=True)  # (N, 1)

    # angle ≈ 0 时返回恒等旋转的 6D: [1,0,0, 0,1,0]
    small_mask = (angle < 1e-4).squeeze(-1)  # (N,)
    safe_angle = torch.where(small_mask.unsqueeze(-1), torch.ones_like(angle), angle)
    axis = rot_vec / safe_angle  # (N, 3)

    cos_a = torch.cos(angle)
    sin_a = torch.sin(angle)

    x, y, z = axis[:, 0], axis[:, 1], axis[:, 2]

    # Rodrigues 公式: R = I + sin*K + (1-cos)*K^2
    zeros = torch.zeros_like(x)
    K = torch.stack([
        zeros, -z, y,
        z, zeros, -x,
        -y, x, zeros,
    ], dim=-1).reshape(-1, 3, 3)  # (N, 3, 3)

    I = torch.eye(3, device=rot_vec.device, dtype=torch.float64).unsqueeze(0).expand_as(K)
    R = I + sin_a.unsqueeze(-1) * K + (1.0 - cos_a.unsqueeze(-1)) * torch.bmm(K, K)

    # 取前两列, 按列优先展平: [col0(3), col1(3)]
    rot_6d = torch.cat([R[:, :, 0], R[:, :, 1]], dim=-1)  # (N, 6)
    return rot_6d.to(orig_dtype).reshape(*batch_shape, 6)


def rotation_6d_to_axis_angle(rot_6d: torch.Tensor) -> torch.Tensor:
    """6D 连续表示 -> axis-angle 旋转向量 (纯 torch 实现)。

    流程: 6D -> 旋转矩阵 -> 四元数 (Shepperd 分支选择) -> axis-angle

    Shepperd 法根据对角线最大元素选择分支, 确保除数始终 O(1),
    避免 angle≈π 时除以接近 0 的 sin(angle)。

    Args:
        rot_6d: (..., 6) 6D 表示

    Returns:
        (..., 3) axis-angle 旋转向量
    """
    orig_dtype = rot_6d.dtype
    *batch_shape, _ = rot_6d.shape
    rot_6d_flat = rot_6d.to(torch.float64).reshape(-1, 6)  # (N, 6)

    # --- 6D -> 旋转矩阵 (Gram-Schmidt, 参考 Zhou et al. 参考代码) ---
    x_raw = rot_6d_flat[:, 0:3]   # (N, 3)
    y_raw = rot_6d_flat[:, 3:6]   # (N, 3)

    x = x_raw / (x_raw.norm(dim=-1, keepdim=True) + _EPS)          # 单位化
    z = torch.cross(x, y_raw, dim=-1)                               # z = x × y_raw
    z = z / (z.norm(dim=-1, keepdim=True) + _EPS)                   # 单位化
    y = torch.cross(z, x, dim=-1)                                   # y = z × x (已正交, 无需再归一化)

    R = torch.stack([x, y, z], dim=-1)  # (N, 3, 3), 列为 x, y, z

    # --- 旋转矩阵 -> 四元数 (Shepperd 分支选择法) ---
    # 每个分支计算四元数, 然后根据对角线最大值选择
    # 这确保除数 S 始终 O(1), 避免 angle≈π 时的数值不稳定

    r00, r11, r22 = R[:, 0, 0], R[:, 1, 1], R[:, 2, 2]
    r01, r02 = R[:, 0, 1], R[:, 0, 2]
    r10, r12 = R[:, 1, 0], R[:, 1, 2]
    r20, r21 = R[:, 2, 0], R[:, 2, 1]

    trace = r00 + r11 + r22

    # 分支 1: trace > 0 (qw 最大, 适用于 angle < ~2π/3)
    S1 = torch.sqrt(trace + 1.0) * 2.0  # S = 4*qw, trace+1 > 0
    qw1 = 0.25 * S1
    qx1 = (r21 - r12) / S1
    qy1 = (r02 - r20) / S1
    qz1 = (r10 - r01) / S1

    # 分支 2: r00 最大 (qx 最大)
    S2 = torch.sqrt(1.0 + r00 - r11 - r22) * 2.0  # S = 4*qx
    qw2 = (r21 - r12) / S2
    qx2 = 0.25 * S2
    qy2 = (r01 + r10) / S2
    qz2 = (r02 + r20) / S2

    # 分支 3: r11 最大 (qy 最大)
    S3 = torch.sqrt(1.0 + r11 - r00 - r22) * 2.0  # S = 4*qy
    qw3 = (r02 - r20) / S3
    qx3 = (r01 + r10) / S3
    qy3 = 0.25 * S3
    qz3 = (r12 + r21) / S3

    # 分支 4: r22 最大 (qz 最大)
    S4 = torch.sqrt(1.0 + r22 - r00 - r11) * 2.0  # S = 4*qz
    qw4 = (r10 - r01) / S4
    qx4 = (r02 + r20) / S4
    qy4 = (r12 + r21) / S4
    qz4 = 0.25 * S4

    # 分支选择掩码 (mask4 是前三个掩码的补集, 隐含在 else 分支中)
    mask1 = trace > 0
    mask2 = (~mask1) & (r00 >= r11) & (r00 >= r22)
    mask3 = (~mask1) & (~mask2) & (r11 >= r22)

    qw = torch.where(mask1, qw1, torch.where(mask2, qw2, torch.where(mask3, qw3, qw4)))
    qx = torch.where(mask1, qx1, torch.where(mask2, qx2, torch.where(mask3, qx3, qx4)))
    qy = torch.where(mask1, qy1, torch.where(mask2, qy2, torch.where(mask3, qy3, qy4)))
    qz = torch.where(mask1, qz1, torch.where(mask2, qz2, torch.where(mask3, qz3, qz4)))

    # --- 四元数 -> axis-angle ---
    # qw = cos(angle/2), [qx,qy,qz] = sin(angle/2) * axis
    # angle = 2 * atan2(||v||, qw),  axis = v / ||v||
    # atan2 在全域条件数良好, 不像 acos 在 ±1 附近发散

    v_norm = torch.sqrt(qx * qx + qy * qy + qz * qz + _EPS)  # ||[qx,qy,qz]|| = |sin(angle/2)|
    angle = 2.0 * torch.atan2(v_norm, qw)  # (N,) ∈ [0, 2π], 但实际 ∈ [0, π]

    # axis = v / ||v||, 当 ||v|| ≈ 0 (angle≈0) 时返回零向量
    safe_v_norm = torch.where(v_norm < 1e-6, torch.ones_like(v_norm), v_norm)
    axis = torch.stack([qx, qy, qz], dim=-1) / safe_v_norm.unsqueeze(-1)  # (N, 3)

    # angle ≈ 0: 零旋转
    small_mask = angle < 1e-6
    axis = torch.where(small_mask.unsqueeze(-1), torch.zeros_like(axis), axis)

    rot_vec = axis * angle.unsqueeze(-1)  # (N, 3)
    return rot_vec.to(orig_dtype).reshape(*batch_shape, 3)

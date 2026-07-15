import numpy as np
from scipy.spatial.transform import Rotation as R


def tool_delta_pose_to_base_pose(home_pose, delta_tool_xyz, delta_tool_rotvec):
    """
    home_pose: UR TCP pose, [x, y, z, rx, ry, rz]，base 坐标系表达
    delta_tool_xyz: 工具坐标系下的平移增量，单位 m
    delta_tool_rotvec: 工具坐标系下的姿态增量，单位 rad，旋转向量形式
    return: target_pose，base 坐标系下的 UR TCP pose
    """
    home_pose = np.asarray(home_pose, dtype=float)

    R_base_tool_home = R.from_rotvec(home_pose[3:6])

    delta_tool_xyz = np.asarray(delta_tool_xyz, dtype=float)
    delta_tool_rotvec = np.asarray(delta_tool_rotvec, dtype=float)

    delta_base_xyz = R_base_tool_home.as_matrix() @ delta_tool_xyz

    # 右乘表示“在当前工具坐标系下施加一个姿态增量”
    R_delta_tool = R.from_rotvec(delta_tool_rotvec)
    R_base_tool_target = R_base_tool_home * R_delta_tool

    target_pose = home_pose.copy()
    target_pose[0:3] += delta_base_xyz
    target_pose[3:6] = R_base_tool_target.as_rotvec()

    return target_pose

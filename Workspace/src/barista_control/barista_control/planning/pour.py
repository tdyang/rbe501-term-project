"""Pour motions for a held pitcher (builds on planner.plan: IK + table check).

The pitcher is tilted about a horizontal axis through its spout lip, perpendicular
to the spout, so the lip and the stream stay put over the cup while it tips.
Frames follow planner.py: UR base, z = 0 at the table top.
"""
import numpy as np

from barista_control.model.kinematics import forward_kinematics
from barista_control.planning.planner import CARRY_HEIGHT, GRASP_HEIGHT, MOVE_TIME, plan

Z = np.array([0.0, 0.0, 1.0])


def rot(axis, angle):
    """Rotation matrix about a unit axis (Rodrigues)."""
    K = np.array([[0, -axis[2], axis[1]], [axis[2], 0, -axis[0]], [-axis[1], axis[0], 0]])
    return np.eye(3) + np.sin(angle) * K + (1 - np.cos(angle)) * K @ K


def tilt_about(T, pivot, axis, angle):
    """Pose T rigidly rotated by `angle` about the line through `pivot` along `axis`."""
    out = np.eye(4)
    R = rot(axis, angle)
    out[:3, :3], out[:3, 3] = R @ T[:3, :3], pivot + R @ (T[:3, 3] - pivot)
    return out


def spout_frame(T_tool, T_tool_pitcher, lip):
    """(lip position, tilt axis) in base for the current tool pose. The axis is
    perpendicular to the pitcher axis and the spout (horizontal when upright); tilting
    by +angle lowers the spout. Taken from the pitcher's own axes, so it does not flip
    once the pitcher is tilted past 90 deg (tipping back then really tips back)."""
    T_p = T_tool @ T_tool_pitcher
    p_lip = (T_p @ np.r_[lip, 1])[:3]
    axis = np.cross(T_p[:3, 2], T_p[:3, :3] @ np.r_[lip[:2], 0.0])
    return p_lip, axis / np.linalg.norm(axis)


def over_cup(cup, rim, clearance, T_tool_pitcher, lip, start):
    """Carry the held pitcher (upright) so its lip is straight above the cup center and
    its bottom `clearance` above the cup rim (the lip is closer to the pitcher axis than
    the two radii, so lowering the lip to the rim drives the body into the cup):
    across at carry height, then down. Tilting about the lip then lifts the body away."""
    T = forward_kinematics(start)
    p_lip, _ = spout_frame(T, T_tool_pitcher, lip)
    offset = T[:3, 3] - p_lip                        # tool relative to the lip
    target, high = T.copy(), T.copy()
    target[:3, 3] = np.r_[cup[:2], cup[2] + rim + clearance + lip[2]] + offset
    high[:3, 3] = np.r_[target[:2, 3], max(target[2, 3], CARRY_HEIGHT)]
    return plan([high, target], [0.8 * MOVE_TIME, 1.5], start, hang=GRASP_HEIGHT)


def pour(angle, seconds, T_tool_pitcher, lip, start, steps=20):
    """Tilt from the current pose to `angle` [rad] about the spout lip."""
    T = forward_kinematics(start)
    p_lip, axis = spout_frame(T, T_tool_pitcher, lip)
    poses = [tilt_about(T, p_lip, axis, angle * k / steps) for k in range(1, steps + 1)]
    return plan(poses, [seconds / steps] * steps, start, hang=GRASP_HEIGHT)

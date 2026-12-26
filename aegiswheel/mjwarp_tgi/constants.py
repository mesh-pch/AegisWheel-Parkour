"""Shared physics, geometry, and symmetry constants for AegisW-16."""

from __future__ import annotations

from aegiswheel.robot_cfg import (
    CANONICAL_JOINT_NAMES,
    DEFAULT_JOINT_POS_DICT,
    LEG_ACTION_SCALE,
    LEG_EFFORT_LIMIT_NM,
    LEG_JOINT_INDICES,
    LEG_KD,
    LEG_KP,
    WHEEL_ACTION_VEL_SCALE,
    WHEEL_EFFORT_LIMIT_NM,
    WHEEL_JOINT_INDICES,
    WHEEL_KD,
    WHEEL_RADIUS_M,
)

NUM_J = 16
NUM_LEG_J = 12
NUM_WHEEL_J = 4
NUM_FEET = 4

# State vector S = (p[3], quat_wxyz[4], v_w[3], w_w[3], q[16], qd[16]) -> 45 dims
STATE_DIM = 3 + 4 + 3 + 3 + NUM_J + NUM_J

# Hardware joint-position target clamp [FR, FL, RR, RL] x (hip, thigh, calf)
HW_LEG_LO = (-0.50, -2.00, -2.72) * 4
HW_LEG_HI = (0.50, 3.50, -0.70) * 4

FOOT_BODIES = ("FR_wheel_link", "FL_wheel_link", "RR_wheel_link", "RL_wheel_link")
SHANK_BODIES = ("FR_calf_link", "FL_calf_link", "RR_calf_link", "RL_calf_link")
THIGH_BODIES = ("FR_thigh_link", "FL_thigh_link", "RR_thigh_link", "RL_thigh_link")
BASE_BODY = "base_link"

CONTACT_BODIES = FOOT_BODIES + SHANK_BODIES + THIGH_BODIES + (BASE_BODY,)
NUM_CB = len(CONTACT_BODIES)

# Tire center lateral offset in each wheel_link local frame: [FR(-y), FL(+y), RR(-y), RL(+y)]
TIRE_LOCAL_OFFSETS = (
    (0.0, -0.041, 0.0),
    (0.0, +0.041, 0.0),
    (0.0, -0.041, 0.0),
    (0.0, +0.041, 0.0),
)
FOOT_RADIUS = float(WHEEL_RADIUS_M)

# Domain randomization context vector xi (8 dims)
XI_DIM = 8


def nominal_q_list() -> list[float]:
    q = []
    for name in CANONICAL_JOINT_NAMES:
        if "_hip_joint" in name:
            q.append(float(DEFAULT_JOINT_POS_DICT[".*_hip_joint"]))
        elif "_thigh_joint" in name:
            q.append(float(DEFAULT_JOINT_POS_DICT[".*_thigh_joint"]))
        elif "_calf_joint" in name:
            q.append(float(DEFAULT_JOINT_POS_DICT[".*_calf_joint"]))
        else:
            q.append(float(DEFAULT_JOINT_POS_DICT[".*_wheel_joint"]))
    return q


# Left-right mirror index permutations in canonical 16-DOF order
MIRROR_JOINT_PERM = (4, 5, 6, 7, 0, 1, 2, 3, 12, 13, 14, 15, 8, 9, 10, 11)
MIRROR_JOINT_SIGN = (-1.0, 1.0, 1.0, 1.0, -1.0, 1.0, 1.0, 1.0, -1.0, 1.0, 1.0, 1.0, -1.0, 1.0, 1.0, 1.0)
MIRROR_LEG_PERM = (3, 4, 5, 0, 1, 2, 9, 10, 11, 6, 7, 8)
MIRROR_LEG_SIGN = (-1.0, 1.0, 1.0, -1.0, 1.0, 1.0, -1.0, 1.0, 1.0, -1.0, 1.0, 1.0)
MIRROR_FOOT_PERM = (1, 0, 3, 2)

__all__ = [
    "CANONICAL_JOINT_NAMES",
    "LEG_ACTION_SCALE",
    "LEG_EFFORT_LIMIT_NM",
    "LEG_JOINT_INDICES",
    "LEG_KD",
    "LEG_KP",
    "WHEEL_ACTION_VEL_SCALE",
    "WHEEL_EFFORT_LIMIT_NM",
    "WHEEL_JOINT_INDICES",
    "WHEEL_KD",
    "WHEEL_RADIUS_M",
    "NUM_J",
    "NUM_LEG_J",
    "NUM_WHEEL_J",
    "NUM_FEET",
    "STATE_DIM",
    "HW_LEG_LO",
    "HW_LEG_HI",
    "FOOT_BODIES",
    "SHANK_BODIES",
    "THIGH_BODIES",
    "BASE_BODY",
    "CONTACT_BODIES",
    "NUM_CB",
    "TIRE_LOCAL_OFFSETS",
    "FOOT_RADIUS",
    "XI_DIM",
    "nominal_q_list",
    "MIRROR_JOINT_PERM",
    "MIRROR_JOINT_SIGN",
    "MIRROR_LEG_PERM",
    "MIRROR_LEG_SIGN",
    "MIRROR_FOOT_PERM",
]

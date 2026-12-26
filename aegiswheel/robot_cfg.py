"""AegisW-16 16-DOF wheeled-legged quadruped configuration.

Canonical joint order (FR, FL, RR, RL x [hip, thigh, calf, wheel]):
    0..3:   FR_hip_joint, FR_thigh_joint, FR_calf_joint, FR_wheel_joint
    4..7:   FL_hip_joint, FL_thigh_joint, FL_calf_joint, FL_wheel_joint
    8..11:  RR_hip_joint, RR_thigh_joint, RR_calf_joint, RR_wheel_joint
    12..15: RL_hip_joint, RL_thigh_joint, RL_calf_joint, RL_wheel_joint

Actuator model (50 Hz policy, 200-500 Hz PD inner loop):
    - 12 leg joints: position PD, Kp=40.0, Kd=1.0, q_des = q_nom + 0.25 * a_leg
    - 4 wheel joints: velocity PD, Kp=0.0, Kd=0.5, qd_des = 10.0 * a_wheel
"""

from __future__ import annotations

CANONICAL_LEG_PREFIXES: tuple[str, ...] = ("FR", "FL", "RR", "RL")

CANONICAL_JOINT_NAMES: tuple[str, ...] = (
    "FR_hip_joint",
    "FR_thigh_joint",
    "FR_calf_joint",
    "FR_wheel_joint",
    "FL_hip_joint",
    "FL_thigh_joint",
    "FL_calf_joint",
    "FL_wheel_joint",
    "RR_hip_joint",
    "RR_thigh_joint",
    "RR_calf_joint",
    "RR_wheel_joint",
    "RL_hip_joint",
    "RL_thigh_joint",
    "RL_calf_joint",
    "RL_wheel_joint",
)

LEG_JOINT_INDICES: tuple[int, ...] = (0, 1, 2, 4, 5, 6, 8, 9, 10, 12, 13, 14)
WHEEL_JOINT_INDICES: tuple[int, ...] = (3, 7, 11, 15)
ABAD_JOINT_INDICES: tuple[int, ...] = (0, 4, 8, 12)
HIP_KNEE_JOINT_INDICES: tuple[int, ...] = (1, 2, 5, 6, 9, 10, 13, 14)

CANONICAL_FOOT_BODY_NAMES: tuple[str, ...] = (
    "FR_wheel_link",
    "FL_wheel_link",
    "RR_wheel_link",
    "RL_wheel_link",
)

UNDESIRED_CONTACT_BODY_NAMES: tuple[str, ...] = (
    "base_link",
    "FR_hip_link",
    "FR_thigh_link",
    "FR_calf_link",
    "FL_hip_link",
    "FL_thigh_link",
    "FL_calf_link",
    "RR_hip_link",
    "RR_thigh_link",
    "RR_calf_link",
    "RL_hip_link",
    "RL_thigh_link",
    "RL_calf_link",
)

WHEEL_RADIUS_M: float = 0.080
NOMINAL_STANDING_HEIGHT_M: float = 0.365

DEFAULT_JOINT_POS_DICT: dict[str, float] = {
    ".*_hip_joint": 0.0,
    ".*_thigh_joint": 0.8,
    ".*_calf_joint": -1.5,
    ".*_wheel_joint": 0.0,
}

LEG_POS_LIMIT_LOW: tuple[float, ...] = (-0.4887, -1.1519, -2.65)
LEG_POS_LIMIT_HIGH: tuple[float, ...] = (0.4887, 2.967, -0.602)
LEG_EFFORT_LIMIT_NM: float = 75.0
LEG_VEL_LIMIT_RAD_S: float = 23.0
WHEEL_EFFORT_LIMIT_NM: float = 11.0
WHEEL_VEL_LIMIT_RAD_S: float = 178.0

LEG_KP: float = 40.0
LEG_KD: float = 1.0
LEG_ACTION_SCALE: float = 0.25
WHEEL_KP: float = 0.0
WHEEL_KD: float = 0.5
WHEEL_ACTION_VEL_SCALE: float = 10.0

__all__ = [
    "CANONICAL_LEG_PREFIXES",
    "CANONICAL_JOINT_NAMES",
    "LEG_JOINT_INDICES",
    "WHEEL_JOINT_INDICES",
    "ABAD_JOINT_INDICES",
    "HIP_KNEE_JOINT_INDICES",
    "CANONICAL_FOOT_BODY_NAMES",
    "UNDESIRED_CONTACT_BODY_NAMES",
    "WHEEL_RADIUS_M",
    "NOMINAL_STANDING_HEIGHT_M",
    "DEFAULT_JOINT_POS_DICT",
    "LEG_POS_LIMIT_LOW",
    "LEG_POS_LIMIT_HIGH",
    "LEG_EFFORT_LIMIT_NM",
    "LEG_VEL_LIMIT_RAD_S",
    "WHEEL_EFFORT_LIMIT_NM",
    "WHEEL_VEL_LIMIT_RAD_S",
    "LEG_KP",
    "LEG_KD",
    "LEG_ACTION_SCALE",
    "WHEEL_KP",
    "WHEEL_KD",
    "WHEEL_ACTION_VEL_SCALE",
]

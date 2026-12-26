"""Independent MuJoCo Sim2Sim Verification for AegisW-16 AegisWheel-Parkour.

Evaluates a Pure-GRU visual student policy (``.onnx`` or PyTorch ``.pt``) via
``StudentPolicyRunner`` inside an independent physics engine (MuJoCo, 500 Hz PD loop).

Features:
- Loads ``assets/urdf/aegisw16.urdf`` with exact joint limits, armature,
  friction, self-collisions, and 500 Hz torque PD loop (legs Kp=40/Kd=1.0, wheels Kp=0/Kd=0.5).
- Native MuJoCo 3D obstacle courses covering all target industrial scenarios:
  flat+curbs, solid stairs (20/25 cm), hollow open-riser stairs (22 cm), thin rodent
  barriers (35/48 cm), high platform climbs (55/65 cm), 35 cm deep gaps, and chained combos.
- True calibrated wide-FOV stereo depth ray-cast inside MuJoCo (``mj_multiRay``) with front
  leg/wheel self-occlusion, realistic stereo flying pixels, 120 ms async stereo lag (16.7 Hz),
  and 100 ms async drifted external odometry lag (25 Hz) + kinematic forward-prop bridging.
- Optional 3.0 s forced mid-obstacle stationary pause (``--test-pause``) verifying zero
  terrain forgetting (``GRU |dh| == 0``) in MuJoCo Sim2Sim.
- Offscreen EGL MuJoCo 3D chase-cam + perception HUD H.264 MP4 video recording.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import subprocess
import sys
import threading
import time
from collections import deque
from dataclasses import dataclass
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

# Auto-select headless EGL backend when running --web or --record-video without an X11 DISPLAY.
if "--gui" not in sys.argv and ("--web" in sys.argv or "--record-video" in sys.argv) and not os.environ.get("DISPLAY"):
    os.environ.setdefault("MUJOCO_GL", "egl")

import cv2
import mujoco
import numpy as np

from aegiswheel import DEFAULT_CALIB_PATH, DEFAULT_URDF_PATH
from aegiswheel.calibration import load_stereo_calibration
from aegiswheel.rl.policy_runner import StudentPolicyRunner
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
)


ALL_COURSES: tuple[str, ...] = (
    "flat_curbs",
    "crawl_50cm",
    "solid_stairs_12",
    "solid_stairs_15",
    "solid_stairs_18",
    "solid_stairs_20",
    "solid_stairs_24",
    "solid_stairs_27",
    "solid_stairs_30",
    "stairs_mixed_10_30",
    "solid_stairs_15step_up",
    "solid_stairs_15step_down",
    "hollow_stairs_22",
    "hollow_stairs_15step_up",
    "tilted_stairs_20",
    "stairs_narrow_22cm",
    "stairs_wide_50cm",
    "spiral_stairs_solid",
    "spiral_stairs_hollow",
    "spiral_tight_solid",
    "spiral_tight_hollow",
    "slope_up_24deg",
    "slope_down_24deg",
    "boulder_road",
    "gravel_road",
    "sand_dunes",
    "rodent_barrier_35",
    "rodent_barrier_48",
    "high_platform_55",
    "high_platform_65",
    "gap_35",
    "gap_50",
    "balance_beam_30cm",
    "balance_beam_25cm",
    "balance_beam_20cm",
    "plum_blossom_piles",
    "plum_blossom_hard",
    "combo_industrial",
    "avoid_pillars_65cm",
    "avoid_dynamic_obstacles",
    "avoid_high_wall_stop",
)

# Spiral staircase geometry constants (wide 135-deg AND tight 180-deg industrial spiral)
_SPIRAL_PARAMS: dict[str, tuple[float, float, float, float]] = {
    # course: (cx, cy, r_mid, total_arc_deg)
    "spiral_stairs_solid": (1.6, 1.9, 1.9, 135.0),
    "spiral_stairs_hollow": (1.6, 1.9, 1.9, 135.0),
    "spiral_tight_solid": (2.0, 1.25, 1.25, 180.0),
    "spiral_tight_hollow": (2.0, 1.25, 1.25, 180.0),
}
_SPIRAL_START_TH = -0.5 * math.pi  # tangent +X at y = 0


def _spiral_arc_progress_and_steering(
    base_pos: np.ndarray, yaw: float, cmd_vx: float, course: str = "spiral_stairs_solid"
) -> tuple[float, float, float]:
    """Compute (arc_progress_m, wz_cmd, radial_err_m) along a wide or tight spiral staircase."""
    cx, cy, r_mid, arc_deg = _SPIRAL_PARAMS.get(course, (1.6, 1.9, 1.9, 135.0))
    total_arc = math.radians(arc_deg)
    x, y = float(base_pos[0]), float(base_pos[1])
    if x < cx and y < 0.65 * r_mid:
        arc_m = max(0.0, x)
        wz = float(np.clip(-0.8 * yaw - 0.35 * y, -0.5, 0.5))
        return arc_m, wz, abs(y)
    dx, dy = x - cx, y - cy
    r = math.hypot(dx, dy)
    th = math.atan2(dy, dx)
    dth = th - _SPIRAL_START_TH
    while dth < -0.5 * math.pi:
        dth += 2.0 * math.pi
    while dth > 1.5 * math.pi:
        dth -= 2.0 * math.pi
    if arc_deg >= 175.0:
        clamped_dth = max(0.0, min(dth, total_arc))
        exit_extra = max(0.0, cx - x) if (dth > total_arc - 0.15 and x < cx) else 0.0
        arc_m = cx + r_mid * clamped_dth + exit_extra
    else:
        arc_m = cx + r_mid * max(0.0, dth)

    if arc_deg >= 175.0 and dth > total_arc - 0.08:
        # Exit straight deck along -X (yaw = pi, y = 2 * r_mid)
        y_exit = cy + r_mid
        tangent_yaw = math.pi + float(np.clip(0.65 * (y - y_exit), -0.45, 0.45))
        yaw_err = math.atan2(math.sin(tangent_yaw - yaw), math.cos(tangent_yaw - yaw))
        wz = float(np.clip(1.4 * yaw_err, -0.95, 0.95))
        return arc_m, wz, abs(y - y_exit)

    r_err = r - r_mid
    tangent_yaw = th + 0.5 * math.pi + float(np.clip(0.65 * r_err, -0.45, 0.45))
    yaw_err = math.atan2(math.sin(tangent_yaw - yaw), math.cos(tangent_yaw - yaw))
    wz_ff = cmd_vx / r_mid
    wz = float(np.clip(wz_ff + 1.4 * yaw_err, -1.05, 1.05))
    return arc_m, wz, abs(r_err)


@dataclass
class CourseResult:
    course: str
    success: bool
    max_fwd_m: float
    target_dist_m: float
    duration_s: float
    terminated_reason: str
    mean_cmd_vx: float
    mean_act_vx: float
    mean_pause_dh: float
    mean_onnx_ms: float


def _nominal_q_canon() -> np.ndarray:
    q = np.zeros(16, dtype=np.float32)
    for i, name in enumerate(CANONICAL_JOINT_NAMES):
        if "_hip_joint" in name:
            q[i] = DEFAULT_JOINT_POS_DICT[".*_hip_joint"]
        elif "_thigh_joint" in name:
            q[i] = DEFAULT_JOINT_POS_DICT[".*_thigh_joint"]
        elif "_calf_joint" in name:
            q[i] = DEFAULT_JOINT_POS_DICT[".*_calf_joint"]
        else:
            q[i] = DEFAULT_JOINT_POS_DICT[".*_wheel_joint"]
    return q


def _quat_wxyz_to_xyzw(q_wxyz: np.ndarray) -> np.ndarray:
    return np.array([q_wxyz[1], q_wxyz[2], q_wxyz[3], q_wxyz[0]], dtype=np.float32)


def _quat_wxyz_to_rot(q_wxyz: np.ndarray) -> np.ndarray:
    R = np.zeros(9, dtype=np.float64)
    mujoco.mju_quat2Mat(R, np.asarray(q_wxyz, dtype=np.float64))
    return R.reshape(3, 3)


def _add_box(
    worldbody,
    name: str,
    x0: float,
    x1: float,
    y0: float,
    y1: float,
    z0: float,
    z1: float,
    rgba: tuple[float, float, float, float],
    friction: tuple[float, float, float] = (0.95, 0.005, 0.0001),
) -> None:
    cx, cy, cz = 0.5 * (x0 + x1), 0.5 * (y0 + y1), 0.5 * (z0 + z1)
    hx, hy, hz = 0.5 * abs(x1 - x0), 0.5 * abs(y1 - y0), 0.5 * abs(z1 - z0)
    if hx < 1e-4 or hy < 1e-4 or hz < 1e-4:
        return
    g = worldbody.add_geom()
    g.name = name
    g.type = mujoco.mjtGeom.mjGEOM_BOX
    g.pos = [cx, cy, cz]
    g.size = [hx, hy, hz]
    g.rgba = list(rgba)
    g.friction = list(friction)
    g.contype = 1
    g.conaffinity = 1


def _add_rot_box(
    worldbody,
    name: str,
    center: tuple[float, float, float],
    half_extents: tuple[float, float, float],
    yaw_rad: float,
    rgba: tuple[float, float, float, float],
    friction: tuple[float, float, float] = (0.95, 0.005, 0.0001),
) -> None:
    g = worldbody.add_geom()
    g.name = name
    g.type = mujoco.mjtGeom.mjGEOM_BOX
    g.pos = list(center)
    g.size = list(half_extents)
    g.quat = [math.cos(0.5 * yaw_rad), 0.0, 0.0, math.sin(0.5 * yaw_rad)]  # MuJoCo wxyz
    g.rgba = list(rgba)
    g.friction = list(friction)
    g.contype = 1
    g.conaffinity = 1


def build_mujoco_course(course: str, urdf_path: Path = DEFAULT_URDF_PATH) -> tuple[mujoco.MjModel, float, float]:
    """Build an independent MuJoCo 3.12 model containing AegisW-16 + 3D course.

    Returns ``(model, start_z, target_dist_m)``.
    """
    urdf_text = urdf_path.read_text(encoding="utf-8")
    meshes_dir = str(urdf_path.parent.parent / "meshes") + "/"
    spec = mujoco.MjSpec.from_string(urdf_text.replace("../meshes/", meshes_dir))

    # Add freejoint to base_link (preserving parent-child self-collision filtering)
    spec.worldbody.first_body().add_freejoint()

    # Align joint armature & frictionloss with robot_cfg.py / real AegisW-16 gearbox inertia
    for jnt in spec.joints:
        if jnt.name.endswith("_wheel_joint"):
            jnt.armature = 0.005
            jnt.frictionloss = 0.01
        elif any(jnt.name.endswith(s) for s in ("_hip_joint", "_thigh_joint", "_calf_joint")):
            jnt.armature = 0.01
            jnt.frictionloss = 0.02

    # Visual aesthetics for crisp offscreen EGL video
    spec.visual.headlight.ambient = [0.42, 0.44, 0.48]
    spec.visual.headlight.diffuse = [0.65, 0.65, 0.65]
    spec.visual.headlight.specular = [0.2, 0.2, 0.2]
    spec.visual.global_.offwidth = 1280
    spec.visual.global_.offheight = 960

    wb = spec.worldbody
    W = 2.0  # corridor half-width (4 m total corridor)
    start_z = 0.0
    target_dist_m = 6.5

    # Helper colors
    c_floor = (0.72, 0.74, 0.77, 1.0)
    c_stair = (0.82, 0.44, 0.20, 1.0)
    c_stair2 = (0.72, 0.36, 0.16, 1.0)
    c_hollow = (0.86, 0.52, 0.18, 1.0)
    c_barrier = (0.85, 0.22, 0.18, 1.0)
    c_plat = (0.74, 0.60, 0.28, 1.0)
    c_pit = (0.28, 0.31, 0.36, 1.0)

    def add_ground_plane(z: float = 0.0) -> None:
        # Use a solid box slab instead of mjGEOM_PLANE so MuJoCo's mj_multiRay
        # broad-phase (which uses rbound=0 on planes) never culls ground rays past x > 4.5 m!
        _add_box(wb, "ground_slab", -6.0, 26.0, -8.0, 8.0, z - 0.25, z, c_floor)

    if course == "flat_curbs":
        add_ground_plane(0.0)
        _add_box(wb, "curb_1", 1.8, 3.2, -W, W, 0.0, 0.10, c_plat)
        _add_box(wb, "curb_2", 4.5, 6.2, -W, W, 0.0, 0.15, c_stair)
        target_dist_m = 7.0

    elif course == "crawl_50cm":
        # 50 cm clearance low tunnel (1.8 m long) + 48 cm overhead beam (0.9 m long)
        add_ground_plane(0.0)
        c_roof = (0.34, 0.56, 0.78, 1.0)
        # Tunnel 1: exact 50 cm vertical gap, 1.8 m continuous crawl length
        _add_box(wb, "tunnel_roof", 1.8, 3.6, -W, W, 0.50, 0.80, c_roof)
        _add_box(wb, "tunnel_wall_L", 1.8, 3.6, W - 0.30, W, 0.0, 0.50, c_pit)
        _add_box(wb, "tunnel_wall_R", 1.8, 3.6, -W, -W + 0.30, 0.0, 0.50, c_pit)
        # Beam 2: 48 cm vertical gap, 0.9 m length
        _add_box(wb, "beam_roof", 4.8, 5.7, -W, W, 0.48, 0.78, c_roof)
        _add_box(wb, "beam_wall_L", 4.8, 5.7, W - 0.25, W, 0.0, 0.48, c_pit)
        _add_box(wb, "beam_wall_R", 4.8, 5.7, -W, -W + 0.25, 0.0, 0.48, c_pit)
        target_dist_m = 6.8

    elif course in (
        "solid_stairs_12",
        "solid_stairs_15",
        "solid_stairs_18",
        "solid_stairs_20",
        "solid_stairs_24",
        "solid_stairs_25",
        "solid_stairs_27",
        "solid_stairs_30",
    ):
        add_ground_plane(0.0)
        step_h = float(course.split("_")[-1]) / 100.0
        tread = 0.30 if step_h <= 0.24 else 0.33
        n_steps = 4
        x = 1.6
        for i in range(n_steps):
            h_top = (i + 1) * step_h
            _add_box(wb, f"up_{i}", x, x + tread, -W, W, 0.0, h_top, c_stair if i % 2 == 0 else c_stair2)
            x += tread
        # Top plateau
        h_plat = n_steps * step_h
        plat_len = 1.8
        _add_box(wb, "plateau", x, x + plat_len, -W, W, 0.0, h_plat, c_plat)
        x += plat_len
        # Descending stairs
        for i in range(n_steps):
            h_top = (n_steps - 1 - i) * step_h
            if h_top > 0.01:
                _add_box(wb, f"dn_{i}", x, x + tread, -W, W, 0.0, h_top, c_stair if i % 2 == 0 else c_stair2)
            x += tread
        target_dist_m = x + 0.6

    elif course == "stairs_mixed_10_30":
        # Progressive multi-height staircase covering 10, 12, 15, 18, 20, 24, 27, 30 cm!
        add_ground_plane(0.0)
        up_h = (0.10, 0.12, 0.15, 0.18, 0.20, 0.24, 0.27, 0.30)
        tread = 0.32
        x = 1.6
        z = 0.0
        for i, dh in enumerate(up_h):
            z += dh
            _add_box(wb, f"mix_up_{i}", x, x + tread, -W, W, 0.0, z, c_stair if i % 2 == 0 else c_stair2)
            x += tread
        plat_len = 1.6
        _add_box(wb, "mix_plat", x, x + plat_len, -W, W, 0.0, z, c_plat)
        x += plat_len
        for i, dh in enumerate(reversed(up_h)):
            z = max(0.0, z - dh)
            if z > 0.01:
                _add_box(wb, f"mix_dn_{i}", x, x + tread, -W, W, 0.0, z, c_stair if i % 2 == 0 else c_stair2)
            x += tread
        target_dist_m = x + 0.6

    elif course == "hollow_stairs_22":
        add_ground_plane(0.0)
        step_h = 0.22
        tread = 0.28
        slab_t = 0.04  # thin 4 cm open-riser floating planks!
        n_steps = 4
        x = 1.6
        for i in range(n_steps):
            h_top = (i + 1) * step_h
            _add_box(wb, f"h_up_{i}", x, x + tread, -W, W, h_top - slab_t, h_top, c_hollow)
            x += tread
        h_plat = n_steps * step_h
        plat_len = 1.8
        _add_box(wb, "h_plat", x, x + plat_len, -W, W, h_plat - 0.06, h_plat, c_plat)
        # Side stringers outside corridor for visual support
        _add_box(wb, "str_L", 1.6, x + plat_len + n_steps * tread, W - 0.06, W + 0.06, 0.0, h_plat, c_pit)
        _add_box(wb, "str_R", 1.6, x + plat_len + n_steps * tread, -W - 0.06, -W + 0.06, 0.0, h_plat, c_pit)
        x += plat_len
        for i in range(n_steps):
            h_top = (n_steps - 1 - i) * step_h
            if h_top > 0.01:
                _add_box(wb, f"h_dn_{i}", x, x + tread, -W, W, h_top - slab_t, h_top, c_hollow)
            x += tread
        target_dist_m = x + 0.6

    elif course == "tilted_stairs_20":
        # 20 cm stairs with 7 deg cross-slope (roll tilt) + 12 deg yaw-skewed risers
        add_ground_plane(0.0)
        step_h = 0.20
        tread = 0.30
        n_steps = 4
        n_strips = 8
        strip_w = (2.0 * W) / float(n_strips)
        roll_tan = math.tan(math.radians(7.0))
        yaw_tan = math.tan(math.radians(12.0))
        plat_len = 1.6
        for s_idx in range(n_strips):
            sy0 = -W + s_idx * strip_w
            sy1 = sy0 + strip_w
            yc = 0.5 * (sy0 + sy1)
            dz_r = float(np.clip(yc * roll_tan, -0.20, 0.20))
            dx_y = float(np.clip(yc * yaw_tan, -0.28, 0.28))
            x = 1.8 + dx_y
            for i in range(n_steps):
                h_top = max(0.03, (i + 1) * step_h + dz_r)
                _add_box(wb, f"ts_up_{s_idx}_{i}", x, x + tread, sy0, sy1, 0.0, h_top, c_stair if i % 2 == 0 else c_stair2)
                x += tread
            h_plat = max(0.05, n_steps * step_h + dz_r)
            _add_box(wb, f"ts_plat_{s_idx}", x, x + plat_len, sy0, sy1, 0.0, h_plat, c_plat)
            x += plat_len
            for i in range(n_steps):
                h_base = (n_steps - 1 - i) * step_h
                h_top = max(0.0, h_base + dz_r) if h_base > 0.01 else 0.0
                if h_top > 0.01:
                    _add_box(wb, f"ts_dn_{s_idx}_{i}", x, x + tread, sy0, sy1, 0.0, h_top, c_stair if i % 2 == 0 else c_stair2)
                x += tread
        target_dist_m = 1.8 + 2 * n_steps * tread + plat_len + 0.6

    elif course in ("solid_stairs_15step_up", "solid_stairs_15step_down", "hollow_stairs_15step_up"):
        # True 15-step continuous long staircase (15 x 18 cm = 2.70 m climb/descent!)
        add_ground_plane(0.0)
        step_h = 0.18
        tread = 0.29
        n_steps = 15
        total_h = n_steps * step_h
        is_down = course == "solid_stairs_15step_down"
        is_hollow = course == "hollow_stairs_15step_up"
        if is_down:
            start_z = total_h
            _add_box(wb, "ld_start", -1.6, 1.8, -W, W, 0.0, total_h, c_plat)
            x = 1.8
            for i in range(n_steps):
                h_top = max(0.0, (n_steps - 1 - i) * step_h)
                if h_top > 0.01:
                    _add_box(wb, f"ld_{i}", x, x + tread, -W, W, 0.0, h_top, c_stair if i % 2 == 0 else c_stair2)
                x += tread
            target_dist_m = x + 1.0
        else:
            x = 1.8
            for i in range(n_steps):
                h_top = (i + 1) * step_h
                if is_hollow:
                    _add_box(wb, f"lh_{i}", x, x + tread, -W + 0.15, W - 0.15, h_top - 0.038, h_top, c_hollow)
                    _add_box(wb, f"lhs1_{i}", x, x + tread, -W, -W + 0.15, 0.0, h_top, c_stair2)
                    _add_box(wb, f"lhs2_{i}", x, x + tread, W - 0.15, W, 0.0, h_top, c_stair2)
                else:
                    _add_box(wb, f"lu_{i}", x, x + tread, -W, W, 0.0, h_top, c_stair if i % 2 == 0 else c_stair2)
                x += tread
            _add_box(wb, "lu_top", x, x + 2.5, -W, W, (total_h - 0.06) if is_hollow else 0.0, total_h, c_plat)
            target_dist_m = x + 1.2

    elif course in ("spiral_stairs_solid", "spiral_stairs_hollow", "spiral_tight_solid", "spiral_tight_hollow"):
        # True 3D curved spiral staircase (135-deg wide OR 180-deg tight r_in=0.55m industrial spiral; solid OR hollow!)
        add_ground_plane(0.0)
        is_hollow = "hollow" in course
        is_tight = "tight" in course
        cx, cy, r_mid, total_arc_deg = _SPIRAL_PARAMS[course]
        step_h = 0.18
        n_steps = 12 if is_tight else 9
        dth = math.radians(total_arc_deg / float(n_steps))
        corridor_w = 1.40 if is_tight else 2.0
        r_core = 0.52 if is_tight else 0.85

        cyl = wb.add_geom()
        cyl.name = "spiral_core"
        cyl.type = mujoco.mjtGeom.mjGEOM_CYLINDER
        cyl.pos = [cx, cy, 0.5 * (n_steps * step_h + 0.4)]
        cyl.size = [r_core, 0.5 * (n_steps * step_h + 0.4), 0.0]
        cyl.rgba = list(c_pit)
        cyl.contype = 1
        cyl.conaffinity = 1

        for i in range(n_steps):
            th_mid = _SPIRAL_START_TH + (i + 0.5) * dth
            cx_s = cx + r_mid * math.cos(th_mid)
            cy_s = cy + r_mid * math.sin(th_mid)
            h_top = (i + 1) * step_h
            arc_chord = r_mid * dth
            tang_d = (arc_chord * 1.10) if not is_hollow else (arc_chord * 0.92)
            if is_hollow:
                slab_t = 0.038
                z0, z1 = h_top - slab_t, h_top
                col = c_hollow
            else:
                z0, z1 = 0.0, h_top
                col = c_stair if i % 2 == 0 else c_stair2
            _add_rot_box(
                wb,
                f"sp_{i}",
                (cx_s, cy_s, 0.5 * (z0 + z1)),
                (0.5 * tang_d, 0.5 * corridor_w, 0.5 * (z1 - z0)),
                th_mid + 0.5 * math.pi,
                col,
            )

        th_end = _SPIRAL_START_TH + math.radians(total_arc_deg)
        h_plat = n_steps * step_h
        if is_tight:
            # Straight top exit deck along -X from x=cx down to x=-0.5
            y_exit = cy + r_mid
            z0 = (h_plat - 0.06) if is_hollow else 0.0
            _add_box(wb, "sp_exit_deck", -0.5, cx + 0.1, y_exit - 0.5 * corridor_w, y_exit + 0.5 * corridor_w, z0, h_plat, c_plat)
            target_dist_m = cx + r_mid * math.radians(total_arc_deg) + 1.0
        else:
            for j in range(3):
                th_p = th_end + (j + 0.5) * (0.45 / r_mid)
                cx_p = cx + r_mid * math.cos(th_p)
                cy_p = cy + r_mid * math.sin(th_p)
                z0 = (h_plat - 0.06) if is_hollow else 0.0
                _add_rot_box(
                    wb,
                    f"sp_plat_{j}",
                    (cx_p, cy_p, 0.5 * (z0 + h_plat)),
                    (0.32, 0.5 * corridor_w, 0.5 * (h_plat - z0)),
                    th_p + 0.5 * math.pi,
                    c_plat,
                )
            target_dist_m = cx + r_mid * math.radians(total_arc_deg) + 0.6

    elif course in ("rodent_barrier_35", "rodent_barrier_48"):
        add_ground_plane(0.0)
        bh = 0.35 if course == "rodent_barrier_35" else 0.48
        thick = 0.03  # 3 cm ultra-thin rodent barrier (挡鼠板)!
        _add_box(wb, "barrier_1", 2.0, 2.0 + thick, -W, W, 0.0, bh, c_barrier)
        _add_box(wb, "barrier_2", 5.0, 5.0 + thick, -W, W, 0.0, bh, c_barrier)
        target_dist_m = 6.5

    elif course == "high_platform_55":
        add_ground_plane(0.0)
        _add_box(wb, "high_plat", 2.0, 4.6, -W, W, 0.0, 0.55, c_plat)
        target_dist_m = 6.2

    elif course == "high_platform_65":
        # Realistic 65 cm non-vertical rocky/masonry bumpy embankment (凹凸高台) with staggered
        # protruding footholds, recessed pockets, and natural rough stone relief for climb-up & descent!
        add_ground_plane(0.0)
        c_rock1 = (0.50, 0.45, 0.39, 1.0)
        c_rock2 = (0.40, 0.36, 0.31, 1.0)
        c_rock3 = (0.58, 0.52, 0.45, 1.0)
        x_core0, x_core1 = 2.38, 4.65
        _add_box(wb, "hp65_core", x_core0, x_core1, -W, W, 0.0, 0.65, c_rock1, friction=(0.92, 0.005, 0.0001))
        # Multi-column staggered rugged bumpy front climbing face (~50-55 deg steep rough rock wall with 凹凸!)
        col_ys = np.linspace(-W, W, 7)
        # Deterministic natural masonry/rock relief pattern across 6 lateral bands
        front_specs = [
            # (reach_t1, h_t1, reach_t2, h_t2, reach_t3, h_t3)
            (0.54, 0.22, 0.35, 0.44, 0.17, 0.60),
            (0.44, 0.25, 0.28, 0.47, 0.13, 0.62),
            (0.57, 0.20, 0.38, 0.42, 0.19, 0.59),
            (0.47, 0.24, 0.31, 0.46, 0.14, 0.61),
            (0.55, 0.22, 0.36, 0.43, 0.18, 0.60),
            (0.45, 0.26, 0.29, 0.48, 0.13, 0.62),
        ]
        for ci, (r1, h1, r2, h2, r3, h3) in enumerate(front_specs):
            y0_c, y1_c = float(col_ys[ci]), float(col_ys[ci + 1])
            _add_box(wb, f"hp65_f1_{ci}", x_core0 - r1, x_core0 + 0.02, y0_c, y1_c, 0.0, h1, c_rock2 if ci % 2 == 0 else c_rock3, friction=(0.95, 0.005, 0.0001))
            _add_box(wb, f"hp65_f2_{ci}", x_core0 - r2, x_core0 + 0.02, y0_c, y1_c, 0.0, h2, c_rock3 if ci % 2 == 0 else c_rock1, friction=(0.95, 0.005, 0.0001))
            _add_box(wb, f"hp65_f3_{ci}", x_core0 - r3, x_core0 + 0.02, y0_c, y1_c, 0.0, h3, c_rock2, friction=(0.95, 0.005, 0.0001))
            # Subtle weathered stones on top deck (natural relief +/- 2.5 cm)
            if ci % 2 == 1:
                _add_box(wb, f"hp65_top_{ci}", x_core0 + 0.35 + 0.25 * (ci % 3), x_core0 + 0.95 + 0.25 * (ci % 3), y0_c + 0.04, y1_c - 0.04, 0.63, 0.675, c_rock3, friction=(0.92, 0.005, 0.0001))
            # Matching staggered uneven rocky descent ledges on rear exit face
            dr1 = r1 * 0.85
            dr2 = r2 * 0.82
            _add_box(wb, f"hp65_b1_{ci}", x_core1 - 0.02, x_core1 + dr1, y0_c, y1_c, 0.0, h1 + 0.02, c_rock2 if ci % 2 == 0 else c_rock3, friction=(0.95, 0.005, 0.0001))
            _add_box(wb, f"hp65_b2_{ci}", x_core1 - 0.02, x_core1 + dr2, y0_c, y1_c, 0.0, h2 + 0.02, c_rock3 if ci % 2 == 0 else c_rock1, friction=(0.95, 0.005, 0.0001))
        target_dist_m = 6.6

    elif course in ("stairs_narrow_22cm", "stairs_wide_50cm"):
        # Variable stair tread depth & stairwell corridor width!
        add_ground_plane(0.0)
        is_narrow = course == "stairs_narrow_22cm"
        step_h = 0.18
        tread = 0.22 if is_narrow else 0.50
        n_steps = 5 if is_narrow else 4
        half_w = 0.58 if is_narrow else W  # narrow 1.16 m stairwell vs wide 3.6 m plaza steps!
        x = 1.6
        for i in range(n_steps):
            ht = (i + 1) * step_h
            _add_box(wb, f"vw_up_{i}", x, x + tread, -half_w, half_w, 0.0, ht, c_stair if i % 2 == 0 else c_stair2)
            if is_narrow:
                _add_box(wb, f"vw_wl_{i}", x, x + tread, half_w, W, 0.0, ht + 0.45, c_pit)
                _add_box(wb, f"vw_wr_{i}", x, x + tread, -W, -half_w, 0.0, ht + 0.45, c_pit)
            x += tread
        h_plat = n_steps * step_h
        plat_len = 1.6
        _add_box(wb, "vw_plat", x, x + plat_len, -W, W, 0.0, h_plat, c_plat)
        x += plat_len
        for i in range(n_steps):
            ht = (n_steps - 1 - i) * step_h
            if ht > 0.01:
                _add_box(wb, f"vw_dn_{i}", x, x + tread, -half_w, half_w, 0.0, ht, c_stair if i % 2 == 0 else c_stair2)
                if is_narrow:
                    _add_box(wb, f"vw_dwl_{i}", x, x + tread, half_w, W, 0.0, ht + 0.45, c_pit)
                    _add_box(wb, f"vw_dwr_{i}", x, x + tread, -W, -half_w, 0.0, ht + 0.45, c_pit)
            x += tread
        target_dist_m = x + 0.6

    elif course in ("slope_up_24deg", "slope_down_24deg"):
        # Smooth continuous 24 deg uphill / downhill ramp (~6.0 m long, ~2.67 m vertical!)
        add_ground_plane(0.0)
        c_ramp = (0.52, 0.56, 0.50, 1.0)
        slope_rad = math.radians(24.0)
        ramp_len = 6.0
        z_top = ramp_len * math.tan(slope_rad)
        is_down = course == "slope_down_24deg"
        if is_down:
            start_z = z_top
            _add_box(wb, "sl_start", -1.6, 1.5, -W, W, 0.0, z_top, c_plat)
        # Build smooth tilted ramp slab via rotated box (exact planar ramp, zero staircase ripples!)
        x_start = 1.5
        mid_x = x_start + 0.5 * ramp_len
        mid_z = 0.5 * z_top
        slab_len = ramp_len / math.cos(slope_rad)
        slab_t = 0.16
        pitch = -slope_rad if not is_down else slope_rad  # Ry(pitch): +x -> +z when pitch < 0!
        g = wb.add_geom()
        g.name = "ramp_slab"
        g.type = mujoco.mjtGeom.mjGEOM_BOX
        g.pos = [mid_x, 0.0, mid_z - 0.5 * slab_t / math.cos(slope_rad)]
        g.size = [0.5 * slab_len + 0.08, W, 0.5 * slab_t]
        g.quat = [math.cos(0.5 * pitch), 0.0, math.sin(0.5 * pitch), 0.0]
        g.rgba = list(c_ramp)
        g.friction = [0.85, 0.005, 0.0001]
        g.contype = 1
        g.conaffinity = 1
        if not is_down:
            _add_box(wb, "sl_finish", x_start + ramp_len - 0.05, x_start + ramp_len + 2.8, -W, W, 0.0, z_top, c_plat)
        target_dist_m = x_start + ramp_len + 1.0

    elif course == "boulder_road":
        # Multi-scale small cobbles + medium stones + large tilted boulders (deterministic layout)
        add_ground_plane(0.0)
        rng_b = np.random.default_rng(307)
        c_s1 = (0.56, 0.54, 0.50, 1.0)
        c_s2 = (0.46, 0.44, 0.40, 1.0)
        tiers = [
            (48, (0.12, 0.24), (0.03, 0.07), 0.14),
            (28, (0.26, 0.46), (0.06, 0.13), 0.18),
            (14, (0.46, 0.78), (0.09, 0.17), 0.18),
        ]
        idx_s = 0
        for cnt_s, xy_r, z_r, mt in tiers:
            for _ in range(cnt_s):
                sx = float(rng_b.uniform(*xy_r))
                sy = float(rng_b.uniform(*xy_r))
                sz = float(rng_b.uniform(*z_r))
                rx = float(rng_b.uniform(1.3, 8.2))
                ry = float(rng_b.uniform(-W + 0.3, W - 0.3))
                yaw = float(rng_b.uniform(-math.pi, math.pi))
                _add_rot_box(
                    wb,
                    f"st_{idx_s}",
                    (rx, ry, 0.42 * sz - 0.01),
                    (0.5 * sx, 0.5 * sy, 0.5 * (sz + 0.03)),
                    yaw,
                    c_s1 if idx_s % 2 == 0 else c_s2,
                    friction=(0.75, 0.005, 0.0001),
                )
                idx_s += 1
        target_dist_m = 8.4

    elif course == "gravel_road":
        # Loose crushed-gravel & angular rubble road with low traction (mu=0.45)!
        add_ground_plane(0.0)
        rng_g = np.random.default_rng(308)
        c_gr = (0.60, 0.57, 0.51, 1.0)
        c_gr2 = (0.48, 0.46, 0.42, 1.0)
        # Bumpy gravel slabs along roadbed + 85 scattered angular crushed rocks
        for ix in range(28):
            bx = 1.2 + ix * 0.26
            for iy in range(6):
                by = -1.5 + iy * 0.60
                hz = float(rng_g.uniform(0.015, 0.055))
                _add_box(wb, f"grb_{ix}_{iy}", bx, bx + 0.27, by - 0.31, by + 0.31, -0.02, hz, c_gr, friction=(0.45, 0.005, 0.0001))
        for k in range(85):
            rx = float(rng_g.uniform(1.3, 8.3))
            ry = float(rng_g.uniform(-1.5, 1.5))
            sx = float(rng_g.uniform(0.08, 0.20))
            sy = float(rng_g.uniform(0.08, 0.20))
            sz = float(rng_g.uniform(0.03, 0.085))
            _add_rot_box(wb, f"grk_{k}", (rx, ry, 0.4 * sz), (0.5 * sx, 0.5 * sy, 0.5 * sz), float(rng_g.uniform(-3.14, 3.14)), c_gr2, friction=(0.42, 0.005, 0.0001))
        target_dist_m = 8.4

    elif course == "sand_dunes":
        # Soft undulating sand dunes & sunken ruts (low traction mu=0.36 + horizontal sand drag!)
        add_ground_plane(0.0)
        c_sd = (0.82, 0.72, 0.50, 1.0)
        c_sd2 = (0.76, 0.66, 0.44, 1.0)
        for ix in range(36):
            x0_s = 1.2 + ix * 0.20
            x1_s = x0_s + 0.22
            u = (x0_s - 1.2) / 7.2
            taper = math.sin(math.pi * min(1.0, max(0.0, u)))
            for iy in range(8):
                y0_s = -1.6 + iy * 0.40
                y1_s = y0_s + 0.42
                yc = 0.5 * (y0_s + y1_s)
                dune = 0.14 * math.sin(2.0 * math.pi * (x0_s - 1.2) / 2.2 + 0.4 * yc) + 0.06 * math.cos(2.0 * math.pi * (x0_s - 1.2) / 1.3 - 0.6 * yc)
                rut = -0.055 * (math.exp(-((yc - 0.26) / 0.20) ** 2) + math.exp(-((yc + 0.26) / 0.20) ** 2))
                zh = max(0.005, (dune + rut + 0.16) * taper)
                _add_box(wb, f"sd_{ix}_{iy}", x0_s, x1_s, y0_s, y1_s, -0.05, zh, c_sd if (ix + iy) % 2 == 0 else c_sd2, friction=(0.36, 0.006, 0.0001))
        target_dist_m = 8.4

    elif course in ("gap_35", "gap_50"):
        # Raised decks over a 0.85 m deep trench (35 cm stride gap OR 50 cm jumpable leap gap!)
        add_ground_plane(-0.85)
        gap_w = 0.35 if course == "gap_35" else 0.50
        _add_box(wb, "deck_0", -2.0, 2.0, -W, W, -0.85, 0.0, c_floor)
        _add_box(wb, "deck_1", 2.0 + gap_w, 4.9, -W, W, -0.85, 0.0, c_floor)
        _add_box(wb, "deck_2", 4.9 + gap_w, 12.0, -W, W, -0.85, 0.0, c_floor)
        target_dist_m = 6.8

    elif course == "combo_industrial":
        # Chained industrial course: 20 cm hollow stairs -> 35 cm gap -> 38 cm rodent barrier -> 52 cm platform!
        add_ground_plane(-0.85)
        _add_box(wb, "c_start", -2.0, 4.2, -W, W, -0.85, 0.0, c_floor)
        # 3 hollow stairs up (20 cm each) onto a 60 cm deck, then 3 hollow stairs down
        sh, tr, st = 0.20, 0.28, 0.04
        x = 1.4
        for i in range(3):
            ht = (i + 1) * sh
            _add_box(wb, f"c_hu_{i}", x, x + tr, -W, W, ht - st, ht, c_hollow)
            x += tr
        _add_box(wb, "c_hplat", x, x + 1.1, -W, W, 3 * sh - 0.06, 3 * sh, c_plat)
        x += 1.1
        for i in range(2):
            ht = (2 - i) * sh
            _add_box(wb, f"c_hd_{i}", x, x + tr, -W, W, ht - st, ht, c_hollow)
            x += tr
        # Landing deck + 35 cm deep gap
        _add_box(wb, "c_mid1", 4.2, 5.2, -W, W, -0.85, 0.0, c_floor)
        # Gap [5.2, 5.55]
        _add_box(wb, "c_mid2", 5.55, 13.0, -W, W, -0.85, 0.0, c_floor)
        # Thin 38 cm rodent barrier at x = 6.8
        _add_box(wb, "c_bar", 6.8, 6.83, -W, W, 0.0, 0.38, c_barrier)
        # 52 cm high platform at x = 8.4..10.4
        _add_box(wb, "c_plat", 8.4, 10.4, -W, W, 0.0, 0.52, c_plat)
        target_dist_m = 11.2

    elif course == "avoid_pillars_65cm":
        # Static >60 cm slalom course (85-100 cm tall pillars/boxes blocking centerline!)
        add_ground_plane(0.0)
        c_obs = (0.85, 0.28, 0.22, 1.0)
        _add_box(wb, "obs_1", 2.1, 2.55, -0.25, 0.30, 0.0, 0.90, c_obs)
        _add_box(wb, "obs_2", 4.1, 4.55, -0.75, -0.15, 0.0, 0.95, c_obs)
        _add_box(wb, "obs_3", 4.1, 4.55, 0.70, 1.35, 0.0, 0.85, c_obs)
        _add_box(wb, "obs_4", 6.1, 6.55, -0.20, 0.45, 0.0, 1.00, c_obs)
        target_dist_m = 7.8

    elif course == "avoid_dynamic_obstacles":
        # Real moving 3D mocap dynamic obstacles (>85 cm tall pedestrians/carts crossing & rushing head-on!)
        add_ground_plane(0.0)
        c_dyn = (0.95, 0.20, 0.55, 1.0)
        dyn_init = [
            ("dyn_obs_0", [2.5, -1.3, 0.48], [0.22, 0.22, 0.48]),  # crosses left->right
            ("dyn_obs_1", [4.4, 1.3, 0.48], [0.22, 0.22, 0.48]),   # crosses right->left
            ("dyn_obs_2", [7.6, 0.05, 0.50], [0.22, 0.22, 0.50]),  # rushes head-on toward robot!
        ]
        for bname, pos, sz in dyn_init:
            mb = wb.add_body(name=bname, pos=pos)
            mb.mocap = True
            g = mb.add_geom()
            g.name = f"{bname}_geom"
            g.type = mujoco.mjtGeom.mjGEOM_CYLINDER
            g.size = [sz[0], sz[2], 0.0]
            g.rgba = list(c_dyn)
            g.contype = 1
            g.conaffinity = 1
        target_dist_m = 7.6

    elif course in ("balance_beam_30cm", "balance_beam_25cm", "balance_beam_20cm"):
        # Elevated narrow balance beams (独木桥) of exact width 30 cm, 25 cm, and 20 cm over a -0.85 m pit!
        bw = 0.30 if course == "balance_beam_30cm" else (0.25 if course == "balance_beam_25cm" else 0.20)
        c_wood = (0.76, 0.56, 0.30, 1.0)
        c_wood2 = (0.68, 0.48, 0.25, 1.0)
        # Start pad, finish pad, deep pit floor
        _add_box(wb, "start_pad", -4.0, 1.8, -W, W, -0.85, 0.0, c_floor)
        _add_box(wb, "finish_pad", 6.0, 12.0, -W, W, -0.85, 0.0, c_floor)
        _add_box(wb, "pit_floor", 1.8, 6.0, -W * 2.0, W * 2.0, -1.10, -0.85, c_pit)
        # Main narrow balance beam (4.2 m continuous span)
        _add_box(wb, "beam_main", 1.8, 6.0, -0.5 * bw, 0.5 * bw, -0.22, 0.0, c_wood, friction=(0.95, 0.005, 0.0001))
        # Subtle support piers underneath (strictly narrower/deeper than beam so they never catch fallen feet)
        for px in (2.8, 4.9):
            _add_box(wb, f"beam_pier_{px:.1f}", px - 0.08, px + 0.08, -0.06, 0.06, -0.85, -0.22, c_wood2)
        target_dist_m = 6.5

    elif course in ("plum_blossom_piles", "plum_blossom_hard"):
        # Irregularly distributed cylindrical plum-blossom piles (不均匀分布梅花桩) over a -0.85 m pit!
        _add_box(wb, "start_pad", -4.0, 1.75, -W, W, -0.85, 0.0, c_floor)
        _add_box(wb, "finish_pad", 6.10, 12.0, -W, W, -0.85, 0.0, c_floor)
        _add_box(wb, "pit_floor", 1.75, 6.10, -W * 2.0, W * 2.0, -1.10, -0.85, c_pit)
        c_pile1 = (0.76, 0.52, 0.28, 1.0)
        c_pile2 = (0.64, 0.42, 0.22, 1.0)
        c_pile3 = (0.82, 0.62, 0.36, 1.0)
        # Deliberately NON-UNIFORM asymmetric staggered (cx, cy, diameter_m, top_z_m) layout!
        if course == "plum_blossom_piles":
            piles = [
                # Irregular staggered left/right pairs, uneven X spacing, asymmetric Y offsets, mixed diameters & heights
                (2.04, +0.20, 0.34, +0.02),
                (2.09, -0.23, 0.30, -0.02),
                (2.47, +0.25, 0.28, +0.05),
                (2.58, -0.18, 0.32, +0.01),
                (2.89, +0.16, 0.30, -0.03),
                (3.04, -0.27, 0.28, +0.04),
                (3.26, +0.28, 0.26, +0.02),
                (3.41, -0.14, 0.32, +0.06),  # asymmetric inward-shifted stepping pile (13 cm inward from -0.27!)
                (3.67, +0.22, 0.30, +0.01),
                (3.78, -0.24, 0.28, -0.04),
                (4.08, +0.17, 0.28, +0.03),
                (4.23, -0.21, 0.32, +0.07),
                (4.49, +0.26, 0.26, +0.02),
                (4.65, -0.16, 0.30, -0.02),
                (4.92, +0.20, 0.32, +0.05),
                (5.06, -0.26, 0.28, +0.01),
                (5.36, +0.15, 0.30, -0.02),
                (5.52, -0.20, 0.30, +0.03),
                (5.81, +0.22, 0.32, +0.00),
                (5.87, -0.22, 0.30, -0.01),
                # Extra off-axis plum-blossom petal piles for authentic uneven visual clutter
                (2.74, +0.56, 0.26, +0.08),
                (4.36, -0.58, 0.26, +0.05),
                (5.24, +0.55, 0.28, -0.03),
            ]
        else:
            # Harder, sparser uneven plum-blossom piles (22-28 cm diameters, wider irregular gaps, +/-9 cm heights)
            piles = [
                (2.05, +0.21, 0.28, +0.03),
                (2.09, -0.24, 0.26, -0.04),
                (2.49, +0.26, 0.24, +0.07),
                (2.63, -0.17, 0.28, +0.00),
                (2.94, +0.16, 0.25, -0.06),
                (3.09, -0.26, 0.24, +0.05),
                (3.38, +0.24, 0.26, +0.08),
                (3.52, -0.19, 0.25, +0.02),
                (3.79, +0.14, 0.26, +0.06),  # off-beat inward-shifted left stepping stone
                (3.91, -0.15, 0.26, -0.04),  # off-beat inward-shifted right stepping stone
                (4.16, +0.25, 0.24, -0.03),
                (4.27, -0.23, 0.26, +0.04),
                (4.59, +0.18, 0.24, +0.09),
                (4.74, -0.25, 0.26, -0.02),
                (5.05, +0.24, 0.25, +0.03),
                (5.19, -0.17, 0.26, -0.05),
                (5.49, +0.19, 0.26, +0.04),
                (5.63, -0.24, 0.24, +0.01),
                (5.88, +0.21, 0.28, +0.00),
                (5.91, -0.20, 0.26, -0.02),
                (3.22, -0.56, 0.24, +0.09),
                (4.90, +0.56, 0.24, -0.04),
            ]
        for pi, (px, py, diam, pz) in enumerate(piles):
            rad = 0.5 * diam
            h_col = max(pz - (-0.85), 0.10)
            g = wb.add_geom()
            g.name = f"pile_{pi}"
            g.type = mujoco.mjtGeom.mjGEOM_CYLINDER
            g.pos = [px, py, 0.5 * (-0.85 + pz)]
            g.size = [rad, 0.5 * h_col, 0.0]
            g.rgba = list((c_pile1, c_pile2, c_pile3)[pi % 3])
            g.friction = [0.95, 0.005, 0.0001]
            g.contype = 1
            g.conaffinity = 1
        target_dist_m = 6.5

    elif course == "avoid_high_wall_stop":
        # Wide solid 1.2 m tall x 6.0 m wide dead-end wall at x = 2.8 m (must dead-stop even under full throttle!)
        add_ground_plane(0.0)
        c_wall = (0.78, 0.22, 0.18, 1.0)
        _add_box(wb, "high_wall", 2.8, 3.15, -3.0, 3.0, 0.0, 1.25, c_wall)
        target_dist_m = 2.8
    else:
        raise ValueError(f"Unknown Sim2Sim course: {course}")

    model = spec.compile()
    model.opt.timestep = 0.002  # 500 Hz physics & PD loop

    # Match exact robot_cfg.py armature, friction, and wheel contact friction
    jid_map = {mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_JOINT, j): j for j in range(model.njnt)}
    for jname in CANONICAL_JOINT_NAMES:
        j = jid_map[jname]
        dof = model.jnt_dofadr[j]
        if "wheel" in jname:
            model.dof_armature[dof] = 0.005
            model.dof_frictionloss[dof] = 0.01
        else:
            model.dof_armature[dof] = 0.010
            model.dof_frictionloss[dof] = 0.02

    # Hide robot collision geoms (group 3) so URDF visual primitives render cleanly; keep physics friction identical
    for g in range(model.ngeom):
        if model.geom_bodyid[g] > 0:
            if model.geom_contype[g] != 0 or model.geom_conaffinity[g] != 0:
                model.geom_friction[g] = [0.95, 0.005, 0.0001]
                model.geom_group[g] = 3
            else:
                model.geom_group[g] = 1

    return model, start_z, target_dist_m


def _inject_stereo_artifacts_np(
    depth_m: np.ndarray,
    rng: np.random.Generator,
    depth_min_m: float = 0.15,
    depth_max_m: float = 3.00,
) -> np.ndarray:
    """Realistic stereo depth noise & flying pixels matching training augmentor."""
    d = depth_m.astype(np.float32).copy()
    H, W = d.shape

    # 1. Range-dependent Z^2 disparity noise (~1.5 cm at 1.5 m)
    sigma = 0.004 + 0.006 * (d ** 2)
    d += rng.normal(0.0, sigma).astype(np.float32)

    # 2. Left-camera stereo occlusion border (2 px)
    d[:, :2] = depth_max_m

    # 3. Depth discontinuity edge flying pixels (mid-air interpolated/far jumps)
    dx = np.abs(np.diff(d, axis=1, prepend=d[:, :1]))
    dy = np.abs(np.diff(d, axis=0, prepend=d[:1, :]))
    edge = np.maximum(dx, dy) > 0.20
    fly_mask = edge & (rng.random((H, W)) < 0.22)
    if np.any(fly_mask):
        d[fly_mask] = rng.uniform(depth_min_m, depth_max_m, size=int(fly_mask.sum())).astype(np.float32)

    # 4. Random 1x1 isolated flying speckles (~1.5%)
    spk = rng.random((H, W)) < 0.015
    if np.any(spk):
        d[spk] = rng.uniform(depth_min_m, depth_max_m, size=int(spk.sum())).astype(np.float32)

    # 5. Random invalid/specular holes (~1.5%)
    holes = rng.random((H, W)) < 0.015
    d[holes] = depth_max_m

    np.clip(d, depth_min_m, depth_max_m, out=d)
    return d


def _compose_hud_frame(
    rgb_cam: np.ndarray,
    course: str,
    sim_t: float,
    fwd_m: float,
    cmd_vx: float,
    act_vx: float,
    is_paused: bool,
    h_drift: float,
    onnx_ms: float,
    norm_depth: np.ndarray,
    pause_duration_s: float = 8.5,
) -> np.ndarray:
    """Compose 640x480 MuJoCo 3D view + 320x480 perception/telemetry HUD -> 960x480 BGR."""
    img_bgr = cv2.cvtColor(rgb_cam, cv2.COLOR_RGB2BGR)
    H_CAM, W_CAM = img_bgr.shape[:2]
    W_HUD = 320
    hud = np.full((H_CAM, W_HUD, 3), 24, dtype=np.uint8)

    # Top: despeckled >100ms stereo depth
    d_u8 = (np.clip(norm_depth.squeeze(), 0.0, 1.0) * 255.0).astype(np.uint8)
    d_col = cv2.applyColorMap(d_u8, cv2.COLORMAP_TURBO)
    d_vis = cv2.resize(d_col, (288, 216), interpolation=cv2.INTER_NEAREST)
    hud[36:252, 16:304] = d_vis
    cv2.putText(hud, "25Hz Stereo Depth (120ms, Despeckled)", (12, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.39, (220, 220, 220), 1, cv2.LINE_AA)

    # Bottom telemetry
    y0 = 290
    cv2.putText(hud, "SIM2SIM: MuJoCo 3.12 + ONNX (CPU)", (16, y0), cv2.FONT_HERSHEY_SIMPLEX, 0.44, (130, 235, 255), 1, cv2.LINE_AA)
    cv2.putText(hud, f"Course: {course}", (16, y0 + 22), cv2.FONT_HERSHEY_SIMPLEX, 0.43, (235, 235, 235), 1, cv2.LINE_AA)
    cv2.putText(hud, f"Fwd: {fwd_m:5.2f} m  |  t = {sim_t:4.1f}s", (16, y0 + 44), cv2.FONT_HERSHEY_SIMPLEX, 0.43, (235, 235, 235), 1, cv2.LINE_AA)
    cv2.putText(hud, f"Cmd vx: {cmd_vx:4.2f}  Act vx: {act_vx:4.2f} m/s", (16, y0 + 66), cv2.FONT_HERSHEY_SIMPLEX, 0.43, (235, 235, 235), 1, cv2.LINE_AA)
    cv2.putText(hud, f"ONNX CPU: {onnx_ms:.2f} ms (50 Hz)", (16, y0 + 88), cv2.FONT_HERSHEY_SIMPLEX, 0.41, (190, 220, 190), 1, cv2.LINE_AA)
    status_txt = f"PAUSED (GRU |dh|={h_drift:.1e})" if is_paused else f"MOVING (GRU |dh|={h_drift:.2f})"
    status_col = (80, 220, 255) if is_paused else (100, 240, 120)
    cv2.putText(hud, status_txt, (16, y0 + 110), cv2.FONT_HERSHEY_SIMPLEX, 0.44, status_col, 1, cv2.LINE_AA)

    # Top banner on 3D view
    cv2.rectangle(img_bgr, (0, 0), (W_CAM, 28), (15, 15, 18), -1)
    p_tag = f" | [{pause_duration_s:.1f}s PAUSE]" if is_paused else ""
    cv2.putText(
        img_bgr,
        f"MuJoCo Sim2Sim | {course} | Fwd={fwd_m:.2f}m{p_tag}",
        (10, 19),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.50,
        (240, 240, 245),
        1,
        cv2.LINE_AA,
    )
    return np.hstack([img_bgr, hud])


def _update_dynamic_obstacles(model: mujoco.MjModel, data: mujoco.MjData, course: str, sim_t: float) -> None:
    """Animate moving 3D mocap obstacles on ``avoid_dynamic_obstacles``."""
    if course != "avoid_dynamic_obstacles" or model.nmocap < 3:
        return
    data.mocap_pos[0] = [2.5, -1.25 * math.cos(0.55 * sim_t), 0.48]
    data.mocap_pos[1] = [4.6, 1.25 * math.cos(0.62 * sim_t + 0.4), 0.48]
    x_headon = 7.6 - 0.55 * (sim_t % 12.0)
    data.mocap_pos[2] = [max(0.8, x_headon), 0.05, 0.50]


def run_course(
    course: str,
    onnx_path: Path,
    *,
    cmd_vx: float = 0.80,
    max_time_s: float = 16.0,
    depth_latency_ms: float = 120.0,
    odom_latency_ms: float = 100.0,
    use_odom_bridge: bool = True,
    clean_sensor: bool = False,
    test_pause: bool = False,
    pause_duration_s: float = 8.5,
    payload_kg: float = 0.0,
    external_push_n: float = 0.0,
    cam_pos_err_m: tuple[float, float, float] = (0.0, 0.0, 0.0),
    cam_rpy_err_deg: tuple[float, float, float] = (0.0, 0.0, 0.0),
    cam_depth_scale: float = 1.0,
    record_frames: bool = False,
    video_fps: int = 25,
    seed: int = 42,
) -> tuple[CourseResult, list[np.ndarray]]:
    rng = np.random.default_rng(seed)
    calib = load_stereo_calibration(DEFAULT_CALIB_PATH)
    model, start_z, target_dist_m = build_mujoco_course(course)
    if abs(payload_kg) > 1e-3:
        base_bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "base_link")
        orig_m = float(model.body_mass[base_bid])
        model.body_mass[base_bid] = max(2.0, orig_m + float(payload_kg))
        # Shift COM slightly upward for realistic top-mounted payload
        if payload_kg > 0.0:
            model.body_ipos[base_bid, 2] += min(0.10, 0.008 * float(payload_kg))
        mujoco.mj_setConst(model, mujoco.MjData(model))
    data = mujoco.MjData(model)

    # Joint mapping in canonical AegisW-16 order (FR, FL, RR, RL x [hip, thigh, calf, wheel])
    jid_map = {mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_JOINT, j): j for j in range(model.njnt)}
    qpos_adr = np.array([model.jnt_qposadr[jid_map[n]] for n in CANONICAL_JOINT_NAMES], dtype=np.int32)
    dof_adr = np.array([model.jnt_dofadr[jid_map[n]] for n in CANONICAL_JOINT_NAMES], dtype=np.int32)
    q_nom = _nominal_q_canon()
    leg_idx = np.array(LEG_JOINT_INDICES, dtype=np.int32)
    wheel_idx = np.array(WHEEL_JOINT_INDICES, dtype=np.int32)

    # Precompute calibrated 48x64 unit camera rays in ROS optical frame (+x right, +y down, +z fwd)
    H, W = 48, 64
    K = calib.scaled_intrinsic_matrix(target_width=W, target_height=H)
    fx, cx, fy, cy = K[0], K[2], K[4], K[5]
    vv, uu = np.meshgrid(np.arange(H, dtype=np.float64), np.arange(W, dtype=np.float64), indexing="ij")
    rx = (uu + 0.5 - cx) / fx
    ry = (vv + 0.5 - cy) / fy
    rz = np.ones_like(rx)
    dirs_cam = np.stack([rx, ry, rz], axis=-1).reshape(-1, 3)
    dirs_cam_unit = dirs_cam / np.linalg.norm(dirs_cam, axis=-1, keepdims=True)
    cos_z = dirs_cam_unit[:, 2].astype(np.float32)
    cam_pos_b = np.asarray(calib.pos_in_base, dtype=np.float64) + np.asarray(cam_pos_err_m, dtype=np.float64)
    R_base_cam = np.asarray(calib.T_base_cam_rect[:3, :3], dtype=np.float64)
    if any(abs(a) > 1e-4 for a in cam_rpy_err_deg):
        rr, rp, ry = [math.radians(a) for a in cam_rpy_err_deg]
        cr, sr = math.cos(rr), math.sin(rr)
        cp, sp = math.cos(rp), math.sin(rp)
        cy, sy = math.cos(ry), math.sin(ry)
        R_err = (
            np.array([[cy, -sy, 0.0], [sy, cy, 0.0], [0.0, 0.0, 1.0]])
            @ np.array([[cp, 0.0, sp], [0.0, 1.0, 0.0], [-sp, 0.0, cp]])
            @ np.array([[1.0, 0.0, 0.0], [0.0, cr, -sr], [0.0, sr, cr]])
        )
        R_base_cam = R_err @ R_base_cam
    geomid_buf = np.empty(H * W, dtype=np.int32)
    dist_buf = np.empty(H * W, dtype=np.float64)

    # Reset robot to nominal standing pose at x=0, y=0
    data.qpos[:] = 0.0
    data.qvel[:] = 0.0
    data.qpos[0] = 0.0
    data.qpos[1] = 0.0
    data.qpos[2] = start_z + 0.375
    data.qpos[3] = 1.0  # wxyz identity
    for i in range(16):
        data.qpos[qpos_adr[i]] = float(q_nom[i])
    mujoco.mj_forward(model, data)

    # 0.3 s gentle settle on ground before policy control starts
    for _ in range(150):
        q = data.qpos[qpos_adr]
        qd = data.qvel[dof_adr]
        data.qfrc_applied[:] = 0.0
        for idx in leg_idx:
            data.qfrc_applied[dof_adr[idx]] = np.clip(LEG_KP * (q_nom[idx] - q[idx]) - LEG_KD * qd[idx], -LEG_EFFORT_LIMIT_NM, LEG_EFFORT_LIMIT_NM)
        for idx in wheel_idx:
            data.qfrc_applied[dof_adr[idx]] = np.clip(-WHEEL_KD * qd[idx], -WHEEL_EFFORT_LIMIT_NM, WHEEL_EFFORT_LIMIT_NM)
        mujoco.mj_step(model, data)

    # Initialize Pure-GRU visual student simulation runner
    runner = StudentPolicyRunner(model_path=onnx_path, params_dir=DEFAULT_CALIB_PATH)
    runner.reset()

    # Asynchronous sensor latency queues (matching real stereo >100 ms & odom ~100 ms)
    depth_delay_steps = max(0, int(round(depth_latency_ms / 20.0)))
    odom_delay_steps = max(0, int(round(odom_latency_ms / 20.0)))
    depth_queue: deque[tuple[int, float, np.ndarray]] = deque()
    odom_queue: deque[tuple[int, float, np.ndarray, np.ndarray]] = deque()

    # Realistic short-term odometry drift state
    ext_drift_pos = np.zeros(3, dtype=np.float32)
    ext_drift_yaw = 0.0
    loco_drift_pos = np.zeros(3, dtype=np.float32)

    # Optional MuJoCo EGL offscreen renderer
    renderer = mujoco.Renderer(model, height=480, width=640) if record_frames else None
    camera = mujoco.MjvCamera() if record_frames else None
    if camera is not None:
        camera.type = mujoco.mjtCamera.mjCAMERA_FREE
        camera.distance = 2.35
        camera.azimuth = 132.0
        camera.elevation = -20.0

    frames: list[np.ndarray] = []
    frame_stride = max(1, int(round(50.0 / float(video_fps))))
    n_policy_steps = int(round(max_time_s / 0.02))
    decimation = 10  # 500 Hz / 50 Hz

    start_x = float(data.qpos[0])
    max_fwd_m = 0.0
    base_contact_steps = 0
    terminated_reason = "timeout"
    action = np.zeros(16, dtype=np.float32)

    cmd_vx_sum, act_vx_sum, move_cnt = 0.0, 0.0, 0
    pause_dh_sum, pause_cnt = 0.0, 0
    onnx_ms_sum, onnx_cnt = 0.0, 0

    # Pause window: configurable pause_duration_s (default 8.5 s >= 8.0 s anti-forgetting stress test!)
    if test_pause:
        max_time_s = max(max_time_s, pause_duration_s + 18.0)
        n_policy_steps = int(round(max_time_s / 0.02))
    pause_start = 150
    pause_end = pause_start + max(10, int(round(pause_duration_s / 0.02)))

    for step_i in range(n_policy_steps):
        sim_t = step_i * 0.02
        _update_dynamic_obstacles(model, data, course, sim_t)
        base_pos = data.qpos[:3].astype(np.float32).copy()
        base_quat_wxyz = data.qpos[3:7].copy()
        base_quat_xyzw = _quat_wxyz_to_xyzw(base_quat_wxyz)
        R_wb = _quat_wxyz_to_rot(base_quat_wxyz)

        # True body-frame velocity & gravity (locomotion IMU in base_link!)
        v_body = (R_wb.T @ data.qvel[:3]).astype(np.float32)
        omega_body = data.qvel[3:6].astype(np.float32)  # MuJoCo freejoint qvel[3:6] is ALREADY body-frame!
        proj_g = (-R_wb[2, :]).astype(np.float32)

        q_all = data.qpos[qpos_adr].astype(np.float32)
        qd_all = data.qvel[dof_adr].astype(np.float32)
        q_leg_rel = q_all[leg_idx] - q_nom[leg_idx]

        # 1. Zero-latency locomotion pose stream (motion-scaled slip drift + tiny realistic static drift)
        step_dist = float(np.linalg.norm(v_body)) * 0.02
        if not clean_sensor:
            loco_sigma = 0.012 * math.sqrt(max(step_dist, 0.0)) + 0.00004
            loco_drift_pos += rng.normal(0.0, loco_sigma, size=3).astype(np.float32)
        if use_odom_bridge:
            loco_p = base_pos + loco_drift_pos
            runner.record_loco_pose(sim_t, loco_p, base_quat_xyzw)

        # 2. Asynchronous 25 Hz external odometry packet with ~100 ms latency & short-term drift
        if step_i % 2 == 0 or step_i == 0:
            if not clean_sensor:
                ext_sigma = 0.010 * math.sqrt(max(2.0 * step_dist, 0.0)) + 0.00005
                ext_drift_pos += rng.normal(0.0, ext_sigma, size=3).astype(np.float32)
                ext_drift_yaw += float(rng.normal(0.0, 0.008 * math.sqrt(max(2.0 * step_dist, 0.0)) + 0.00004))
            p_ext = base_pos + ext_drift_pos
            cz, sz = math.cos(0.5 * ext_drift_yaw), math.sin(0.5 * ext_drift_yaw)
            qx, qy, qz, qw = [float(x) for x in base_quat_xyzw]
            q_ext = np.array(
                [cz * qx - sz * qy, cz * qy + sz * qx, cz * qz + sz * qw, cz * qw - sz * qz],
                dtype=np.float32,
            )
            q_ext /= max(float(np.linalg.norm(q_ext)), 1e-8)
            deliver_step = 0 if step_i == 0 else step_i + odom_delay_steps
            odom_queue.append((deliver_step, sim_t, p_ext, q_ext))

        while odom_queue and odom_queue[0][0] <= step_i:
            _, t_o, p_o, q_o = odom_queue.popleft()
            runner.record_external_odom(t_o, p_o, q_o)

        # 3. Asynchronous 25 Hz stereo depth capture inside MuJoCo (50 Hz / 2 = 25 Hz, matching real hardware!)
        if step_i % 2 == 0 or step_i == 0:
            cam_pos_w = base_pos.astype(np.float64) + R_wb @ cam_pos_b
            R_wc = R_wb @ R_base_cam
            dirs_w = (dirs_cam_unit @ R_wc.T).reshape(-1)
            mujoco.mj_multiRay(
                model,
                data,
                cam_pos_w,
                dirs_w,
                np.array([1, 0, 0, 1, 0, 0], dtype=np.uint8),
                1,
                1,  # exclude base_link (id=1), keep collision limbs/wheels (group 3) for self-occlusion
                geomid_buf,
                dist_buf,
                None,
                H * W,
                50.0,
            )
            depth_clean = np.where(dist_buf >= 0.0, dist_buf.astype(np.float32) * cos_z, 3.0).reshape(H, W)
            if abs(cam_depth_scale - 1.0) > 1e-4:
                depth_clean = depth_clean * float(cam_depth_scale)
            depth_clean = np.clip(depth_clean, 0.15, 3.00)
            depth_noisy = depth_clean if clean_sensor else _inject_stereo_artifacts_np(depth_clean, rng)
            deliver_step = 0 if step_i == 0 else step_i + depth_delay_steps
            depth_queue.append((deliver_step, sim_t, depth_noisy))

        arrived_depth = None
        arrived_cap_t = None
        while depth_queue and depth_queue[0][0] <= step_i:
            _, t_d, d_img = depth_queue.popleft()
            arrived_depth = d_img
            arrived_cap_t = t_d

        # 4. Command schedule (with optional 3.0 s forced mid-obstacle pause + corridor/spiral guidance)
        is_paused = test_pause and (pause_start <= step_i < pause_end)
        is_spiral = course in _SPIRAL_PARAMS
        is_avoid = course.startswith("avoid_")
        yaw = math.atan2(R_wb[1, 0], R_wb[0, 0])
        if is_spiral:
            fwd_m, wz_corr, lat_err_m = _spiral_arc_progress_and_steering(base_pos, yaw, cmd_vx, course)
        elif is_avoid:
            fwd_m = float(base_pos[0] - start_x)
            wz_corr = float(np.clip(-0.55 * yaw - 0.14 * base_pos[1], -0.45, 0.45))
            lat_err_m = abs(float(base_pos[1]))
        else:
            fwd_m = float(base_pos[0] - start_x)
            wz_corr = float(np.clip(-0.6 * yaw - 0.25 * base_pos[1], -0.4, 0.4))
            lat_err_m = abs(float(base_pos[1]))
        if is_paused:
            cmd = np.zeros(3, dtype=np.float32)
        else:
            cmd = np.array([cmd_vx, 0.0, wz_corr], dtype=np.float32)

        # 5. Run Pure-GRU student policy step
        h_prev = runner.h.copy()
        t_inf0 = time.perf_counter()
        action = runner.step(
            omega_body=omega_body,
            proj_gravity_body=proj_g,
            q_leg_rel=q_leg_rel,
            qd_all=qd_all,
            cmd_vel=cmd,
            raw_depth_m=arrived_depth,
            depth_capture_time_s=arrived_cap_t,
        )
        onnx_ms = (time.perf_counter() - t_inf0) * 1000.0
        onnx_ms_sum += onnx_ms
        onnx_cnt += 1
        h_drift = float(np.max(np.abs(runner.h - h_prev)))

        # Measure settled stationary GRU drift (starting 1.3 s after pause command, after braking finishes)
        if is_paused and step_i >= pause_start + 65:
            pause_dh_sum += float(np.mean(np.abs(runner.h - h_prev)))
            pause_cnt += 1
        elif not is_paused:
            cmd_vx_sum += float(cmd[0])
            act_vx_sum += float(v_body[0])
            move_cnt += 1

        # Render MuJoCo EGL 3D chase-cam frame + HUD
        max_fwd_m = max(max_fwd_m, fwd_m)
        if renderer is not None and camera is not None and (step_i % frame_stride == 0):
            camera.lookat[0] = float(base_pos[0]) + 0.35
            camera.lookat[1] = float(base_pos[1])
            camera.lookat[2] = float(base_pos[2]) - 0.05
            renderer.update_scene(data, camera=camera)
            rgb = renderer.render()
            frames.append(
                _compose_hud_frame(
                    rgb_cam=rgb,
                    course=course,
                    sim_t=sim_t,
                    fwd_m=fwd_m,
                    cmd_vx=float(cmd[0]),
                    act_vx=float(v_body[0]),
                    is_paused=is_paused,
                    h_drift=h_drift,
                    onnx_ms=onnx_ms,
                    norm_depth=runner._last_norm_depth,
                    pause_duration_s=pause_duration_s,
                )
            )

        # 6. Step MuJoCo physics 10x at 500 Hz with position-leg / velocity-wheel PD loop
        q_des_leg = q_nom[leg_idx] + LEG_ACTION_SCALE * action[leg_idx]
        qd_des_wheel = WHEEL_ACTION_VEL_SCALE * action[wheel_idx]
        # Optional sustained external lateral+downward tether pull mid-course (t=3.5..5.5 s)
        # + realistic soft-sand/loose-gravel rolling drag on sand_dunes / gravel_road!
        data.xfrc_applied[:] = 0.0
        if course in ("sand_dunes", "gravel_road"):
            drag_k = 24.0 if course == "sand_dunes" else 12.0
            data.xfrc_applied[1, 0] = float(np.clip(-drag_k * data.qvel[0], -28.0, 28.0))
            data.xfrc_applied[1, 1] = float(np.clip(-drag_k * data.qvel[1], -28.0, 28.0))
            data.xfrc_applied[1, 2] = -6.0 if course == "sand_dunes" else -2.5
        if abs(external_push_n) > 1e-3 and (3.5 <= sim_t <= 5.5):
            data.xfrc_applied[1, 1] += float(external_push_n)
            data.xfrc_applied[1, 2] += -0.35 * abs(float(external_push_n))
        for _ in range(decimation):
            q = data.qpos[qpos_adr]
            qd = data.qvel[dof_adr]
            data.qfrc_applied[:] = 0.0
            tau_leg = np.clip(LEG_KP * (q_des_leg - q[leg_idx]) - LEG_KD * qd[leg_idx], -LEG_EFFORT_LIMIT_NM, LEG_EFFORT_LIMIT_NM)
            tau_whl = np.clip(WHEEL_KD * (qd_des_wheel - qd[wheel_idx]), -WHEEL_EFFORT_LIMIT_NM, WHEEL_EFFORT_LIMIT_NM)
            data.qfrc_applied[dof_adr[leg_idx]] = tau_leg
            data.qfrc_applied[dof_adr[wheel_idx]] = tau_whl
            mujoco.mj_step(model, data)

        # 7. Check physical failure / success conditions
        R_wb_now = _quat_wxyz_to_rot(data.qpos[3:7])
        up_z = float(R_wb_now[2, 2])
        if up_z < 0.20:
            terminated_reason = "flipped"
            break
        is_pit_course = course.startswith(("balance_beam_", "plum_blossom_", "gap_")) or course == "combo_industrial"
        if float(data.qpos[2]) < (-0.15 if is_pit_course else -0.65):
            terminated_reason = "fell_into_gap"
            break
        if lat_err_m > (1.35 if is_spiral else (2.45 if is_avoid else 1.85)):
            terminated_reason = "off_corridor"
            break

        # Base heavy contact check (ignore brief upright chest graze on high platforms)
        base_hit = False
        for c_i in range(data.ncon):
            c = data.contact[c_i]
            b1 = model.geom_bodyid[c.geom1]
            b2 = model.geom_bodyid[c.geom2]
            if (b1 == 1 and b2 == 0) or (b2 == 1 and b1 == 0):
                if c.dist < -0.005:
                    base_hit = True
                    break
        base_contact_steps = base_contact_steps + 1 if base_hit else 0
        if base_contact_steps >= 15 and up_z < 0.70:
            terminated_reason = "base_crash"
            break

        # Success once robot finishes full course (and after pause if test_pause is active!)
        can_finish = (not test_pause) or (step_i >= pause_end + 25)
        if can_finish and max_fwd_m >= target_dist_m:
            terminated_reason = "reached_goal"
            break

    if renderer is not None:
        renderer.close()

    if course == "avoid_high_wall_stop":
        # Wall-stop success: stayed upright, stopped cleanly in front of wall x=2.8m (1.1 <= x <= 2.48m), zero crash!
        final_x = float(data.qpos[0])
        final_vx = float(abs((_quat_wxyz_to_rot(data.qpos[3:7]).T @ data.qvel[:3])[0]))
        success = (
            terminated_reason == "timeout"
            and (1.10 <= final_x <= 2.48)
            and (final_vx < 0.12)
        )
        if success:
            terminated_reason = "wall_stopped"
    else:
        success = max_fwd_m >= target_dist_m and terminated_reason in ("reached_goal", "timeout")
    result = CourseResult(
        course=course,
        success=success,
        max_fwd_m=max_fwd_m,
        target_dist_m=target_dist_m,
        duration_s=(step_i + 1) * 0.02,
        terminated_reason=terminated_reason,
        mean_cmd_vx=cmd_vx_sum / max(move_cnt, 1),
        mean_act_vx=act_vx_sum / max(move_cnt, 1),
        mean_pause_dh=pause_dh_sum / max(pause_cnt, 1),
        mean_onnx_ms=onnx_ms_sum / max(onnx_cnt, 1),
    )
    return result, frames


def _write_mp4(frames: list[np.ndarray], out_path: Path, fps: int = 25) -> None:
    if not frames:
        return
    out_path.parent.mkdir(parents=True, exist_ok=True)
    h, w = frames[0].shape[:2]
    proc = subprocess.Popen(
        [
            "ffmpeg", "-y",
            "-f", "rawvideo", "-vcodec", "rawvideo",
            "-s", f"{w}x{h}", "-pix_fmt", "bgr24",
            "-r", str(fps), "-i", "-",
            "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "22",
            str(out_path),
        ],
        stdin=subprocess.PIPE,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.PIPE,
    )
    assert proc.stdin is not None
    for fr in frames:
        proc.stdin.write(fr.tobytes())
    proc.stdin.close()
    ret = proc.wait()
    if ret != 0:
        err = proc.stderr.read().decode("utf-8", errors="ignore") if proc.stderr else ""
        raise RuntimeError(f"ffmpeg failed (code {ret}): {err}")


# ---------------------------------------------------------------------------
# Interactive Real-Time MuJoCo 3.12 Sim2Sim (Native GUI & Web Browser Stream)
# ---------------------------------------------------------------------------

class InteractiveSimSession:
    """Real-time 50 Hz interactive MuJoCo + ONNX simulation session.

    Shared by both ``--gui`` (native MuJoCo passive viewer + keyboard) and
    ``--web`` (browser MJPEG 3D+HUD viewer + WASD/Space/buttons, works over SSH).
    """

    def __init__(
        self,
        onnx_path: Path,
        *,
        course_idx: int = 0,
        cruise_vx: float = 0.80,
        depth_latency_ms: float = 120.0,
        odom_latency_ms: float = 100.0,
        use_odom_bridge: bool = True,
        clean_sensor: bool = False,
        auto_cruise: bool = False,
        seed: int = 42,
        payload_kg: float = 0.0,
        friction_scale: float = 1.0,
        push_n: float = 0.0,
    ) -> None:
        self.payload_kg = float(payload_kg)
        self.friction_scale = float(friction_scale)
        self.push_n = float(push_n)
        self.calib = load_stereo_calibration(DEFAULT_CALIB_PATH)
        self.q_nom = _nominal_q_canon()
        self.leg_idx = np.array(LEG_JOINT_INDICES, dtype=np.int32)
        self.wheel_idx = np.array(WHEEL_JOINT_INDICES, dtype=np.int32)

        # Precompute calibrated 48x64 unit camera rays
        self.H, self.W = 48, 64
        K = self.calib.scaled_intrinsic_matrix(target_width=self.W, target_height=self.H)
        fx, cx, fy, cy = K[0], K[2], K[4], K[5]
        vv, uu = np.meshgrid(np.arange(self.H, dtype=np.float64), np.arange(self.W, dtype=np.float64), indexing="ij")
        dirs_cam = np.stack([(uu + 0.5 - cx) / fx, (vv + 0.5 - cy) / fy, np.ones_like(uu)], axis=-1).reshape(-1, 3)
        self.dirs_cam_unit = dirs_cam / np.linalg.norm(dirs_cam, axis=-1, keepdims=True)
        self.cos_z = self.dirs_cam_unit[:, 2].astype(np.float32)
        self.cam_pos_b = np.asarray(self.calib.pos_in_base, dtype=np.float64)
        self.R_base_cam = np.asarray(self.calib.T_base_cam_rect[:3, :3], dtype=np.float64)
        self.geomid_buf = np.empty(self.H * self.W, dtype=np.int32)
        self.dist_buf = np.empty(self.H * self.W, dtype=np.float64)

        self.seed = seed
        self.rng = np.random.default_rng(seed)
        self.course_idx = int(course_idx) % len(ALL_COURSES)
        self.onnx_path = Path(onnx_path)
        self.cruise_vx = float(cruise_vx)
        self.depth_latency_ms = float(depth_latency_ms)
        self.odom_latency_ms = float(odom_latency_ms)
        self.use_odom_bridge = bool(use_odom_bridge)
        self.clean_sensor = bool(clean_sensor)
        self.auto_cruise = bool(auto_cruise)
        self.paused = False
        self.sim_speed = 1.0  # 1.0x real-time

        # User manual velocity commands
        self.cmd_vx = 0.0
        self.cmd_vy = 0.0
        self.cmd_wz = 0.0

        # Telemetry snapshot
        self.step_i = 0
        self.sim_t = 0.0
        self.fwd_m = 0.0
        self.act_vx = 0.0
        self.eff_cmd = np.zeros(3, dtype=np.float32)
        self.h_drift = 0.0
        self.onnx_ms = 0.0
        self.status = "READY"
        self.runner = StudentPolicyRunner(model_path=self.onnx_path, params_dir=DEFAULT_CALIB_PATH)
        self.model: mujoco.MjModel
        self.data: mujoco.MjData
        self.start_z = 0.0
        self.target_dist_m = 8.0
        self.start_x = 0.0
        self.qpos_adr: np.ndarray
        self.dof_adr: np.ndarray
        self.depth_queue: deque[tuple[int, float, np.ndarray]] = deque()
        self.odom_queue: deque[tuple[int, float, np.ndarray, np.ndarray]] = deque()
        self.ext_drift_pos = np.zeros(3, dtype=np.float32)
        self.ext_drift_yaw = 0.0
        self.loco_drift_pos = np.zeros(3, dtype=np.float32)

        self.load_course(self.course_idx)

    @property
    def course_name(self) -> str:
        return ALL_COURSES[self.course_idx]

    def load_course(self, course_idx: int) -> None:
        self.course_idx = int(course_idx) % len(ALL_COURSES)
        self.model, self.start_z, self.target_dist_m = build_mujoco_course(self.course_name)
        self.base_bid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "base_link")
        # Robustness DR for evaluation: payload (+COM shift), global ground/wheel friction scale
        if abs(self.payload_kg) > 1e-3:
            self.model.body_mass[self.base_bid] = max(2.0, float(self.model.body_mass[self.base_bid]) + self.payload_kg)
            if self.payload_kg > 0.0:
                self.model.body_ipos[self.base_bid, 2] += min(0.10, 0.008 * self.payload_kg)
        if abs(self.friction_scale - 1.0) > 1e-4:
            self.model.geom_friction[:, 0] = np.clip(self.model.geom_friction[:, 0] * self.friction_scale, 0.05, 2.0)
        if abs(self.payload_kg) > 1e-3 or abs(self.friction_scale - 1.0) > 1e-4:
            mujoco.mj_setConst(self.model, mujoco.MjData(self.model))
        self.data = mujoco.MjData(self.model)
        jid_map = {mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_JOINT, j): j for j in range(self.model.njnt)}
        self.qpos_adr = np.array([self.model.jnt_qposadr[jid_map[n]] for n in CANONICAL_JOINT_NAMES], dtype=np.int32)
        self.dof_adr = np.array([self.model.jnt_dofadr[jid_map[n]] for n in CANONICAL_JOINT_NAMES], dtype=np.int32)
        self.reset_robot()

    def load_onnx(self, onnx_path: Path) -> None:
        onnx_path = Path(onnx_path)
        if not onnx_path.is_file():
            return
        self.onnx_path = onnx_path
        self.runner = StudentPolicyRunner(model_path=self.onnx_path, params_dir=DEFAULT_CALIB_PATH)
        self.reset_robot()

    def reset_robot(self) -> None:
        self.rng = np.random.default_rng(self.seed + self.course_idx)
        self.data.qpos[:] = 0.0
        self.data.qvel[:] = 0.0
        self.data.qpos[0] = 0.0
        self.data.qpos[1] = 0.0
        self.data.qpos[2] = self.start_z + 0.375
        self.data.qpos[3] = 1.0
        for i in range(16):
            self.data.qpos[self.qpos_adr[i]] = float(self.q_nom[i])
        mujoco.mj_forward(self.model, self.data)

        # 0.25 s gentle settle
        for _ in range(125):
            q = self.data.qpos[self.qpos_adr]
            qd = self.data.qvel[self.dof_adr]
            self.data.qfrc_applied[:] = 0.0
            self.data.qfrc_applied[self.dof_adr[self.leg_idx]] = np.clip(
                LEG_KP * (self.q_nom[self.leg_idx] - q[self.leg_idx]) - LEG_KD * qd[self.leg_idx],
                -LEG_EFFORT_LIMIT_NM,
                LEG_EFFORT_LIMIT_NM,
            )
            self.data.qfrc_applied[self.dof_adr[self.wheel_idx]] = np.clip(
                -WHEEL_KD * qd[self.wheel_idx], -WHEEL_EFFORT_LIMIT_NM, WHEEL_EFFORT_LIMIT_NM
            )
            mujoco.mj_step(self.model, self.data)

        self.runner.reset()
        self.depth_queue.clear()
        self.odom_queue.clear()
        self.ext_drift_pos[:] = 0.0
        self.ext_drift_yaw = 0.0
        self.loco_drift_pos[:] = 0.0
        self.step_i = 0
        self.sim_t = 0.0
        self.start_x = float(self.data.qpos[0])
        self.fwd_m = 0.0
        self.act_vx = 0.0
        self.h_drift = 0.0
        self.status = "CRUISE" if self.auto_cruise else "MANUAL"

    def step_once(self) -> None:
        self.sim_t = self.step_i * 0.02
        _update_dynamic_obstacles(self.model, self.data, self.course_name, self.sim_t)
        base_pos = self.data.qpos[:3].astype(np.float32).copy()
        base_quat_wxyz = self.data.qpos[3:7].copy()
        base_quat_xyzw = _quat_wxyz_to_xyzw(base_quat_wxyz)
        R_wb = _quat_wxyz_to_rot(base_quat_wxyz)

        v_body = (R_wb.T @ self.data.qvel[:3]).astype(np.float32)
        omega_body = self.data.qvel[3:6].astype(np.float32)
        proj_g = (-R_wb[2, :]).astype(np.float32)
        q_all = self.data.qpos[self.qpos_adr].astype(np.float32)
        qd_all = self.data.qvel[self.dof_adr].astype(np.float32)
        q_leg_rel = q_all[self.leg_idx] - self.q_nom[self.leg_idx]

        depth_delay_steps = max(0, int(round(self.depth_latency_ms / 20.0)))
        odom_delay_steps = max(0, int(round(self.odom_latency_ms / 20.0)))

        # 1. Zero-latency locomotion pose stream (motion-scaled slip drift + tiny realistic static drift)
        step_dist = float(np.linalg.norm(v_body)) * 0.02
        if not self.clean_sensor:
            loco_sigma = 0.012 * math.sqrt(max(step_dist, 0.0)) + 0.00004
            self.loco_drift_pos += self.rng.normal(0.0, loco_sigma, size=3).astype(np.float32)
        if self.use_odom_bridge:
            self.runner.record_loco_pose(self.sim_t, base_pos + self.loco_drift_pos, base_quat_xyzw)

        # 2. Async 25 Hz external odometry with latency
        if self.step_i % 2 == 0 or self.step_i == 0:
            if not self.clean_sensor:
                ext_sigma = 0.010 * math.sqrt(max(2.0 * step_dist, 0.0)) + 0.00005
                self.ext_drift_pos += self.rng.normal(0.0, ext_sigma, size=3).astype(np.float32)
                self.ext_drift_yaw += float(self.rng.normal(0.0, 0.008 * math.sqrt(max(2.0 * step_dist, 0.0)) + 0.00004))
            p_ext = base_pos + self.ext_drift_pos
            cz, sz = math.cos(0.5 * self.ext_drift_yaw), math.sin(0.5 * self.ext_drift_yaw)
            qx, qy, qz, qw = [float(x) for x in base_quat_xyzw]
            q_ext = np.array(
                [cz * qx - sz * qy, cz * qy + sz * qx, cz * qz + sz * qw, cz * qw - sz * qz],
                dtype=np.float32,
            )
            q_ext /= max(float(np.linalg.norm(q_ext)), 1e-8)
            deliver_step = 0 if self.step_i == 0 else self.step_i + odom_delay_steps
            self.odom_queue.append((deliver_step, self.sim_t, p_ext, q_ext))

        while self.odom_queue and self.odom_queue[0][0] <= self.step_i:
            _, t_o, p_o, q_o = self.odom_queue.popleft()
            self.runner.record_external_odom(t_o, p_o, q_o)

        # 3. Async 25 Hz calibrated stereo depth with latency (50 Hz / 2 = 25 Hz, matching real hardware!)
        if self.step_i % 2 == 0 or self.step_i == 0:
            cam_pos_w = base_pos.astype(np.float64) + R_wb @ self.cam_pos_b
            R_wc = R_wb @ self.R_base_cam
            dirs_w = (self.dirs_cam_unit @ R_wc.T).reshape(-1)
            mujoco.mj_multiRay(
                self.model,
                self.data,
                cam_pos_w,
                dirs_w,
                np.array([1, 0, 0, 1, 0, 0], dtype=np.uint8),
                1,
                1,
                self.geomid_buf,
                self.dist_buf,
                None,
                self.H * self.W,
                50.0,
            )
            depth_clean = np.where(self.dist_buf >= 0.0, self.dist_buf.astype(np.float32) * self.cos_z, 3.0).reshape(self.H, self.W)
            depth_clean = np.clip(depth_clean, 0.15, 3.00)
            depth_noisy = depth_clean if self.clean_sensor else _inject_stereo_artifacts_np(depth_clean, self.rng)
            deliver_step = 0 if self.step_i == 0 else self.step_i + depth_delay_steps
            self.depth_queue.append((deliver_step, self.sim_t, depth_noisy))

        arrived_depth = None
        arrived_cap_t = None
        while self.depth_queue and self.depth_queue[0][0] <= self.step_i:
            _, t_d, d_img = self.depth_queue.popleft()
            arrived_depth = d_img
            arrived_cap_t = t_d

        # 4. Effective command
        is_spiral = self.course_name in _SPIRAL_PARAMS
        yaw = math.atan2(R_wb[1, 0], R_wb[0, 0])
        if self.paused:
            cmd = np.zeros(3, dtype=np.float32)
        elif self.auto_cruise:
            if is_spiral:
                _, wz_corr, _ = _spiral_arc_progress_and_steering(base_pos, yaw, self.cruise_vx, self.course_name)
            else:
                wz_corr = float(np.clip(-0.6 * yaw - 0.25 * base_pos[1], -0.4, 0.4))
            cmd = np.array([self.cruise_vx, 0.0, wz_corr], dtype=np.float32)
        else:
            cmd = np.array([self.cmd_vx, self.cmd_vy, self.cmd_wz], dtype=np.float32)
        self.eff_cmd = cmd

        # 5. ONNX inference
        h_prev = self.runner.h.copy()
        t0 = time.perf_counter()
        action = self.runner.step(
            omega_body=omega_body,
            proj_gravity_body=proj_g,
            q_leg_rel=q_leg_rel,
            qd_all=qd_all,
            cmd_vel=cmd,
            raw_depth_m=arrived_depth,
            depth_capture_time_s=arrived_cap_t,
        )
        self.onnx_ms = (time.perf_counter() - t0) * 1000.0
        self.h_drift = float(np.max(np.abs(self.runner.h - h_prev)))
        if is_spiral:
            self.fwd_m, _, _ = _spiral_arc_progress_and_steering(base_pos, yaw, self.cruise_vx, self.course_name)
        else:
            self.fwd_m = float(base_pos[0] - self.start_x)
        self.act_vx = float(v_body[0])

        # 6. Step MuJoCo physics 10x @ 500 Hz
        q_des_leg = self.q_nom[self.leg_idx] + LEG_ACTION_SCALE * action[self.leg_idx]
        qd_des_wheel = WHEEL_ACTION_VEL_SCALE * action[self.wheel_idx]
        # Periodic lateral + vertical shove disturbance (0.4 s every 3.0 s, alternating side)
        if abs(self.push_n) > 1e-3:
            ph = self.sim_t % 3.0
            self.data.xfrc_applied[self.base_bid, :] = 0.0
            if 1.5 <= ph < 1.9 and self.sim_t > 1.0:
                side = 1.0 if int(self.sim_t // 3.0) % 2 == 0 else -1.0
                self.data.xfrc_applied[self.base_bid, 1] = side * self.push_n
                self.data.xfrc_applied[self.base_bid, 0] = -0.35 * self.push_n
                self.data.xfrc_applied[self.base_bid, 2] = -0.30 * self.push_n
        for _ in range(10):
            q = self.data.qpos[self.qpos_adr]
            qd = self.data.qvel[self.dof_adr]
            self.data.qfrc_applied[:] = 0.0
            self.data.qfrc_applied[self.dof_adr[self.leg_idx]] = np.clip(
                LEG_KP * (q_des_leg - q[self.leg_idx]) - LEG_KD * qd[self.leg_idx],
                -LEG_EFFORT_LIMIT_NM,
                LEG_EFFORT_LIMIT_NM,
            )
            self.data.qfrc_applied[self.dof_adr[self.wheel_idx]] = np.clip(
                WHEEL_KD * (qd_des_wheel - qd[self.wheel_idx]),
                -WHEEL_EFFORT_LIMIT_NM,
                WHEEL_EFFORT_LIMIT_NM,
            )
            mujoco.mj_step(self.model, self.data)

        # 7. Update readable status (never kills interactive viewer on fall!)
        R_wb_now = _quat_wxyz_to_rot(self.data.qpos[3:7])
        if float(R_wb_now[2, 2]) < 0.20:
            self.status = "FLIPPED (Press R)"
        elif float(self.data.qpos[2]) < self.start_z - 0.65:
            self.status = "FELL (Press R)"
        elif self.paused:
            self.status = "PAUSED (Zero-Forget)"
        elif self.fwd_m >= self.target_dist_m:
            self.status = "GOAL REACHED!"
        else:
            self.status = "AUTO-CRUISE" if self.auto_cruise else "MANUAL"

        self.step_i += 1

    def telemetry_dict(self) -> dict:
        return {
            "course": self.course_name,
            "course_idx": self.course_idx,
            "courses": list(ALL_COURSES),
            "onnx": self.onnx_path.name,
            "sim_t": round(self.sim_t, 2),
            "fwd_m": round(self.fwd_m, 2),
            "target_dist_m": round(self.target_dist_m, 1),
            "cmd_vx": round(float(self.eff_cmd[0]), 2),
            "cmd_vy": round(float(self.eff_cmd[1]), 2),
            "cmd_wz": round(float(self.eff_cmd[2]), 2),
            "act_vx": round(self.act_vx, 2),
            "cruise_vx": round(self.cruise_vx, 2),
            "paused": self.paused,
            "auto_cruise": self.auto_cruise,
            "use_odom_bridge": self.use_odom_bridge,
            "clean_sensor": self.clean_sensor,
            "depth_latency_ms": round(self.depth_latency_ms, 0),
            "odom_latency_ms": round(self.odom_latency_ms, 0),
            "h_drift": float(self.h_drift),
            "onnx_ms": round(self.onnx_ms, 3),
            "status": self.status,
            "sim_speed": self.sim_speed,
        }


def run_interactive_gui(
    onnx_path: Path,
    *,
    course_idx: int = 0,
    cruise_vx: float = 0.80,
    depth_latency_ms: float = 120.0,
    odom_latency_ms: float = 100.0,
    use_odom_bridge: bool = True,
    clean_sensor: bool = False,
    auto_cruise: bool = False,
    seed: int = 42,
) -> None:
    """Launch native MuJoCo 3D interactive viewer with real-time keyboard teleop."""
    import mujoco.viewer

    session = InteractiveSimSession(
        onnx_path=onnx_path,
        course_idx=course_idx,
        cruise_vx=cruise_vx,
        depth_latency_ms=depth_latency_ms,
        odom_latency_ms=odom_latency_ms,
        use_odom_bridge=use_odom_bridge,
        clean_sensor=clean_sensor,
        auto_cruise=auto_cruise,
        seed=seed,
    )

    lock = threading.Lock()
    pending_reset = False
    pending_course_idx: int | None = None
    quit_requested = False

    def key_callback(keycode: int) -> None:
        nonlocal pending_reset, pending_course_idx, quit_requested
        with lock:
            if keycode in (ord("W"), 265):  # W / Up
                session.paused = False
                session.auto_cruise = False
                session.cmd_vx = float(np.clip(session.cmd_vx + 0.15, -0.45, 2.00))
            elif keycode in (ord("S"), 264):  # S / Down
                session.paused = False
                session.auto_cruise = False
                session.cmd_vx = float(np.clip(session.cmd_vx - 0.15, -0.45, 2.00))
            elif keycode in (ord("A"), 263):  # A / Left
                session.paused = False
                session.auto_cruise = False
                session.cmd_wz = float(np.clip(session.cmd_wz + 0.25, -1.0, 1.0))
            elif keycode in (ord("D"), 262):  # D / Right
                session.paused = False
                session.auto_cruise = False
                session.cmd_wz = float(np.clip(session.cmd_wz - 0.25, -1.0, 1.0))
            elif keycode == ord("J"):
                session.paused = False
                session.auto_cruise = False
                session.cmd_vy = float(np.clip(session.cmd_vy + 0.15, -0.4, 0.4))
            elif keycode == ord("L"):
                session.paused = False
                session.auto_cruise = False
                session.cmd_vy = float(np.clip(session.cmd_vy - 0.15, -0.4, 0.4))
            elif keycode == ord("X"):
                session.auto_cruise = False
                session.cmd_vx = session.cmd_vy = session.cmd_wz = 0.0
            elif keycode == ord(" "):
                session.paused = not session.paused
            elif keycode == ord("G"):
                session.paused = False
                session.auto_cruise = not session.auto_cruise
                if not session.auto_cruise:
                    session.cmd_vx = session.cmd_vy = session.cmd_wz = 0.0
            elif keycode == ord("R"):
                pending_reset = True
            elif keycode == ord("B"):
                session.use_odom_bridge = not session.use_odom_bridge
            elif keycode == ord("F"):
                session.clean_sensor = not session.clean_sensor
            elif keycode in (ord("N"), ord("]")):
                pending_course_idx = (session.course_idx + 1) % len(ALL_COURSES)
            elif keycode in (ord("P"), ord("[")):
                pending_course_idx = (session.course_idx - 1) % len(ALL_COURSES)
            elif ord("1") <= keycode <= ord("9"):
                idx = keycode - ord("1")
                if idx < len(ALL_COURSES):
                    pending_course_idx = idx
            elif keycode == ord("0") and len(ALL_COURSES) >= 10:
                pending_course_idx = 9
            elif keycode == 256:  # ESC
                quit_requested = True

    print("\n================ MuJoCo 3D 实时交互控制按键 ================")
    print("  W/S (↑/↓) : 前进/后退调速      A/D (←/→) : 左/右转向")
    print("  J/L       : 左/右横移          X         : 速度清零")
    print("  Space     : 急停/恢复 (验证静止 GRU |dh|==0 抗遗忘!)")
    print("  G         : 切换自动巡航 (Auto-Cruise) / 手动遥控")
    print("  R         : 重置机器人到赛道起点")
    print("  N / P     : 切换下一条/上一条赛道 (或按数字键 1..9, 0)")
    print("  B         : 切换 运控里程计前推桥接 ON / OFF")
    print("  F         : 切换 双目飞点+漂移 NOISY / CLEAN")
    print("  ESC/关窗  : 退出")
    print("============================================================\n")

    while not quit_requested:
        with mujoco.viewer.launch_passive(session.model, session.data, key_callback=key_callback) as viewer:
            viewer.cam.type = mujoco.mjtCamera.mjCAMERA_FREE
            viewer.cam.distance = 2.4
            viewer.cam.azimuth = 132.0
            viewer.cam.elevation = -20.0
            last_print = 0.0

            while viewer.is_running() and not quit_requested:
                t_loop0 = time.perf_counter()
                with lock:
                    if pending_course_idx is not None:
                        next_idx = pending_course_idx
                        pending_course_idx = None
                        session.load_course(next_idx)
                        break  # reopen passive viewer cleanly for the new MjModel
                    if pending_reset:
                        pending_reset = False
                        session.reset_robot()

                session.step_once()

                # Smooth chase lookat while preserving user's mouse orbit/zoom
                viewer.cam.lookat[0] = float(session.data.qpos[0]) + 0.25
                viewer.cam.lookat[1] = float(session.data.qpos[1])
                viewer.cam.lookat[2] = float(session.data.qpos[2]) - 0.05
                viewer.sync()

                now = time.perf_counter()
                if now - last_print >= 0.20:
                    last_print = now
                    t = session.telemetry_dict()
                    sys.stdout.write(
                        f"\r[{t['course']:18s}] {t['status']:18s} | fwd={t['fwd_m']:5.2f}/{t['target_dist_m']:4.1f}m "
                        f"| cmd=({t['cmd_vx']:+.2f},{t['cmd_wz']:+.2f}) act={t['act_vx']:+.2f} "
                        f"| GRU|dh|={t['h_drift']:.1e} | bridge={'ON' if t['use_odom_bridge'] else 'OFF'} "
                        f"| sensor={'CLEAN' if t['clean_sensor'] else 'NOISY'} | onnx={t['onnx_ms']:.2f}ms   "
                    )
                    sys.stdout.flush()

                sleep_s = (0.02 / max(session.sim_speed, 0.2)) - (time.perf_counter() - t_loop0)
                if sleep_s > 0.0:
                    time.sleep(sleep_s)
            else:
                # Viewer window closed by user
                quit_requested = True

    print("\n[MuJoCo GUI] 已退出。")


_WEB_HTML = """<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>AegisW-16 AegisWheel-Parkour 实时交互 Sim2Sim</title>
<style>
  :root { color-scheme: dark; }
  body { margin: 0; font-family: system-ui, -apple-system, sans-serif; background: #10141b; color: #e8edf5; }
  header { padding: 10px 18px; background: #171d27; border-bottom: 1px solid #283244; display: flex; align-items: center; justify-content: space-between; gap: 12px; flex-wrap: wrap; }
  header h1 { margin: 0; font-size: 16px; font-weight: 600; color: #7cc7ff; }
  .badge { font-size: 12px; padding: 3px 9px; border-radius: 99px; background: #223047; color: #b8dcff; }
  .badge.pause { background: #5b2c1a; color: #ffca8a; }
  .badge.goal { background: #184b2c; color: #8dffb2; }
  .badge.fall { background: #5a1c22; color: #ff99a4; }
  .main { display: grid; grid-template-columns: minmax(640px, 980px) 340px; gap: 14px; padding: 14px 18px; align-items: start; }
  @media (max-width: 1080px) { .main { grid-template-columns: 1fr; } }
  .viewer-box { background: #0a0d12; border: 1px solid #283244; border-radius: 10px; overflow: hidden; user-select: none; }
  .viewer-box img { width: 100%; display: block; cursor: grab; }
  .viewer-box img:active { cursor: grabbing; }
  .hint-bar { padding: 8px 12px; font-size: 12px; color: #9eb0c7; background: #141a23; border-top: 1px solid #232c3b; display: flex; justify-content: space-between; flex-wrap: wrap; gap: 8px; }
  .panel { background: #171d27; border: 1px solid #283244; border-radius: 10px; padding: 12px; display: flex; flex-direction: column; gap: 11px; }
  .section-title { font-size: 12px; text-transform: uppercase; letter-spacing: 0.06em; color: #87a0bf; margin-bottom: 4px; }
  .grid2 { display: grid; grid-template-columns: 1fr 1fr; gap: 7px; }
  .grid3 { display: grid; grid-template-columns: 1fr 1fr 1fr; gap: 6px; }
  button, select { background: #222b3a; color: #eef3fb; border: 1px solid #35435a; border-radius: 7px; padding: 8px 10px; font-size: 13px; cursor: pointer; }
  button:hover { background: #2c384c; border-color: #4d6386; }
  button.active { background: #1e5b8f; border-color: #55a9f5; color: #fff; }
  button.warn { background: #6b3617; border-color: #d67e36; }
  button.danger { background: #662229; border-color: #d8525e; }
  .dpad { display: grid; grid-template-columns: repeat(3, 1fr); gap: 6px; }
  .dpad button { padding: 11px 6px; font-weight: 600; }
  .kv { display: grid; grid-template-columns: auto 1fr; gap: 4px 10px; font-size: 13px; font-family: ui-monospace, monospace; background: #10151e; padding: 8px 10px; border-radius: 7px; border: 1px solid #222c3c; }
  .kv .k { color: #8397b2; }
  .kv .v { text-align: right; color: #eaf1fb; }
  label.slider { display: flex; flex-direction: column; gap: 3px; font-size: 12px; color: #aebed3; }
  input[type=range] { width: 100%; accent-color: #4aa3f5; }
  kbd { background: #242f40; border: 1px solid #3c4d66; border-radius: 4px; padding: 1px 5px; font-size: 11px; color: #dce8f8; }
</style>
</head>
<body>
<header>
  <h1>AegisW-16 AegisWheel-Parkour · MuJoCo 3.12 实时交互仿真</h1>
  <div style="display:flex; gap:8px; align-items:center;">
    <span id="statusBadge" class="badge">READY</span>
    <span id="onnxBadge" class="badge">ONNX</span>
  </div>
</header>

<div class="main">
  <div class="viewer-box">
    <img id="streamImg" src="/stream" alt="MuJoCo Live Stream" draggable="false" />
    <div class="hint-bar">
      <span>键盘遥控：<kbd>W</kbd><kbd>S</kbd> 前后 · <kbd>A</kbd><kbd>D</kbd> 转向 · <kbd>J</kbd><kbd>L</kbd> 横移 · <kbd>Space</kbd> 停顿/恢复 · <kbd>G</kbd> 自动巡航 · <kbd>R</kbd> 重置 · <kbd>N</kbd>/<kbd>P</kbd> 换赛道</span>
      <span>鼠标左键拖拽画面旋转视角 · 滚轮缩放</span>
    </div>
  </div>

  <div class="panel">
    <div>
      <div class="section-title">赛道与模型</div>
      <div style="display:flex; flex-direction:column; gap:7px;">
        <select id="courseSelect" onchange="sendCmd({course_idx: parseInt(this.value)})"></select>
        <select id="onnxSelect" onchange="sendCmd({onnx_name: this.value})"></select>
      </div>
    </div>

    <div>
      <div class="section-title">实时控制</div>
      <div class="grid2" style="margin-bottom:7px;">
        <button id="btnCruise" onclick="sendCmd({toggle_cruise: true})">自动巡航 (G)</button>
        <button id="btnPause" class="warn" onclick="sendCmd({toggle_pause: true})">停顿抗遗忘 (Space)</button>
      </div>
      <div class="dpad">
        <button onclick="sendCmd({cam_orbit: [-25, 0]})">↺ 视角</button>
        <button onmousedown="holdDrive(1,0,0)" onmouseup="stopDrive()" onmouseleave="stopDrive()" ontouchstart="holdDrive(1,0,0)" ontouchend="stopDrive()">▲ W 前进</button>
        <button onclick="sendCmd({cam_orbit: [25, 0]})">视角 ↻</button>
        <button onmousedown="holdDrive(0,0,1)" onmouseup="stopDrive()" onmouseleave="stopDrive()" ontouchstart="holdDrive(0,0,1)" ontouchend="stopDrive()">◀ A 左转</button>
        <button onclick="stopDrive(); sendCmd({stop: true})">■ 停止</button>
        <button onmousedown="holdDrive(0,0,-1)" onmouseup="stopDrive()" onmouseleave="stopDrive()" ontouchstart="holdDrive(0,0,-1)" ontouchend="stopDrive()">D 右转 ▶</button>
        <button onclick="sendCmd({prev_course: true})">⏮ 上一条</button>
        <button onmousedown="holdDrive(-0.5,0,0)" onmouseup="stopDrive()" onmouseleave="stopDrive()" ontouchstart="holdDrive(-0.5,0,0)" ontouchend="stopDrive()">▼ S 后退</button>
        <button onclick="sendCmd({next_course: true})">下一条 ⏭</button>
      </div>
      <div class="grid2" style="margin-top:7px;">
        <button class="danger" onclick="sendCmd({reset: true})">重置机器人 (R)</button>
        <button onclick="sendCmd({cam_reset: true})">重置视角</button>
      </div>
    </div>

    <div>
      <div class="section-title">速度与真机传感器开关</div>
      <label class="slider">
        <span>巡航 / 按键速度：<strong id="vxVal">0.80</strong> m/s</span>
        <input id="vxSlider" type="range" min="0.20" max="2.00" step="0.05" value="0.80" oninput="document.getElementById('vxVal').textContent=parseFloat(this.value).toFixed(2)" onchange="sendCmd({cruise_vx: parseFloat(this.value)})" />
      </label>
      <label class="slider" style="margin-top:5px;">
        <span>双目深度延迟：<strong id="depthLagVal">120</strong> ms</span>
        <input id="depthLagSlider" type="range" min="0" max="200" step="20" value="120" oninput="document.getElementById('depthLagVal').textContent=this.value" onchange="sendCmd({depth_latency_ms: parseFloat(this.value)})" />
      </label>
      <label class="slider" style="margin-top:5px;">
        <span>里程计延迟：<strong id="odomLagVal">100</strong> ms</span>
        <input id="odomLagSlider" type="range" min="0" max="200" step="20" value="100" oninput="document.getElementById('odomLagVal').textContent=this.value" onchange="sendCmd({odom_latency_ms: parseFloat(this.value)})" />
      </label>
      <div class="grid2" style="margin-top:7px;">
        <button id="btnBridge" onclick="sendCmd({toggle_bridge: true})">里程计前推: ON (B)</button>
        <button id="btnNoise" onclick="sendCmd({toggle_noise: true})">飞点+漂移: ON (F)</button>
      </div>
    </div>

    <div>
      <div class="section-title">实时遥测</div>
      <div class="kv">
        <span class="k">前进距离</span><span class="v" id="tFwd">0.00 / 8.0 m</span>
        <span class="k">指令 / 实测 vx</span><span class="v" id="tVx">0.00 / 0.00 m/s</span>
        <span class="k">GRU 隐状态漂移 |dh|</span><span class="v" id="tDh">0.00e+00</span>
        <span class="k">ONNX CPU 耗时</span><span class="v" id="tOnnx">0.25 ms</span>
        <span class="k">仿真时间</span><span class="v" id="tTime">0.00 s</span>
      </div>
    </div>
  </div>
</div>

<script>
const keysDown = new Set();
let cruiseVx = 0.80;
let manualActive = false;

function sendCmd(payload) {
  fetch('/api/cmd', {
    method: 'POST',
    headers: {'Content-Type': 'application/json'},
    body: JSON.stringify(payload)
  }).catch(() => {});
}

function pushKeyboardDrive() {
  let vx = 0, vy = 0, wz = 0;
  if (keysDown.has('KeyW') || keysDown.has('ArrowUp')) vx += cruiseVx;
  if (keysDown.has('KeyS') || keysDown.has('ArrowDown')) vx -= 0.40;
  if (keysDown.has('KeyA') || keysDown.has('ArrowLeft')) wz += 0.65;
  if (keysDown.has('KeyD') || keysDown.has('ArrowRight')) wz -= 0.65;
  if (keysDown.has('KeyJ')) vy += 0.30;
  if (keysDown.has('KeyL')) vy -= 0.30;
  sendCmd({manual_vel: [vx, vy, wz]});
}

function holdDrive(sx, sy, sw) {
  manualActive = true;
  sendCmd({manual_vel: [sx * cruiseVx, sy * 0.30, sw * 0.65]});
}
function stopDrive() {
  if (manualActive) {
    manualActive = false;
    sendCmd({manual_vel: [0, 0, 0]});
  }
}

window.addEventListener('keydown', (e) => {
  if (['INPUT', 'SELECT', 'TEXTAREA'].includes(document.activeElement.tagName)) return;
  if (['Space', 'ArrowUp', 'ArrowDown', 'ArrowLeft', 'ArrowRight'].includes(e.code)) e.preventDefault();
  if (e.repeat) return;
  if (['KeyW','KeyS','KeyA','KeyD','KeyJ','KeyL','ArrowUp','ArrowDown','ArrowLeft','ArrowRight'].includes(e.code)) {
    keysDown.add(e.code);
    pushKeyboardDrive();
  } else if (e.code === 'Space') {
    sendCmd({toggle_pause: true});
  } else if (e.code === 'KeyG') {
    sendCmd({toggle_cruise: true});
  } else if (e.code === 'KeyR') {
    sendCmd({reset: true});
  } else if (e.code === 'KeyN') {
    sendCmd({next_course: true});
  } else if (e.code === 'KeyP') {
    sendCmd({prev_course: true});
  } else if (e.code === 'KeyB') {
    sendCmd({toggle_bridge: true});
  } else if (e.code === 'KeyF') {
    sendCmd({toggle_noise: true});
  }
});

window.addEventListener('keyup', (e) => {
  if (keysDown.has(e.code)) {
    keysDown.delete(e.code);
    pushKeyboardDrive();
  }
});

window.addEventListener('blur', () => {
  if (keysDown.size > 0 || manualActive) {
    keysDown.clear();
    manualActive = false;
    sendCmd({manual_vel: [0, 0, 0]});
  }
});

// Mouse drag on video to orbit 3D camera, wheel to zoom
const img = document.getElementById('streamImg');
let dragging = false, lastX = 0, lastY = 0;
img.addEventListener('mousedown', (e) => { dragging = true; lastX = e.clientX; lastY = e.clientY; });
window.addEventListener('mouseup', () => { dragging = false; });
window.addEventListener('mousemove', (e) => {
  if (!dragging) return;
  const dx = e.clientX - lastX, dy = e.clientY - lastY;
  lastX = e.clientX; lastY = e.clientY;
  sendCmd({cam_orbit: [-dx * 0.45, -dy * 0.30]});
});
img.addEventListener('wheel', (e) => {
  e.preventDefault();
  sendCmd({cam_zoom: e.deltaY > 0 ? 0.25 : -0.25});
}, {passive: false});

let populated = false;
async function pollState() {
  try {
    const r = await fetch('/api/state');
    const s = await r.json();
    cruiseVx = s.cruise_vx;
    if (!populated) {
      populated = true;
      const cs = document.getElementById('courseSelect');
      cs.innerHTML = s.courses.map((c, i) => `<option value="${i}">${i+1}. ${c}</option>`).join('');
      const os = document.getElementById('onnxSelect');
      os.innerHTML = s.available_onnx.map((n) => `<option value="${n}">${n}</option>`).join('');
      document.getElementById('vxSlider').value = s.cruise_vx;
      document.getElementById('vxVal').textContent = s.cruise_vx.toFixed(2);
      document.getElementById('depthLagSlider').value = s.depth_latency_ms;
      document.getElementById('depthLagVal').textContent = s.depth_latency_ms;
      document.getElementById('odomLagSlider').value = s.odom_latency_ms;
      document.getElementById('odomLagVal').textContent = s.odom_latency_ms;
    }
    document.getElementById('courseSelect').value = String(s.course_idx);
    document.getElementById('onnxSelect').value = s.onnx;
    document.getElementById('onnxBadge').textContent = s.onnx;

    const sb = document.getElementById('statusBadge');
    sb.textContent = s.status;
    sb.className = 'badge' + (s.paused ? ' pause' : s.status.includes('GOAL') ? ' goal' : (s.status.includes('FLIP') || s.status.includes('FELL')) ? ' fall' : '');

    document.getElementById('btnCruise').className = s.auto_cruise ? 'active' : '';
    document.getElementById('btnPause').className = s.paused ? 'warn active' : 'warn';
    document.getElementById('btnBridge').textContent = `里程计前推: ${s.use_odom_bridge ? 'ON' : 'OFF'} (B)`;
    document.getElementById('btnBridge').className = s.use_odom_bridge ? 'active' : '';
    document.getElementById('btnNoise').textContent = `飞点+漂移: ${s.clean_sensor ? 'CLEAN' : 'ON'} (F)`;
    document.getElementById('btnNoise').className = s.clean_sensor ? '' : 'active';

    document.getElementById('tFwd').textContent = `${s.fwd_m.toFixed(2)} / ${s.target_dist_m.toFixed(1)} m`;
    document.getElementById('tVx').textContent = `${s.cmd_vx.toFixed(2)} / ${s.act_vx.toFixed(2)} m/s`;
    document.getElementById('tDh').textContent = s.h_drift.toExponential(2);
    document.getElementById('tDh').style.color = (s.paused && s.h_drift < 1e-6) ? '#6bff9c' : '#eaf1fb';
    document.getElementById('tOnnx').textContent = `${s.onnx_ms.toFixed(2)} ms`;
    document.getElementById('tTime').textContent = `${s.sim_t.toFixed(2)} s`;
  } catch (e) {}
}
setInterval(pollState, 200);
pollState();
</script>
</body>
</html>
"""


def run_interactive_web(
    onnx_path: Path,
    *,
    course_idx: int = 0,
    cruise_vx: float = 0.80,
    depth_latency_ms: float = 120.0,
    odom_latency_ms: float = 100.0,
    use_odom_bridge: bool = True,
    clean_sensor: bool = False,
    auto_cruise: bool = False,
    host: str = "0.0.0.0",
    port: int = 8080,
    seed: int = 42,
) -> None:
    """Serve live interactive 3D+HUD MuJoCo simulation over HTTP MJPEG (works headless / SSH)."""
    session = InteractiveSimSession(
        onnx_path=onnx_path,
        course_idx=course_idx,
        cruise_vx=cruise_vx,
        depth_latency_ms=depth_latency_ms,
        odom_latency_ms=odom_latency_ms,
        use_odom_bridge=use_odom_bridge,
        clean_sensor=clean_sensor,
        auto_cruise=auto_cruise,
        seed=seed,
    )

    model_dir = Path(__file__).resolve().parents[1] / "pretrained"
    available_onnx = {p.name: p for p in sorted(model_dir.glob("*.onnx"))} if model_dir.is_dir() else {}
    available_onnx.setdefault(onnx_path.name, onnx_path)

    renderer = mujoco.Renderer(session.model, height=480, width=640)
    camera = mujoco.MjvCamera()
    camera.type = mujoco.mjtCamera.mjCAMERA_FREE
    camera.distance = 2.35
    camera.azimuth = 132.0
    camera.elevation = -20.0

    cmd_lock = threading.Lock()
    cmd_queue: deque[dict] = deque()
    # Realistic real-robot joystick slew-rate target for interactive web manual driving ONLY
    # (never affects automated benchmarks/audit/avoidance which step InteractiveSimSession directly!)
    target_manual = [0.0, 0.0, 0.0]
    frame_lock = threading.Lock()
    frame_cond = threading.Condition(frame_lock)
    latest_jpeg: bytes = b""
    frame_seq = 0
    latest_state: dict = {**session.telemetry_dict(), "available_onnx": list(available_onnx.keys())}
    stop_event = threading.Event()

    class _Handler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args) -> None:
            return

        def do_GET(self) -> None:
            if self.path in ("/", "/index.html"):
                body = _WEB_HTML.encode("utf-8")
                self.send_response(HTTPStatus.OK)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
            elif self.path == "/api/state":
                with frame_lock:
                    body = json.dumps(latest_state).encode("utf-8")
                self.send_response(HTTPStatus.OK)
                self.send_header("Content-Type", "application/json")
                self.send_header("Cache-Control", "no-cache")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
            elif self.path == "/stream":
                self.send_response(HTTPStatus.OK)
                self.send_header("Cache-Control", "no-cache, private")
                self.send_header("Pragma", "no-cache")
                self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
                self.end_headers()
                last_sent = -1
                try:
                    while not stop_event.is_set():
                        with frame_cond:
                            frame_cond.wait_for(lambda: frame_seq != last_sent or stop_event.is_set(), timeout=1.0)
                            if stop_event.is_set() or not latest_jpeg:
                                continue
                            jpg = latest_jpeg
                            last_sent = frame_seq
                        self.wfile.write(b"--frame\r\nContent-Type: image/jpeg\r\nContent-Length: " + str(len(jpg)).encode() + b"\r\n\r\n")
                        self.wfile.write(jpg)
                        self.wfile.write(b"\r\n")
                        self.wfile.flush()
                except (BrokenPipeError, ConnectionResetError, OSError):
                    return
            else:
                self.send_error(HTTPStatus.NOT_FOUND)

        def do_POST(self) -> None:
            if self.path == "/api/cmd":
                length = int(self.headers.get("Content-Length", "0"))
                raw = self.rfile.read(length) if length > 0 else b"{}"
                try:
                    payload = json.loads(raw.decode("utf-8"))
                except json.JSONDecodeError:
                    self.send_error(HTTPStatus.BAD_REQUEST)
                    return
                with cmd_lock:
                    cmd_queue.append(payload)
                self.send_response(HTTPStatus.OK)
                self.send_header("Content-Type", "application/json")
                self.end_headers()
                self.wfile.write(b'{"ok":true}')
            else:
                self.send_error(HTTPStatus.NOT_FOUND)

    server = ThreadingHTTPServer((host, port), _Handler)
    server.daemon_threads = True
    srv_thread = threading.Thread(target=server.serve_forever, daemon=True)
    srv_thread.start()

    print("\n======================================================================")
    print(f"  MuJoCo 3.12 浏览器实时交互仿真已启动!")
    print(f"  本机/浏览器打开:  http://127.0.0.1:{port}  (远程请用 http://<服务器IP>:{port})")
    print(f"  SSH 端口转发命令: ssh -L {port}:127.0.0.1:{port} <user>@<server>")
    print("  按 Ctrl+C 停止服务")
    print("======================================================================\n")

    try:
        while not stop_event.is_set():
            t0 = time.perf_counter()

            # Apply all pending browser commands on the main EGL thread
            while True:
                with cmd_lock:
                    if not cmd_queue:
                        break
                    c = cmd_queue.popleft()

                if "course_idx" in c:
                    renderer.close()
                    session.load_course(int(c["course_idx"]))
                    renderer = mujoco.Renderer(session.model, height=480, width=640)
                if c.get("next_course"):
                    renderer.close()
                    session.load_course(session.course_idx + 1)
                    renderer = mujoco.Renderer(session.model, height=480, width=640)
                if c.get("prev_course"):
                    renderer.close()
                    session.load_course(session.course_idx - 1)
                    renderer = mujoco.Renderer(session.model, height=480, width=640)
                if "onnx_name" in c and c["onnx_name"] in available_onnx:
                    session.load_onnx(available_onnx[c["onnx_name"]])
                if c.get("reset"):
                    session.reset_robot()
                    target_manual[:] = [0.0, 0.0, 0.0]
                if c.get("stop"):
                    session.auto_cruise = False
                    target_manual[:] = [0.0, 0.0, 0.0]
                    session.cmd_vx = session.cmd_vy = session.cmd_wz = 0.0
                if c.get("toggle_pause"):
                    session.paused = not session.paused
                if c.get("toggle_cruise"):
                    session.paused = False
                    session.auto_cruise = not session.auto_cruise
                    if not session.auto_cruise:
                        target_manual[:] = [0.0, 0.0, 0.0]
                        session.cmd_vx = session.cmd_vy = session.cmd_wz = 0.0
                if c.get("toggle_bridge"):
                    session.use_odom_bridge = not session.use_odom_bridge
                if c.get("toggle_noise"):
                    session.clean_sensor = not session.clean_sensor
                if "cruise_vx" in c:
                    session.cruise_vx = float(np.clip(c["cruise_vx"], 0.15, 2.00))
                if "depth_latency_ms" in c:
                    session.depth_latency_ms = float(np.clip(c["depth_latency_ms"], 0.0, 240.0))
                if "odom_latency_ms" in c:
                    session.odom_latency_ms = float(np.clip(c["odom_latency_ms"], 0.0, 240.0))
                if "manual_vel" in c:
                    vx, vy, wz = [float(x) for x in c["manual_vel"]]
                    if abs(vx) > 1e-3 or abs(vy) > 1e-3 or abs(wz) > 1e-3:
                        session.paused = False
                        session.auto_cruise = False
                    target_manual[0] = float(np.clip(vx, -0.55, 2.00))
                    target_manual[1] = float(np.clip(vy, -0.45, 0.45))
                    target_manual[2] = float(np.clip(wz, -1.0, 1.0))
                if "cam_orbit" in c:
                    daz, delv = c["cam_orbit"]
                    camera.azimuth = (camera.azimuth + float(daz)) % 360.0
                    camera.elevation = float(np.clip(camera.elevation + float(delv), -75.0, -5.0))
                if "cam_zoom" in c:
                    camera.distance = float(np.clip(camera.distance + float(c["cam_zoom"]), 1.1, 6.0))
                if c.get("cam_reset"):
                    camera.distance = 2.35
                    camera.azimuth = 132.0
                    camera.elevation = -20.0

            if not session.auto_cruise and not session.paused:
                # Smooth real-robot joystick slew-rate ramp (0->2.0 m/s in ~0.55s; eliminates key-tap jerks!)
                dt_pol = 0.02
                session.cmd_vx += float(np.clip(target_manual[0] - session.cmd_vx, -3.6 * dt_pol, 3.6 * dt_pol))
                session.cmd_vy += float(np.clip(target_manual[1] - session.cmd_vy, -2.0 * dt_pol, 2.0 * dt_pol))
                session.cmd_wz += float(np.clip(target_manual[2] - session.cmd_wz, -3.8 * dt_pol, 3.8 * dt_pol))

            session.step_once()

            # Render at 25 Hz (every 2nd 50 Hz policy step) for silky-smooth MJPEG stream
            if session.step_i % 2 == 0:
                camera.lookat[0] = float(session.data.qpos[0]) + 0.30
                camera.lookat[1] = float(session.data.qpos[1])
                camera.lookat[2] = float(session.data.qpos[2]) - 0.05
                renderer.update_scene(session.data, camera=camera)
                rgb = renderer.render()
                hud_bgr = _compose_hud_frame(
                    rgb_cam=rgb,
                    course=session.course_name,
                    sim_t=session.sim_t,
                    fwd_m=session.fwd_m,
                    cmd_vx=float(session.eff_cmd[0]),
                    act_vx=session.act_vx,
                    is_paused=session.paused,
                    h_drift=session.h_drift,
                    onnx_ms=session.onnx_ms,
                    norm_depth=session.runner._last_norm_depth,
                )
                ok, buf = cv2.imencode(".jpg", hud_bgr, [int(cv2.IMWRITE_JPEG_QUALITY), 82])
                if ok:
                    with frame_cond:
                        latest_jpeg = buf.tobytes()
                        frame_seq += 1
                        latest_state = {**session.telemetry_dict(), "available_onnx": list(available_onnx.keys())}
                        frame_cond.notify_all()

            sleep_s = 0.02 - (time.perf_counter() - t0)
            if sleep_s > 0.0:
                time.sleep(sleep_s)
    except KeyboardInterrupt:
        print("\n[MuJoCo Web] 正在关闭...")
    finally:
        stop_event.set()
        with frame_cond:
            frame_cond.notify_all()
        server.shutdown()
        server.server_close()
        renderer.close()


def main() -> None:
    parser = argparse.ArgumentParser(description="MuJoCo 3.12 + ONNX Runtime Sim2Sim Verification")
    parser.add_argument(
        "--model",
        "--onnx",
        dest="onnx",
        type=Path,
        default=Path(__file__).resolve().parents[1] / "pretrained" / "aegiswheel_parkour_v1.onnx",
        help="Path to student policy (.onnx or PyTorch .pt checkpoint)",
    )
    parser.add_argument("--courses", "--course", dest="courses", nargs="+", default=list(ALL_COURSES), choices=list(ALL_COURSES))
    parser.add_argument("--cmd-vx", type=float, default=0.80)
    parser.add_argument("--max-time-s", type=float, default=18.0)
    parser.add_argument("--depth-latency-ms", type=float, default=120.0)
    parser.add_argument("--odom-latency-ms", type=float, default=100.0)
    parser.add_argument("--no-odom-bridge", action="store_true", help="Pure delayed odom without kinematic forward-prop")
    parser.add_argument("--clean-sensor", action="store_true", help="Disable stereo flying pixels & odom drift")
    parser.add_argument("--test-pause", action="store_true", help="Inject >=8.5 s forced stationary pause mid-obstacle")
    parser.add_argument("--pause-duration-s", type=float, default=8.5, help="Duration [s] of mid-obstacle stationary pause (default 8.5)")
    parser.add_argument("--payload-kg", type=float, default=0.0, help="Extra payload mass [kg] mounted on base_link")
    parser.add_argument("--external-push-n", type=float, default=0.0, help="Sustained 2 s lateral+downward external force [N] mid-course")
    parser.add_argument("--record-video", type=Path, default=None, help="Output MP4 video path")
    parser.add_argument("--video-fps", type=int, default=25)
    parser.add_argument("--gui", action="store_true", help="Launch native interactive 3D MuJoCo GUI with keyboard teleop")
    parser.add_argument("--web", action="store_true", help="Launch browser-based interactive 3D+HUD simulator (works headless/SSH)")
    parser.add_argument("--host", type=str, default="0.0.0.0", help="Bind host for --web mode")
    parser.add_argument("--port", type=int, default=8080, help="HTTP port for --web mode")
    parser.add_argument("--auto-cruise", action="store_true", help="Start interactive mode in Auto-Cruise instead of Manual")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    if args.gui and args.web:
        parser.error("Cannot specify both --gui and --web at the same time.")

    if args.gui:
        init_idx = ALL_COURSES.index(args.courses[0])
        run_interactive_gui(
            args.onnx,
            course_idx=init_idx,
            cruise_vx=args.cmd_vx,
            depth_latency_ms=args.depth_latency_ms,
            odom_latency_ms=args.odom_latency_ms,
            use_odom_bridge=not args.no_odom_bridge,
            clean_sensor=args.clean_sensor,
            auto_cruise=args.auto_cruise,
            seed=args.seed,
        )
        return

    if args.web:
        init_idx = ALL_COURSES.index(args.courses[0])
        run_interactive_web(
            args.onnx,
            course_idx=init_idx,
            cruise_vx=args.cmd_vx,
            depth_latency_ms=args.depth_latency_ms,
            odom_latency_ms=args.odom_latency_ms,
            use_odom_bridge=not args.no_odom_bridge,
            clean_sensor=args.clean_sensor,
            auto_cruise=args.auto_cruise,
            host=args.host,
            port=args.port,
            seed=args.seed,
        )
        return

    mode_tag = (
        f"depth_lag={args.depth_latency_ms:.0f}ms, odom_lag={args.odom_latency_ms:.0f}ms, "
        f"bridge={'OFF' if args.no_odom_bridge else 'ON'}, "
        f"noise={'CLEAN' if args.clean_sensor else 'FLYING_PX+DRIFT'}"
        f"{f', +{args.pause_duration_s:.1f}s_PAUSE' if args.test_pause else ''}"
    )
    print(f"\n=== MuJoCo 3.12 Sim2Sim Verification ({args.onnx.name}) ===")
    print(f"    Config: {mode_tag}")
    print("-" * 104)

    all_frames: list[np.ndarray] = []
    results: list[CourseResult] = []
    for idx, c in enumerate(args.courses):
        res, frs = run_course(
            c,
            args.onnx,
            cmd_vx=args.cmd_vx,
            max_time_s=args.max_time_s,
            depth_latency_ms=args.depth_latency_ms,
            odom_latency_ms=args.odom_latency_ms,
            use_odom_bridge=not args.no_odom_bridge,
            clean_sensor=args.clean_sensor,
            test_pause=args.test_pause,
            pause_duration_s=args.pause_duration_s,
            payload_kg=args.payload_kg,
            external_push_n=args.external_push_n,
            record_frames=args.record_video is not None,
            video_fps=args.video_fps,
            seed=args.seed + idx,
        )
        results.append(res)
        all_frames.extend(frs)
        ok_str = "PASS" if res.success else "FAIL"
        pause_str = f"  pause_|dh|={res.mean_pause_dh:.2e}" if args.test_pause else ""
        print(
            f"  [{ok_str}] {res.course:20s} | fwd={res.max_fwd_m:5.2f}/{res.target_dist_m:4.1f}m "
            f"| t={res.duration_s:4.1f}s | vx={res.mean_act_vx:4.2f}/{res.mean_cmd_vx:4.2f} "
            f"| onnx={res.mean_onnx_ms:.2f}ms | {res.terminated_reason:13s}{pause_str}"
        )

    n_pass = sum(1 for r in results if r.success)
    print("-" * 104)
    print(
        f"  SIM2SIM OVERALL: {n_pass}/{len(results)} ({100.0 * n_pass / max(len(results), 1):.1f}%) | "
        f"mean ONNX CPU = {np.mean([r.mean_onnx_ms for r in results]):.3f} ms/step"
    )

    if args.record_video is not None and all_frames:
        _write_mp4(all_frames, args.record_video, fps=args.video_fps)
        print(f"  Saved MuJoCo Sim2Sim video ({len(all_frames)} frames): {args.record_video}")


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Full-Scene Physical Quality Audit & Visual Contact-Sheet Evaluator for AegisWheel-Parkour.

Evaluates EITHER a Stage 1 Teacher (.pt) OR a Stage 2 Student (.onnx) across ALL 22 MuJoCo scenes
at exact 22.5 kg robot mass + 500 Hz PD + hardware JPos clamp, measuring strict
physical quality gates (NOT just fwd >= target!):
  - TRUE pre_hit_lift_cm (front wheel clearance strictly BEFORE first riser contact!)
  - horiz_kicks & nosing_hits (foot vertical-wall & edge impacts)
  - belly_s & shin_s (base & non-foot limb collision duration -> 0.00 s target!)
  - min_LR_cm (minimum left-right front tire center separation -> >= 15.5 cm zero-clash!)
  - step_pct (% of mid-course steps with active stepping < 4 wheels on ground)
  - avg_vx (detects crawl overspeed or AutoPace failure!)
  - vis_vs_blind_act (for Student: causal leg-action diff VISION vs BLIND before obstacles!)
  - Optional MP4 + 4x3 PNG contact sheets for mandatory human/agent visual inspection!
"""
from __future__ import annotations

import argparse
import math
import os
import subprocess
import sys
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "egl")

import cv2
import mujoco
import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
if str(REPO_ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "scripts"))

from scripts import eval_robustness as au
from scripts.sim2sim import _spiral_arc_progress_and_steering
from aegiswheel.calibration import load_stereo_calibration
from aegiswheel.rl.policy_runner import StudentPolicyRunner
from aegiswheel.mjwarp_tgi.world_model import TeacherPolicy as MjWarpTeacherPolicy
from aegiswheel.rl.networks import TeacherActorCritic

FULL_22_COURSES: list[str] = [
    "flat_curbs",
    "crawl_50cm",
    "solid_stairs_18",
    "solid_stairs_20",
    "solid_stairs_24",
    "hollow_stairs_22",
    "tilted_stairs_20",
    "spiral_stairs_solid",
    "spiral_stairs_hollow",
    "slope_up_24deg",
    "slope_down_24deg",
    "boulder_road",
    "gravel_road",
    "sand_dunes",
    "rodent_barrier_35",
    "gap_35",
    "balance_beam_30cm",
    "balance_beam_25cm",
    "balance_beam_20cm",
    "plum_blossom_piles",
    "high_platform_65",
    "combo_industrial",
]

_XS = (np.arange(21, dtype=np.float64) - 10.0) * 0.10 + 0.20
_YS = (np.arange(11, dtype=np.float64) - 5.0) * 0.10
_GX, _GY = np.meshgrid(_XS, _YS, indexing="ij")
_BASE_CELLS = np.stack([_GX.ravel(), _GY.ravel()], axis=-1)
_MJW_XS = np.linspace(-0.60, 1.20, 11, dtype=np.float64)
_MJW_YS = np.array([-0.45, -0.25, -0.12, 0.0, 0.12, 0.25, 0.45], dtype=np.float64)
_MJW_GX, _MJW_GY = np.meshgrid(_MJW_XS, _MJW_YS, indexing="ij")
_MJW_BASE_CELLS = np.stack([_MJW_GX.ravel(), _MJW_GY.ravel()], axis=-1)
_MJW_AHEAD_FAR = np.array([0.03, 0.06, 0.09, 0.12, 0.15, 0.18, 0.22, 0.26, 0.30, 0.35, 0.40], dtype=np.float64)
_MJW_AHEAD_CLOSE = np.array([0.03, 0.06, 0.09, 0.12, 0.15], dtype=np.float64)
_FOOT_DOTS = np.array([[0.0, 0.0], [0.05, 0.0], [-0.05, 0.0], [0.0, 0.05], [0.0, -0.05]], dtype=np.float64)
_GG_WORLD = np.array([1, 0, 0, 0, 0, 0], dtype=np.uint8)
_TIRE_OFF = np.array([[0.0, -0.041, 0.0], [0.0, 0.041, 0.0], [0.0, -0.041, 0.0], [0.0, 0.041, 0.0]], dtype=np.float64)


def _floor_and_ceil_at(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    wx: float,
    wy: float,
    z_start: float,
    cy: float,
    sy: float,
    g1: np.ndarray,
    supersample_thin: bool = True,
) -> tuple[float, float]:
    """Exact MuJoCo floor_z and overhead ceil_under_z matching HeightMap3D (solid/hollow/tunnel/barrier)."""
    down = np.array([0.0, 0.0, -1.0], dtype=np.float64)
    up = np.array([0.0, 0.0, 1.0], dtype=np.float64)
    d = mujoco.mj_ray(model, data, np.array([wx, wy, z_start]), down, _GG_WORLD, 1, -1, g1)
    best_z = (z_start - d) if d > 0 else -0.85
    best_wx, best_wy = wx, wy
    if supersample_thin:
        for sx in (-0.015, 0.015):
            wxs = wx + cy * sx
            wys = wy + sy * sx
            ds = mujoco.mj_ray(model, data, np.array([wxs, wys, z_start]), down, _GG_WORLD, 1, -1, g1)
            if ds > 0:
                zs = z_start - ds
                if zs > best_z + 0.04:
                    best_z, best_wx, best_wy = zs, wxs, wys
    if best_z <= -0.84:
        return -0.85, 10.0

    # Distinguish overhead crawl ceiling slab (thickness >= 8 cm, clearance >= 32 cm above floor below)
    # from walkable solid platforms (solid all the way down) and thin 4 cm hollow stair treads!
    if best_z > 0.35:
        z_probe = max(0.02, min(best_z - 0.12, z_start - 2.70))
        d_up = mujoco.mj_ray(model, data, np.array([best_wx, best_wy, z_probe]), up, _GG_WORLD, 1, -1, g1)
        if d_up > 0.0:
            z_u = z_probe + d_up
            if (best_z - z_u) >= 0.20:
                d_below = mujoco.mj_ray(model, data, np.array([best_wx, best_wy, z_u - 0.01]), down, _GG_WORLD, 1, -1, g1)
                z_below = ((z_u - 0.01) - d_below) if d_below > 0.0 else -0.85
                if 0.32 <= (z_u - z_below) <= 0.80:
                    return float(z_below), float(z_u)
    return float(best_z), 10.0


def _scan_mj_mjwarp_teacher(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    foot_bids: list[int],
    yaw: float,
) -> np.ndarray:
    """Exact 182-dim local 3D scan matching ParkourMDP.policy_scan 1:1."""
    bp = data.qpos[0:3].astype(np.float64)
    cy, sy = math.cos(yaw), math.sin(yaw)
    z_start = bp[2] + 2.5
    g1 = np.empty(1, np.int32)

    b_floor = np.empty(77, dtype=np.float32)
    b_ceil = np.empty(77, dtype=np.float32)
    for i, (lx, ly) in enumerate(_MJW_BASE_CELLS):
        wx = bp[0] + cy * lx - sy * ly
        wy = bp[1] + sy * lx + cy * ly
        fz, cu = _floor_and_ceil_at(model, data, wx, wy, z_start, cy, sy, g1, supersample_thin=True)
        b_floor[i] = float(np.clip(bp[2] - fz, -1.5, 1.5))
        b_ceil[i] = float(np.clip(cu - bp[2], -0.3, 1.2))

    f5_rel = np.empty((4, 5), dtype=np.float32)
    step_far = np.empty(4, dtype=np.float32)
    step_close = np.empty(4, dtype=np.float32)
    for fi, bid in enumerate(foot_bids):
        R_f = data.xmat[bid].reshape(3, 3)
        fp = data.xpos[bid].astype(np.float64) + R_f @ _TIRE_OFF[fi]
        fp[2] -= 0.08  # wheel bottom point
        h_fc, _ = _floor_and_ceil_at(model, data, fp[0], fp[1], z_start, cy, sy, g1, supersample_thin=True)
        for di, (dx, dy) in enumerate(_FOOT_DOTS):
            if di == 0:
                zh = h_fc
            else:
                wx = fp[0] + cy * dx - sy * dy
                wy = fp[1] + sy * dx + cy * dy
                zh, _ = _floor_and_ceil_at(model, data, wx, wy, z_start, cy, sy, g1, supersample_thin=True)
            f5_rel[fi, di] = float(np.clip(fp[2] - zh, -1.0, 1.0))
        far_max = -1e6
        for dx in _MJW_AHEAD_FAR:
            zh, _ = _floor_and_ceil_at(model, data, fp[0] + cy * dx, fp[1] + sy * dx, z_start, cy, sy, g1, supersample_thin=True)
            far_max = max(far_max, zh)
        cls_max = -1e6
        for dx in _MJW_AHEAD_CLOSE:
            zh, _ = _floor_and_ceil_at(model, data, fp[0] + cy * dx, fp[1] + sy * dx, z_start, cy, sy, g1, supersample_thin=True)
            cls_max = max(cls_max, zh)
        step_far[fi] = float(np.clip(far_max - h_fc, 0.0, 0.55))
        step_close[fi] = float(np.clip(cls_max - h_fc, 0.0, 0.55))

    return np.concatenate([b_floor, b_ceil, f5_rel.reshape(-1), step_far, step_close]).astype(np.float32)


def _scan_mj_teacher(model: mujoco.MjModel, data: mujoco.MjData, foot_bids: list[int], yaw: float) -> tuple[np.ndarray, np.ndarray]:
    bp = data.qpos[0:3].astype(np.float64)
    cy, sy = math.cos(yaw), math.sin(yaw)
    down = np.array([0.0, 0.0, -1.0], dtype=np.float64)
    z_start = bp[2] + 2.5
    top_z = np.full(231, bp[2] - 2.0)
    und_z = np.full(231, bp[2] - 2.0)
    hid_z = np.full(231, bp[2] - 2.0)
    g1 = np.empty(1, np.int32)
    for i, (lx, ly) in enumerate(_BASE_CELLS):
        # 5-point x supersampling for thin 3 cm rodent barriers matching MultiHitTerrainScanner!
        wx0 = bp[0] + cy * lx - sy * ly
        wy0 = bp[1] + sy * lx + cy * ly
        d = mujoco.mj_ray(model, data, np.array([wx0, wy0, z_start]), down, _GG_WORLD, 1, -1, g1)
        best_z = (z_start - d) if d > 0 else (bp[2] - 2.0)
        best_wx, best_wy = wx0, wy0
        for sx in (-0.04, -0.02, 0.02, 0.04):
            wxs = bp[0] + cy * (lx + sx) - sy * ly
            wys = bp[1] + sy * (lx + sx) + cy * ly
            ds = mujoco.mj_ray(model, data, np.array([wxs, wys, z_start]), down, _GG_WORLD, 1, -1, g1)
            if ds > 0:
                zs = z_start - ds
                if zs > best_z + 0.18:
                    # Confirm thin spike (< 11 cm)
                    dl = mujoco.mj_ray(model, data, np.array([wxs - 0.055 * cy, wys - 0.055 * sy, z_start]), down, _GG_WORLD, 1, -1, g1)
                    dh = mujoco.mj_ray(model, data, np.array([wxs + 0.055 * cy, wys + 0.055 * sy, z_start]), down, _GG_WORLD, 1, -1, g1)
                    zl = (z_start - dl) if dl > 0 else (bp[2] - 2.0)
                    zh = (z_start - dh) if dh > 0 else (bp[2] - 2.0)
                    if zl < zs - 0.18 and zh < zs - 0.18:
                        best_z, best_wx, best_wy = zs, wxs, wys
        if best_z > bp[2] - 1.99:
            top_z[i] = best_z
            und_z[i] = best_z
            hid_z[i] = best_z
            # Exact MuJoCo multi-hit underside/hidden detection (works for 4 cm hollow treads AND 30 cm crawl roofs!):
            # Cast upward from ground (z_floor = 0.02 m) to detect any floating slab/roof underside!
            if best_z > 0.14:
                d_up = mujoco.mj_ray(model, data, np.array([best_wx, best_wy, 0.015]), -down, _GG_WORLD, 1, -1, g1)
                if 0.05 < d_up < (best_z - 0.02):
                    und_z[i] = 0.015 + d_up
                    hid_z[i] = 0.0
                    # Check if there is an elevated step beneath a hollow tread
                    d_dn = mujoco.mj_ray(model, data, np.array([best_wx, best_wy, und_z[i] - 0.005]), down, _GG_WORLD, 1, -1, g1)
                    if d_dn > 0.0:
                        hid_z[i] = und_z[i] - 0.005 - d_dn

    feet_rel = np.zeros((4, 5), dtype=np.float64)
    for fi, bid in enumerate(foot_bids):
        R_f = data.xmat[bid].reshape(3, 3)
        fp = data.xpos[bid].astype(np.float64) + R_f @ _TIRE_OFF[fi]
        for di, (dx, dy) in enumerate(_FOOT_DOTS):
            wx = fp[0] + cy * dx - sy * dy
            wy = fp[1] + sy * dx + cy * dy
            d = mujoco.mj_ray(model, data, np.array([wx, wy, fp[2] + 0.25]), down, _GG_WORLD, 1, -1, g1)
            zh = (fp[2] + 0.25 - d) if d > 0 else (fp[2] - 2.0)
            feet_rel[fi, di] = np.clip((fp[2] - 0.08) - zh, -2.0, 2.0)
    base_rel = np.concatenate([
        np.clip(bp[2] - top_z, -2.0, 2.0),
        np.clip(bp[2] - und_z, -2.0, 2.0),
        np.clip(bp[2] - hid_z, -2.0, 2.0),
    ])
    return base_rel.astype(np.float32), feet_rel.reshape(-1).astype(np.float32)


def _save_contact_sheet(frames: list[np.ndarray], out_png: Path, cols: int = 4, rows: int = 3) -> None:
    if not frames:
        return
    n_slots = cols * rows
    idxs = np.linspace(0, len(frames) - 1, min(n_slots, len(frames))).astype(int)
    h, w = 270, 360
    canvas = np.zeros((rows * h, cols * w, 3), dtype=np.uint8)
    for slot, fi in enumerate(idxs):
        r, c = divmod(slot, cols)
        tile = cv2.resize(frames[fi], (w, h), interpolation=cv2.INTER_AREA)
        canvas[r * h : (r + 1) * h, c * w : (c + 1) * w] = tile
    out_png.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_png), canvas)


def _write_mp4(frames: list[np.ndarray], out_path: Path, fps: int = 25) -> None:
    if not frames:
        return
    out_path.parent.mkdir(parents=True, exist_ok=True)
    h, w = frames[0].shape[:2]
    proc = subprocess.Popen(
        [
            "ffmpeg", "-y", "-loglevel", "error",
            "-f", "rawvideo", "-vcodec", "rawvideo",
            "-s", f"{w}x{h}", "-pix_fmt", "bgr24", "-r", str(fps),
            "-i", "-",
            "-vcodec", "libx264", "-pix_fmt", "yuv420p", "-crf", "22", "-movflags", "+faststart",
            str(out_path),
        ],
        stdin=subprocess.PIPE,
    )
    assert proc.stdin is not None
    for f in frames:
        proc.stdin.write(np.ascontiguousarray(f).tobytes())
    proc.stdin.close()
    proc.wait()


def eval_course(
    course: str,
    *,
    teacher_pol: TeacherActorCritic | None = None,
    mjwarp_teacher: MjWarpTeacherPolicy | None = None,
    mjwarp_auto_pace: bool = False,
    mjwarp_move_v_th: float = 0.48,
    student_runner: StudentPolicyRunner | None = None,
    calib=None,
    rays_b=None,
    cam_pos_b=None,
    cmd_vx: float = 0.80,
    blind_depth: bool = False,
    drop_odom: bool = False,
    max_s: float = 14.0,
    render_sheet: Path | None = None,
    render_mp4: Path | None = None,
) -> dict:
    model, data, j_qpos, j_qvel, q_nom, _, target_dist, _, base_geoms = au._init_sim(course, target_mass_kg=22.5)
    foot_bids = [mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, f"{p}_wheel_link") for p in ("FR", "FL", "RR", "RL")]
    nonfoot_bids = [i for i in range(1, model.nbody) if i not in foot_bids]

    do_render = (render_sheet is not None) or (render_mp4 is not None)
    renderer = mujoco.Renderer(model, height=480, width=640) if do_render else None
    cam = mujoco.MjvCamera() if do_render else None
    if cam is not None:
        cam.type = mujoco.mjtCamera.mjCAMERA_TRACKING
        cam.trackbodyid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "base_link")
        cam.distance = 2.35
        cam.azimuth = 115.0
        cam.elevation = -20.0

    if student_runner is not None:
        student_runner.reset()
    last_act = np.zeros(16, np.float32)
    rng = np.random.default_rng(77)
    prev_p = data.qpos[0:3].copy()
    prev_yaw = 0.0
    depth_q: list[np.ndarray] = []

    belly_steps = 0
    shin_steps = 0
    kicks = 0
    nosing = 0
    all4_g = 0
    step_g = 0
    min_lr_cm = 999.0
    pre_hit_cm = 0.0
    first_hit: float | None = None
    max_fwd = 0.0
    max_pitch = 0.0
    min_pitch_signed = 0.0
    max_pitch_signed = 0.0
    max_roll = 0.0
    abad_deg_hist: list[float] = []
    sploot_cm_hist: list[float] = []
    tuck_cm_max = 0.0
    vx_hist: list[float] = []
    frames: list[np.ndarray] = []
    status = "timeout"

    # First obstacle x coordinate (for true pre-hit front-leg lift!)
    obs_x0 = 2.00 if course.startswith(("rodent_", "gap_", "high_platform")) else (1.80 if course.startswith(("balance_", "plum_")) else 1.60)

    for step in range(int(round(max_s * 50.0))):
        omega_b, proj_g, q_rel, qd, lin_vel_b, yaw = au._read_prop_inputs(data, j_qpos, j_qvel, q_nom)
        pitch_deg = math.degrees(math.asin(max(-1.0, min(1.0, float(-proj_g[0])))))
        roll_deg = math.degrees(math.atan2(float(proj_g[1]), max(1e-6, float(-proj_g[2]))))
        max_pitch = max(max_pitch, abs(pitch_deg))
        min_pitch_signed = min(min_pitch_signed, pitch_deg)
        max_pitch_signed = max(max_pitch_signed, pitch_deg)
        max_roll = max(max_roll, abs(roll_deg))
        if step >= 20:
            q_all = data.qpos[j_qpos]
            abad_deg_hist.append(float(np.mean(np.abs(q_all[[0, 4, 8, 12]]))) * (180.0 / math.pi))
            R_b = data.xmat[1].reshape(3, 3)
            bp_c = data.qpos[0:3]
            wx_f = [float((R_b.T @ (data.xpos[foot_bids[i]] + data.xmat[foot_bids[i]].reshape(3, 3) @ _TIRE_OFF[i] - bp_c))[0]) for i in range(4)]
            sploot_cm_hist.append(max(0.0, (-0.222 - min(wx_f[2], wx_f[3])) * 100.0))
            tuck_cm_max = max(tuck_cm_max, max(0.0, (0.16 - min(wx_f[0], wx_f[1])) * 100.0))
        if proj_g[2] > -0.20:
            status = "flipped"
            break
        if data.qpos[2] < -0.55:
            status = "pit_fall"
            break

        if course.startswith("spiral_"):
            fwd, wz_cmd, _ = _spiral_arc_progress_and_steering(data.qpos[0:3], yaw, cmd_vx, course)
        else:
            fwd = float(data.qpos[0])
            y = float(data.qpos[1])
            if course.startswith(("balance_beam_", "plum_blossom")):
                wz_cmd = float(np.clip(-0.60 * yaw - 0.30 * y, -0.40, 0.40))
            else:
                wz_cmd = float(np.clip(-0.90 * yaw - 0.30 * y, -0.75, 0.75))
        max_fwd = max(max_fwd, fwd)
        if fwd >= target_dist:
            status = "success"
            break
        cmd = np.array([cmd_vx, 0.0, wz_cmd], dtype=np.float32)

        if mjwarp_teacher is not None:
            is_sub = mjwarp_auto_pace and (0.0 <= cmd_vx < mjwarp_move_v_th) and (abs(wz_cmd) < 0.10)
            is_mv = 0.0 if (is_sub or (abs(cmd_vx) < 0.04 and abs(wz_cmd) < 0.04)) else 1.0
            cmd4 = np.array([0.0, 0.0, 0.0, 0.0], np.float32) if is_mv < 0.5 else np.array([cmd_vx, 0.0, wz_cmd, 1.0], np.float32)
            prop_cmd = np.concatenate([omega_b, proj_g, q_rel, qd, last_act, cmd4]).astype(np.float32)
            scan182 = _scan_mj_mjwarp_teacher(model, data, foot_bids, yaw)
            with torch.no_grad():
                act = np.clip(
                    mjwarp_teacher(torch.from_numpy(prop_cmd).unsqueeze(0), torch.from_numpy(scan182).unsqueeze(0)).squeeze(0).numpy(),
                    -6.0,
                    6.0,
                )
            last_act = act.copy()
        elif teacher_pol is not None:
            b_rel, f_rel = _scan_mj_teacher(model, data, foot_bids, yaw)
            prop = np.concatenate([omega_b, proj_g, q_rel, qd, last_act]).astype(np.float32)
            obs = np.concatenate([prop, cmd, lin_vel_b.astype(np.float32), b_rel, f_rel])
            with torch.no_grad():
                act = np.clip(teacher_pol.act_deterministic(torch.from_numpy(obs).unsqueeze(0)).squeeze(0).numpy(), -6.0, 6.0)
            last_act = act.copy()
        else:
            assert student_runner is not None
            cur_p = data.qpos[0:3].copy()
            od = np.zeros((1, 4), np.float32) if drop_odom else au._compute_real_odom_delta(prev_p, prev_yaw, cur_p, yaw)
            prev_p, prev_yaw = cur_p, yaw
            if blind_depth:
                act = student_runner.step(omega_b, proj_g, q_rel, qd, cmd, norm_depth=np.ones((1, 1, 48, 64), np.float32), odom_delta=od)
            else:
                if step % 2 == 0 and rng.random() > 0.20:
                    depth_q.append(au._render_depth_mj(model, data, calib, rays_b, cam_pos_b, rng))
                raw_d = depth_q.pop(0) if len(depth_q) >= 4 else (depth_q[0] if depth_q else None)
                act = student_runner.step(omega_b, proj_g, q_rel, qd, cmd, raw_depth_m=raw_d, odom_delta=od)

        au._step_pd(model, data, j_qpos, j_qvel, q_nom, act, hw_clamp=True)
        if 1.0 < fwd < target_dist - 0.5:
            vx_hist.append(float(lin_vel_b[0]))

        f_con = set()
        b_hit = False
        s_hit = False
        for ci in range(data.ncon):
            con = data.contact[ci]
            g1, g2 = con.geom1, con.geom2
            b1, b2 = model.geom_bodyid[g1], model.geom_bodyid[g2]
            if (b1 == 0) == (b2 == 0):
                continue
            rb = b2 if b1 == 0 else b1
            f6 = np.zeros(6)
            mujoco.mj_contactForce(model, data, ci, f6)
            if f6[0] < 5.0:
                continue
            if rb in foot_bids:
                f_con.add(rb)
                if f6[0] > 15.0:
                    nz = abs(con.frame[2])
                    if nz < 0.50:
                        kicks += 1
                    elif nz < 0.85:
                        nosing += 1
                    if first_hit is None and nz < 0.65 and fwd > 0.9:
                        first_hit = round(fwd, 2)
            elif g1 in base_geoms or g2 in base_geoms:
                b_hit = True
            elif rb in nonfoot_bids:
                s_hit = True
        if b_hit:
            belly_steps += 1
        if s_hit:
            shin_steps += 1
        if 1.4 < fwd < target_dist - 0.6:
            if len(f_con) == 4:
                all4_g += 1
            else:
                step_g += 1
            R0 = data.xmat[foot_bids[0]].reshape(3, 3)
            R1 = data.xmat[foot_bids[1]].reshape(3, 3)
            p0 = data.xpos[foot_bids[0]] + R0 @ _TIRE_OFF[0]
            p1 = data.xpos[foot_bids[1]] + R1 @ _TIRE_OFF[1]
            min_lr_cm = min(min_lr_cm, float(np.linalg.norm(p1[:2] - p0[:2])) * 100.0)
        if first_hit is None and obs_x0 - 0.70 < fwd < obs_x0 - 0.05:
            for fb in foot_bids[:2]:
                wx = float(data.xpos[fb][0])
                if obs_x0 - 0.38 <= wx <= obs_x0 - 0.06:
                    pre_hit_cm = max(pre_hit_cm, (float(data.xpos[fb][2]) - 0.08) * 100.0)

        if renderer is not None and cam is not None and step % 2 == 0:
            renderer.update_scene(data, camera=cam)
            bgr = cv2.cvtColor(renderer.render(), cv2.COLOR_RGB2BGR)
            cv2.rectangle(bgr, (0, 0), (640, 44), (20, 28, 36), -1)
            cv2.putText(bgr, f"{course} | t={step*0.02:.1f}s x={fwd:.2f}/{target_dist:.1f}m vx={lin_vel_b[0]:+.2f} p={pitch_deg:+.0f}d", (8, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (255, 255, 255), 1, cv2.LINE_AA)
            cv2.putText(bgr, f"preLift={pre_hit_cm:.1f}cm kicks={kicks} nos={nosing} belly={belly_steps*0.02:.2f}s shin={shin_steps*0.02:.2f}s", (8, 37), cv2.FONT_HERSHEY_SIMPLEX, 0.44, (140, 255, 190), 1, cv2.LINE_AA)
            frames.append(bgr)

    if renderer is not None:
        renderer.close()
    if render_sheet is not None:
        _save_contact_sheet(frames, render_sheet)
    if render_mp4 is not None:
        _write_mp4(frames, render_mp4, fps=25)

    tot_m = max(1, all4_g + step_g)
    return {
        "course": course,
        "status": status,
        "fwd_m": round(max_fwd, 2),
        "target_m": round(target_dist, 2),
        "pre_hit_cm": round(pre_hit_cm, 1),
        "kicks": kicks,
        "nosing": nosing,
        "belly_s": round(belly_steps * 0.02, 2),
        "shin_s": round(shin_steps * 0.02, 2),
        "min_lr_cm": round(min_lr_cm, 1) if min_lr_cm < 900 else 0.0,
        "step_pct": round(100.0 * step_g / tot_m, 1),
        "avg_vx": round(float(np.mean(vx_hist)) if vx_hist else 0.0, 2),
        "max_pitch": round(max_pitch, 1),
        "min_p": round(min_pitch_signed, 0),
        "max_p": round(max_pitch_signed, 0),
        "max_roll": round(max_roll, 1),
        "abad_deg": round(float(np.mean(abad_deg_hist)) if abad_deg_hist else 0.0, 1),
        "sploot_cm": round(float(np.mean(sploot_cm_hist)) if sploot_cm_hist else 0.0, 1),
        "tuck_cm": round(tuck_cm_max, 1),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--teacher", type=Path, default=None)
    ap.add_argument("--mjwarp-teacher", type=Path, default=None)
    ap.add_argument("--model", "--onnx", dest="onnx", type=Path, default=None, help="Student policy (.onnx or .pt checkpoint)")
    ap.add_argument("--courses", nargs="+", default=None)
    ap.add_argument("--cmd-vx", type=float, default=0.80)
    ap.add_argument("--sheet-dir", type=Path, default=None)
    ap.add_argument("--mp4-dir", type=Path, default=None)
    ap.add_argument("--blind", action="store_true")
    args = ap.parse_args()

    courses = args.courses if args.courses else FULL_22_COURSES
    teacher_pol = None
    mjwarp_teacher = None
    mjwarp_auto_pace = False
    mjwarp_move_v_th = 0.48
    student_runner = None
    calib = rays_b = cam_pos_b = None
    if args.mjwarp_teacher is not None:
        ck = torch.load(args.mjwarp_teacher, map_location="cpu", weights_only=False)
        mjwarp_teacher = MjWarpTeacherPolicy(
            prop_dim=int(ck.get("prop_cmd_dim", 54)),
            scan_dim=int(ck.get("pol_scan_dim", 182)),
        )
        mjwarp_teacher.load_state_dict(ck.get("pi_ema", ck["pi"]))
        mjwarp_teacher.eval()
        mjwarp_auto_pace = bool(ck.get("auto_pace", False))
        mjwarp_move_v_th = float(ck.get("move_v_th", 0.48))
    elif args.teacher is not None:
        ck = torch.load(args.teacher, map_location="cpu", weights_only=False)
        teacher_pol = TeacherActorCritic(
            obs_dim=int(ck["obs_dim"]),
            critic_obs_dim=int(ck["critic_obs_dim"]),
            action_dim=int(ck["action_dim"]),
            cmd_fwd_move_th=float(ck.get("cmd_fwd_move_th", 0.0)),
            terrain_latent_dim=int(ck.get("terrain_latent_dim", 0)),
        )
        teacher_pol.load_state_dict(ck["model_state_dict"])
        teacher_pol.eval()
    elif args.onnx is not None:
        calib = load_stereo_calibration()
        rays_b, cam_pos_b = au._prep_rays(calib)
        student_runner = StudentPolicyRunner(args.onnx)
    else:
        raise SystemExit("Provide --model (student .onnx/.pt) or --mjwarp-teacher (teacher .pt)")

    n_pass = 0
    for c in courses:
        sp = (args.sheet_dir / f"{c}.png") if args.sheet_dir else None
        mp = (args.mp4_dir / f"{c}.mp4") if args.mp4_dir else None
        r = eval_course(
            c,
            teacher_pol=teacher_pol,
            mjwarp_teacher=mjwarp_teacher,
            mjwarp_auto_pace=mjwarp_auto_pace,
            mjwarp_move_v_th=mjwarp_move_v_th,
            student_runner=student_runner,
            calib=calib,
            rays_b=rays_b,
            cam_pos_b=cam_pos_b,
            cmd_vx=args.cmd_vx,
            blind_depth=args.blind,
            drop_odom=args.blind,
            max_s=18.0 if c in ("combo_industrial", "plum_blossom_piles") else 14.0,
            render_sheet=sp,
            render_mp4=mp,
        )
        if r["status"] == "success":
            n_pass += 1
        print(
            f"{r['course']:21s} | {r['status']:8s} {r['fwd_m']:5.2f}/{r['target_m']:5.2f} | "
            f"preLift={r['pre_hit_cm']:4.1f}cm kicks={r['kicks']:3d} nos={r['nosing']:2d} | "
            f"belly={r['belly_s']:4.2f}s shin={r['shin_s']:4.2f}s | "
            f"abad={r['abad_deg']:4.1f}d sploot={r['sploot_cm']:4.1f}cm tuck={r['tuck_cm']:4.1f}cm "
            f"roll={r['max_roll']:4.1f}d p=[{r['min_p']:+3.0f},{r['max_p']:+3.0f}] vx={r['avg_vx']:4.2f}",
            flush=True,
        )
    print(f"\nSUMMARY: {n_pass}/{len(courses)} PASS", flush=True)


if __name__ == "__main__":
    main()

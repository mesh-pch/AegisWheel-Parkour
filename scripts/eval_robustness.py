"""Comprehensive Real-Robot & Blind-Locomotion MuJoCo Sim2Sim Audit for AegisWheel-Parkour.

Directly validates EVERY failure mode from the locomotion and perception failure modes (Pure-GRU + short-term odom_delta, 100% blind/no-odom walking & stair climbing,
rock-solid reversing, anti-rollover step turns, and 22.5 kg vs 28.5 kg mass robustness):

1. Cold-Start Standing & Symmetry Audit (22.5 kg real mass AND 28.5 kg URDF mass):
   - Standing height, knee torque/sag, ABAD outward-splay torque, L/R symmetry, JPos clipping %,
     5-tick startup GRU ingest -> exact bitwise |dh| == 0.0 stationary freeze.
2. Low-Speed Straightness & Full Speed Envelope (0.15, 0.25, 0.35, 0.50, 1.00, 1.50, 2.00 m/s):
   - Heading drift, lateral crabbing |vy|, 4-wheel rolling smoothness, clipping %.
3. Rock-Solid Reversing (-0.20, -0.45, -0.80 m/s straight, curved -0.50+wz, diagonal -0.45+vy,
   and mid-stair 18 cm reverse-down!):
   - Speed tracking ratio, flat pitch stability, zero forward creep / stall.
4. Real-Robot Step-Contact Anti-Rollover Stress Test (step-contact turn stress test):
   - Drive into a 0.25 m step with vx=1.5, wz=-1.2 -> drop vx->0 holding full wz=-1.2 for 3 s.
5. Blind / No-Odom Resilience Matrix (Normal | No-Odom | Blind-Depth | BOTH-Missing 100% Blind):
   - Flat walk, reverse, in-place turn, solid_stairs_18, solid_stairs_20, hollow_stairs_22,
     slope_up_24deg, boulder_road + 8.5 s mid-stair & mid-slope pauses (|dh| == 0.0, zero drift).
6. Full Parkour Suite under real 150 ms depth latency + 20% frame drops + 0.93x odom scale jitter.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import mujoco
import numpy as np

from scripts.sim2sim import (
    ALL_COURSES,
    _add_box,
    _nominal_q_canon,
    _quat_wxyz_to_rot,
    _quat_wxyz_to_xyzw,
    _spiral_arc_progress_and_steering,
    build_mujoco_course,
)
from aegiswheel import DEFAULT_CALIB_PATH, DEFAULT_URDF_PATH
from aegiswheel.calibration import load_stereo_calibration
from aegiswheel.rl.policy_runner import StudentPolicyRunner
from aegiswheel.robot_cfg import (
    CANONICAL_JOINT_NAMES,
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

LEG_JOINT_INDICES = list(LEG_JOINT_INDICES)
WHEEL_JOINT_INDICES = list(WHEEL_JOINT_INDICES)


def _set_robot_mass(model: mujoco.MjModel, target_total_mass_kg: float) -> float:
    """Adjust base_link mass in MuJoCo to match exact total mass (e.g. 22.5 kg real AegisW-16!)."""
    base_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "base_link")
    cur_total = float(np.sum(model.body_mass))
    delta = target_total_mass_kg - cur_total
    new_base = max(4.0, float(model.body_mass[base_id]) + delta)
    scale = new_base / max(float(model.body_mass[base_id]), 1e-3)
    model.body_mass[base_id] = new_base
    model.body_inertia[base_id] *= scale
    mujoco.mj_setConst(model, mujoco.MjData(model))
    return float(np.sum(model.body_mass))


def _init_sim(course: str, target_mass_kg: float | None = None):
    model, start_z, target_dist = build_mujoco_course(course, DEFAULT_URDF_PATH)
    actual_mass = float(np.sum(model.body_mass))
    if target_mass_kg is not None:
        actual_mass = _set_robot_mass(model, target_mass_kg)
    data = mujoco.MjData(model)

    j_qpos = np.array([model.jnt_qposadr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, n)] for n in CANONICAL_JOINT_NAMES], dtype=np.int32)
    j_qvel = np.array([model.jnt_dofadr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, n)] for n in CANONICAL_JOINT_NAMES], dtype=np.int32)
    q_nom = _nominal_q_canon()

    data.qpos[0:3] = [0.0, 0.0, start_z + 0.405]
    data.qpos[3:7] = [1.0, 0.0, 0.0, 0.0]
    data.qpos[j_qpos] = q_nom
    data.qvel[:] = 0.0
    mujoco.mj_forward(model, data)

    base_bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "base_link")
    robot_body_ids = set()
    for bid in range(1, model.nbody):
        b = bid
        while b > 0:
            if b == base_bid:
                robot_body_ids.add(bid)
                break
            b = int(model.body_parentid[b])
    base_geom_ids = {g for g in range(model.ngeom) if int(model.geom_bodyid[g]) == base_bid}
    return model, data, j_qpos, j_qvel, q_nom, start_z, target_dist, actual_mass, base_geom_ids


def _render_depth_mj(model, data, calib, ray_dirs_b: np.ndarray, cam_pos_b: np.ndarray, rng: np.random.Generator, far_noise: bool = True) -> np.ndarray:
    """Fast calibrated stereo raycast in MuJoCo (48x64) with realistic >1.5m stereo noise."""
    p_w = data.qpos[0:3].astype(np.float64)
    R_wb = _quat_wxyz_to_rot(data.qpos[3:7])
    cam_w = p_w + R_wb @ cam_pos_b
    dirs_w = (R_wb @ ray_dirs_b.T).T  # (N, 3)
    n_rays = dirs_w.shape[0]
    geomid = np.empty(n_rays, dtype=np.int32)
    dist = np.empty(n_rays, dtype=np.float64)
    mujoco.mj_multiRay(
        model,
        data,
        cam_w,
        dirs_w.reshape(-1),
        np.array([1, 0, 0, 1, 0, 0], dtype=np.uint8),
        1,
        1,
        geomid,
        dist,
        None,
        n_rays,
        3.2,
    )
    # Convert Euclidean ray distance -> planar Z-depth along camera optical axis
    z_m = np.where((geomid >= 0) & (dist > 0.0), dist * calib._ray_cos_z, 3.00).astype(np.float32)
    if far_noise:
        z_m = z_m + rng.normal(0.0, 0.008 + 0.012 * np.maximum(z_m - 1.2, 0.0), size=z_m.shape).astype(np.float32)
    return np.clip(z_m, 0.15, 3.00).reshape(48, 64)


def _prep_rays(calib):
    H, W = 48, 64
    K = calib.scaled_intrinsic_matrix(W, H)
    fx, fy, cx, cy = K[0], K[4], K[2], K[5]
    u = (np.arange(W, dtype=np.float64) + 0.5 - cx) / fx
    v = (np.arange(H, dtype=np.float64) + 0.5 - cy) / fy
    uu, vv = np.meshgrid(u, v)
    rays_c = np.stack([uu, vv, np.ones_like(uu)], axis=-1).reshape(-1, 3)
    norms = np.linalg.norm(rays_c, axis=-1, keepdims=True)
    rays_c_unit = rays_c / norms
    calib._ray_cos_z = (1.0 / norms[:, 0]).astype(np.float64)
    R_bc = np.asarray(calib.T_base_cam_rect[:3, :3], dtype=np.float64)
    t_bc = np.asarray(calib.pos_in_base, dtype=np.float64)
    rays_b = (R_bc @ rays_c_unit.T).T
    return rays_b, t_bc


def _step_pd(model, data, j_qpos, j_qvel, q_nom, act, hw_clamp=True):
    """Execute 10 substeps (20 ms @ 500 Hz) with leg position PD + wheel velocity PD + JPos limits."""
    hw_lo = np.array([-0.50, -2.00, -2.72] * 4, dtype=np.float32)
    hw_hi = np.array([0.50, 3.50, -0.70] * 4, dtype=np.float32)
    q_des_leg = q_nom[LEG_JOINT_INDICES] + LEG_ACTION_SCALE * act[LEG_JOINT_INDICES]
    if hw_clamp:
        q_des_leg = np.clip(q_des_leg, hw_lo, hw_hi)
    qd_des_w = WHEEL_ACTION_VEL_SCALE * act[WHEEL_JOINT_INDICES]

    tau_last = np.zeros(16, dtype=np.float32)
    for _ in range(10):
        q = data.qpos[j_qpos].astype(np.float32)
        qd = data.qvel[j_qvel].astype(np.float32)
        tau = np.zeros(16, dtype=np.float32)
        tau[LEG_JOINT_INDICES] = np.clip(
            LEG_KP * (q_des_leg - q[LEG_JOINT_INDICES]) - LEG_KD * qd[LEG_JOINT_INDICES],
            -LEG_EFFORT_LIMIT_NM,
            LEG_EFFORT_LIMIT_NM,
        )
        tau[WHEEL_JOINT_INDICES] = np.clip(
            WHEEL_KD * (qd_des_w - qd[WHEEL_JOINT_INDICES]),
            -WHEEL_EFFORT_LIMIT_NM,
            WHEEL_EFFORT_LIMIT_NM,
        )
        data.qfrc_applied[:] = 0.0
        data.qfrc_applied[j_qvel] = tau
        mujoco.mj_step(model, data)
        tau_last = tau
    return tau_last


def _read_prop_inputs(data, j_qpos, j_qvel, q_nom):
    R_wb = _quat_wxyz_to_rot(data.qpos[3:7])
    R_bw = R_wb.T
    omega_b = data.qvel[3:6].astype(np.float32)
    proj_g = (R_bw @ np.array([0.0, 0.0, -1.0])).astype(np.float32)
    q_rel = (data.qpos[j_qpos][LEG_JOINT_INDICES] - q_nom[LEG_JOINT_INDICES]).astype(np.float32)
    qd = data.qvel[j_qvel].astype(np.float32)
    lin_vel_b = (R_bw @ data.qvel[0:3]).astype(np.float32)
    yaw = math.atan2(R_wb[1, 0], R_wb[0, 0])
    return omega_b, proj_g, q_rel, qd, lin_vel_b, yaw


def _compute_real_odom_delta(prev_p, prev_yaw, cur_p, cur_yaw, xy_scale=0.93, yaw_scale=1.05):
    dp = cur_p - prev_p
    c, s = math.cos(prev_yaw), math.sin(prev_yaw)
    dx = (c * dp[0] + s * dp[1]) * xy_scale
    dy = (-s * dp[0] + c * dp[1]) * xy_scale
    dz = dp[2]
    dyaw = math.atan2(math.sin(cur_yaw - prev_yaw), math.cos(cur_yaw - prev_yaw)) * yaw_scale
    return np.array([[np.clip(dx, -0.10, 0.10), np.clip(dy, -0.10, 0.10), np.clip(dz, -0.06, 0.06), np.clip(dyaw, -0.15, 0.15)]], dtype=np.float32)


def run_standing_audit(runner: StudentPolicyRunner, calib, rays_b, cam_pos_b, mass_kg: float) -> dict:
    model, data, j_qpos, j_qvel, q_nom, start_z, _, actual_mass, _ = _init_sim("flat_curbs", target_mass_kg=mass_kg)
    runner.reset()
    rng = np.random.default_rng(11)
    heights, knee_taus, abad_taus, knee_sags, lr_diffs, pause_dhs = [], [], [], [], [], []
    clip_cnt = 0
    total_cnt = 0
    h_ref = None
    for step in range(300):  # 6.0 s cold-start stand
        omega_b, proj_g, q_rel, qd, _, _ = _read_prop_inputs(data, j_qpos, j_qvel, q_nom)
        raw_d = _render_depth_mj(model, data, calib, rays_b, cam_pos_b, rng) if (step % 2 == 0) else None
        h_prev = runner.h.copy()
        act = runner.step(
            omega_b, proj_g, q_rel, qd, np.array([0.0, 0.0, 0.0], dtype=np.float32),
            raw_depth_m=raw_d, odom_delta=np.zeros((1, 4), dtype=np.float32),
        )
        tau = _step_pd(model, data, j_qpos, j_qvel, q_nom, act)
        if step >= 100:  # settled 2..6 s
            heights.append(float(data.qpos[2] - start_z))
            knee_taus.append(np.abs(tau[[2, 6, 10, 14]]).mean())
            abad_taus.append(np.abs(tau[[0, 4, 8, 12]]).mean())
            q_knee = data.qpos[j_qpos][[2, 6, 10, 14]]
            knee_sags.append(float(np.mean(q_knee - (-1.50))))
            lr_diffs.append(float(max(abs(act[2] - act[6]), abs(act[10] - act[14]), abs(act[1] - act[5]), abs(act[9] - act[13]))))
            q_des_k = -1.5 + 0.25 * act[[2, 6, 10, 14]]
            q_des_a = 0.25 * act[[0, 4, 8, 12]]
            if np.any(q_des_k > -0.705) or np.any(np.abs(q_des_a) > 0.495):
                clip_cnt += 1
            total_cnt += 1
            if step >= 110:
                pause_dhs.append(float(np.max(np.abs(runner.h - h_prev))))
    return {
        "mass_kg": round(actual_mass, 2),
        "height_m": round(float(np.mean(heights)), 4),
        "knee_tau_nm": round(float(np.mean(knee_taus)), 2),
        "abad_tau_nm": round(float(np.mean(abad_taus)), 2),
        "knee_sag_rad": round(float(np.mean(knee_sags)), 3),
        "lr_act_diff": round(float(np.mean(lr_diffs)), 4),
        "clip_pct": round(100.0 * clip_cnt / max(1, total_cnt), 2),
        "max_pause_dh": float(np.max(pause_dhs)) if pause_dhs else 0.0,
        "xy_drift_m": round(float(np.hypot(data.qpos[0], data.qpos[1])), 4),
        "upright": bool(data.qpos[2] > 0.25),
    }


def run_velocity_audit(
    runner: StudentPolicyRunner,
    calib,
    rays_b,
    cam_pos_b,
    cmd_vx: float,
    cmd_vy: float = 0.0,
    cmd_wz: float = 0.0,
    mass_kg: float = 22.5,
    duration_s: float = 5.0,
    blind_depth: bool = False,
    drop_odom: bool = False,
) -> dict:
    model, data, j_qpos, j_qvel, q_nom, _, _, _, _ = _init_sim("flat_curbs", target_mass_kg=mass_kg)
    # Bury curbs so velocity sweep measures clean flat-ground tracking without curb collisions
    for g in range(model.ngeom):
        if model.geom_bodyid[g] == 0 and model.geom_pos[g, 2] > -0.02:
            model.geom_pos[g, 2] -= 20.0
    mujoco.mj_forward(model, data)
    runner.reset()
    rng = np.random.default_rng(17)
    n_steps = int(round(duration_s * 50.0))
    vxs, vys, wzs, pitches, rolls, yaws, wheel_vxs = [], [], [], [], [], [], []
    prev_p = data.qpos[0:3].copy()
    prev_yaw = 0.0
    depth_q: list[np.ndarray] = []
    flipped = False

    for step in range(n_steps):
        omega_b, proj_g, q_rel, qd, lin_vel_b, yaw = _read_prop_inputs(data, j_qpos, j_qvel, q_nom)
        if proj_g[2] > -0.35:
            flipped = True
            break
        cur_p = data.qpos[0:3].copy()
        od = np.zeros((1, 4), dtype=np.float32) if drop_odom else _compute_real_odom_delta(prev_p, prev_yaw, cur_p, yaw)
        prev_p, prev_yaw = cur_p, yaw

        if blind_depth:
            norm_d = np.ones((1, 1, 48, 64), dtype=np.float32)
            raw_d = None
        else:
            norm_d = None
            if step % 2 == 0 and rng.random() > 0.20:
                depth_q.append(_render_depth_mj(model, data, calib, rays_b, cam_pos_b, rng))
            raw_d = depth_q.pop(0) if len(depth_q) >= 4 else (depth_q[0] if depth_q else None)

        act = runner.step(
            omega_b, proj_g, q_rel, qd, np.array([cmd_vx, cmd_vy, cmd_wz], dtype=np.float32),
            raw_depth_m=raw_d, norm_depth=norm_d, odom_delta=od,
        )
        _step_pd(model, data, j_qpos, j_qvel, q_nom, act)
        if step >= 50:  # after 1.0 s acceleration
            vxs.append(float(lin_vel_b[0]))
            vys.append(float(lin_vel_b[1]))
            wzs.append(float(omega_b[2]))
            wheel_vxs.append(float(0.08 * np.mean(qd[WHEEL_JOINT_INDICES])))
            pitches.append(abs(math.degrees(math.asin(max(-1.0, min(1.0, float(-proj_g[0])))))))
            rolls.append(abs(math.degrees(math.asin(max(-1.0, min(1.0, float(proj_g[1])))))))
            yaws.append(abs(math.degrees(yaw)))
    return {
        "cmd": [cmd_vx, cmd_vy, cmd_wz],
        "ok": not flipped,
        "mean_vx": round(float(np.mean(vxs)), 3) if vxs else 0.0,
        "mean_abs_vy": round(float(np.mean(np.abs(vys))), 3) if vys else 0.0,
        "mean_wz": round(float(np.mean(wzs)), 3) if wzs else 0.0,
        "wheel_vx": round(float(np.mean(wheel_vxs)), 3) if wheel_vxs else 0.0,
        "max_yaw_deg": round(float(np.max(yaws)), 1) if yaws else 0.0,
        "max_pitch_deg": round(float(np.max(pitches)), 1) if pitches else 0.0,
        "max_roll_deg": round(float(np.max(rolls)), 1) if rolls else 0.0,
    }


def run_step_turn_anti_rollover(runner: StudentPolicyRunner, calib, rays_b, cam_pos_b, mass_kg: float = 22.5) -> dict:
    """Reproduce exact step-contact yaw turn: hit 0.25m step @ vx=1.5, wz=-1.2 -> drop vx->0, hold wz=-1.2."""
    model, data, j_qpos, j_qvel, q_nom, _, _, _, _ = _init_sim("solid_stairs_24", target_mass_kg=mass_kg)
    runner.reset()
    rng = np.random.default_rng(29)
    prev_p = data.qpos[0:3].copy()
    prev_yaw = 0.0
    max_roll_deg = 0.0
    flipped = False
    for step in range(350):  # 7.0 s
        omega_b, proj_g, q_rel, qd, _, yaw = _read_prop_inputs(data, j_qpos, j_qvel, q_nom)
        roll_deg = abs(math.degrees(math.asin(max(-1.0, min(1.0, float(proj_g[1]))))))
        max_roll_deg = max(max_roll_deg, roll_deg)
        if proj_g[2] > -0.25:
            flipped = True
            break
        cur_p = data.qpos[0:3].copy()
        od = _compute_real_odom_delta(prev_p, prev_yaw, cur_p, yaw)
        prev_p, prev_yaw = cur_p, yaw
        raw_d = _render_depth_mj(model, data, calib, rays_b, cam_pos_b, rng) if (step % 2 == 0) else None
        if step < 90:
            cmd = np.array([1.2, 0.0, 0.0], dtype=np.float32)  # drive right onto first 24 cm riser
        elif step < 140:
            cmd = np.array([1.5, 0.0, -1.2], dtype=np.float32)  # slam into step turning right
        elif step < 290:
            cmd = np.array([0.0, 0.0, -1.2], dtype=np.float32)  # release vx, hold full wz=-1.2 (exact flip trigger!)
        else:
            cmd = np.array([0.0, 0.0, 0.0], dtype=np.float32)   # recover stand
        act = runner.step(omega_b, proj_g, q_rel, qd, cmd, raw_depth_m=raw_d, odom_delta=od)
        _step_pd(model, data, j_qpos, j_qvel, q_nom, act)
    return {"passed": not flipped, "max_roll_deg": round(max_roll_deg, 1)}


def run_course_test(
    runner: StudentPolicyRunner,
    calib,
    rays_b,
    cam_pos_b,
    course: str,
    cmd_vx: float = 0.85,
    mass_kg: float = 22.5,
    blind_depth: bool = False,
    drop_odom: bool = False,
    pause_s: float = 0.0,
    max_s: float = 24.0,
) -> dict:
    model, data, j_qpos, j_qvel, q_nom, _, target_dist, _, _ = _init_sim(course, target_mass_kg=mass_kg)
    runner.reset()
    rng = np.random.default_rng(77)
    prev_p = data.qpos[0:3].copy()
    prev_yaw = 0.0
    depth_q: list[np.ndarray] = []
    max_fwd = 0.0
    paused = False
    pause_rem = 0.0
    pause_done = False
    pause_anchor = None
    max_pause_dh = 0.0
    pause_drift = 0.0
    fail_reason = "timeout"

    for step in range(int(round(max_s * 50.0))):
        omega_b, proj_g, q_rel, qd, _, yaw = _read_prop_inputs(data, j_qpos, j_qvel, q_nom)
        if proj_g[2] > -0.20:
            fail_reason = "flipped"
            break
        if data.qpos[2] < -0.55:
            fail_reason = "pit_fall"
            break
        if course.startswith("spiral_"):
            fwd, wz_cmd, _ = _spiral_arc_progress_and_steering(data.qpos[0:3], yaw, cmd_vx, course)
        else:
            fwd = float(data.qpos[0])
            y = float(data.qpos[1])
            if course.startswith("balance_beam_") or course.startswith("plum_blossom"):
                wz_cmd = float(np.clip(-0.60 * yaw - 0.30 * y, -0.40, 0.40))
            else:
                wz_cmd = float(np.clip(-0.90 * yaw - 0.30 * y, -0.75, 0.75))
        max_fwd = max(max_fwd, fwd)

        if pause_s > 0.0 and (not pause_done) and (not paused) and fwd >= 2.6:
            paused = True
            pause_rem = pause_s
            pause_anchor = data.qpos[0:2].copy()
        if paused:
            pause_rem -= 0.02
            if pause_rem <= 0.0:
                paused = False
                pause_done = True
                pause_drift = float(np.linalg.norm(data.qpos[0:2] - pause_anchor))

        if (not paused) and fwd >= target_dist:
            fail_reason = "success"
            break

        cur_p = data.qpos[0:3].copy()
        od = np.zeros((1, 4), dtype=np.float32) if drop_odom else _compute_real_odom_delta(prev_p, prev_yaw, cur_p, yaw)
        prev_p, prev_yaw = cur_p, yaw

        if blind_depth:
            norm_d = np.ones((1, 1, 48, 64), dtype=np.float32)
            raw_d = None
        else:
            norm_d = None
            if step % 2 == 0 and rng.random() > 0.20:
                depth_q.append(_render_depth_mj(model, data, calib, rays_b, cam_pos_b, rng))
            raw_d = depth_q.pop(0) if len(depth_q) >= 4 else (depth_q[0] if depth_q else None)

        cmd = np.array([0.0, 0.0, 0.0], dtype=np.float32) if paused else np.array([cmd_vx, 0.0, wz_cmd], dtype=np.float32)
        h_prev = runner.h.copy()
        act = runner.step(omega_b, proj_g, q_rel, qd, cmd, raw_depth_m=raw_d, norm_depth=norm_d, odom_delta=od)
        if paused and pause_rem < (pause_s - 1.5):
            max_pause_dh = max(max_pause_dh, float(np.max(np.abs(runner.h - h_prev))))
        _step_pd(model, data, j_qpos, j_qvel, q_nom, act)

    return {
        "course": course,
        "success": fail_reason == "success",
        "reason": fail_reason,
        "fwd_m": round(max_fwd, 2),
        "target_m": round(target_dist, 2),
        "pause_dh": max_pause_dh,
        "pause_drift_m": round(pause_drift, 3),
    }


def run_stair_reverse_test(runner: StudentPolicyRunner, calib, rays_b, cam_pos_b, mass_kg: float = 22.5, blind: bool = False) -> dict:
    """Climb halfway up 18 cm solid stairs, then REVERSE DOWN for 4.5 s (with or without sensors!)."""
    model, data, j_qpos, j_qvel, q_nom, _, _, _, _ = _init_sim("solid_stairs_18", target_mass_kg=mass_kg)
    runner.reset()
    rng = np.random.default_rng(91)
    prev_p = data.qpos[0:3].copy()
    prev_yaw = 0.0
    x_peak = 0.0
    x_after_rev = 0.0
    reversing = False
    rev_steps = 0
    flipped = False
    for step in range(600):
        omega_b, proj_g, q_rel, qd, _, yaw = _read_prop_inputs(data, j_qpos, j_qvel, q_nom)
        if proj_g[2] > -0.25:
            flipped = True
            break
        x_now = float(data.qpos[0])
        if (not reversing) and x_now >= 2.75:
            reversing = True
            x_peak = x_now
        cur_p = data.qpos[0:3].copy()
        od = np.zeros((1, 4), dtype=np.float32) if blind else _compute_real_odom_delta(prev_p, prev_yaw, cur_p, yaw)
        prev_p, prev_yaw = cur_p, yaw
        norm_d = np.ones((1, 1, 48, 64), dtype=np.float32) if blind else None
        raw_d = None if blind else (_render_depth_mj(model, data, calib, rays_b, cam_pos_b, rng) if step % 2 == 0 else None)
        wz_cmd = float(np.clip(-0.90 * yaw, -0.5, 0.5))
        cmd = np.array([-0.45, 0.0, wz_cmd], dtype=np.float32) if reversing else np.array([0.75, 0.0, wz_cmd], dtype=np.float32)
        act = runner.step(omega_b, proj_g, q_rel, qd, cmd, raw_depth_m=raw_d, norm_depth=norm_d, odom_delta=od)
        _step_pd(model, data, j_qpos, j_qvel, q_nom, act)
        if reversing:
            rev_steps += 1
            x_after_rev = float(data.qpos[0])
            if rev_steps >= 225:  # 4.5 s reverse down
                break
    rev_dist = max(0.0, x_peak - x_after_rev) if reversing else 0.0
    return {"passed": (not flipped) and reversing and (rev_dist >= 0.90), "x_peak": round(x_peak, 2), "rev_dist_m": round(rev_dist, 2), "flipped": flipped}


def run_stair_prelift_audit(
    runner: StudentPolicyRunner,
    calib,
    rays_b,
    cam_pos_b,
    mass_kg: float = 22.5,
) -> list[dict]:
    """Measure proactive pre-step front-foot lift BEFORE touching step 1 + horizontal riser kicks (VISION vs BLIND)."""
    out = []
    for course in ["solid_stairs_20", "solid_stairs_24", "hollow_stairs_22"]:
        for mode_name, blind in [("VISION", False), ("BLIND", True)]:
            model, data, j_qpos, j_qvel, q_nom, _, tgt, _, _ = _init_sim(course, target_mass_kg=mass_kg)
            bnames = [mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, i) for i in range(model.nbody)]
            foot_bids = [i for i, n in enumerate(bnames) if n and "_wheel_link" in n]
            front_bids = [i for i in foot_bids if bnames[i].startswith(("FR_", "FL_"))]
            step_xs = sorted(
                set(
                    round(float(model.geom_pos[g, 0] - model.geom_size[g, 0]), 2)
                    for g in range(model.ngeom)
                    if model.geom_bodyid[g] == 0 and model.geom_pos[g, 2] > 0.05
                )
            )
            x0 = step_xs[0] if step_xs else 1.60
            runner.reset()
            rng = np.random.default_rng(77)
            prev_p, prev_yaw = data.qpos[0:3].copy(), 0.0
            depth_q: list[np.ndarray] = []
            pre_lift_z: list[float] = []
            horiz_kicks = 0
            nosing_hits = 0
            success = False
            for s in range(700):
                ob, pg, qr, qd, _, yaw = _read_prop_inputs(data, j_qpos, j_qvel, q_nom)
                cp = data.qpos[0:3].copy()
                if cp[0] >= tgt:
                    success = True
                    break
                if pg[2] > -0.20:
                    break
                od = np.zeros((1, 4), np.float32) if blind else _compute_real_odom_delta(prev_p, prev_yaw, cp, yaw)
                prev_p, prev_yaw = cp, yaw
                if blind:
                    norm_d = np.ones((1, 1, 48, 64), np.float32)
                    raw_d = None
                else:
                    norm_d = None
                    if s % 2 == 0 and rng.random() > 0.20:
                        depth_q.append(_render_depth_mj(model, data, calib, rays_b, cam_pos_b, rng))
                    raw_d = depth_q.pop(0) if len(depth_q) >= 4 else (depth_q[0] if depth_q else None)
                wz = float(np.clip(-0.9 * yaw - 0.3 * cp[1], -0.75, 0.75))
                act = runner.step(ob, pg, qr, qd, np.array([0.80, 0.0, wz], np.float32), raw_depth_m=raw_d, norm_depth=norm_d, odom_delta=od)
                _step_pd(model, data, j_qpos, j_qvel, q_nom, act)
                for wb in front_bids:
                    wx, _, wz_p = data.xpos[wb]
                    if x0 - 0.35 <= wx <= x0 - 0.09:
                        pre_lift_z.append(float(wz_p - 0.08))
                for ci in range(data.ncon):
                    con = data.contact[ci]
                    b1, b2 = model.geom_bodyid[con.geom1], model.geom_bodyid[con.geom2]
                    if b1 in foot_bids or b2 in foot_bids:
                        nz = abs(con.frame[2])
                        f6 = np.zeros(6)
                        mujoco.mj_contactForce(model, data, ci, f6)
                        if f6[0] > 15.0:
                            if nz < 0.50:
                                horiz_kicks += 1
                            elif nz < 0.85:
                                nosing_hits += 1
            out.append(
                {
                    "course": course,
                    "mode": mode_name,
                    "success": success,
                    "fwd_m": round(float(cp[0]), 2),
                    "pre_lift_cm": round(max(pre_lift_z) * 100.0, 1) if pre_lift_z else 0.0,
                    "horiz_kicks": horiz_kicks,
                    "nosing_hits": nosing_hits,
                }
            )
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="MuJoCo Sim2Sim Locomotion, Blind-Recovery, and Pre-Lift Robustness Suite")
    parser.add_argument("--model", "--onnx", dest="onnx", type=Path, default=Path(__file__).resolve().parents[1] / "pretrained" / "aegiswheel_parkour_v1.onnx")
    parser.add_argument("--mass", type=float, default=22.5, help="Robot mass in kg (default 22.5)")
    parser.add_argument("--out-json", type=Path, default=None)
    args = parser.parse_args()

    calib = load_stereo_calibration(DEFAULT_CALIB_PATH)
    rays_b, cam_pos_b = _prep_rays(calib)
    runner = StudentPolicyRunner(args.onnx)
    is_v_b = runner.cmd_fwd_move_th > 0.0
    print(f"=== AegisWheel-Parkour Audit: {args.onnx.name} (pure_gru={runner.is_pure_gru}, cmd_th={runner.cmd_fwd_move_th:.2f}) ===")

    report: dict = {"onnx": str(args.onnx), "cmd_fwd_move_th": runner.cmd_fwd_move_th}

    # 1. Standing at BOTH 22.5 kg (real unloaded) and 28.5 kg (URDF / +6 kg)
    report["stand_22_5kg"] = run_standing_audit(runner, calib, rays_b, cam_pos_b, 22.5)
    report["stand_28_5kg"] = run_standing_audit(runner, calib, rays_b, cam_pos_b, 28.5)
    print("1. Standing 22.5kg:", report["stand_22_5kg"])
    print("   Standing 28.5kg:", report["stand_28_5kg"])

    # 2. Forward speeds (real 22.5 kg)
    fwd_speeds = [0.25, 0.50, 1.00, 1.50, 2.00] if is_v_b else [0.15, 0.25, 0.35, 0.50, 1.00, 1.50, 2.00]
    report["fwd_speeds"] = [run_velocity_audit(runner, calib, rays_b, cam_pos_b, vx, mass_kg=args.mass) for vx in fwd_speeds]
    print("2. Forward speeds:")
    for r in report["fwd_speeds"]:
        print(f"   cmd={r['cmd'][0]:+.2f} -> vx={r['mean_vx']:+.3f} (wheel={r['wheel_vx']:+.3f}) |vy|={r['mean_abs_vy']:.3f} yaw_max={r['max_yaw_deg']:.1f}deg ok={r['ok']}")

    # 3. Rock-Solid Reversing (straight, curved, diagonal, 100% blind, and mid-stair reverse-down!)
    rev_tests = [
        ("rev_0.20", -0.20, 0.0, 0.0, False, False),
        ("rev_0.45", -0.45, 0.0, 0.0, False, False),
        ("rev_0.80", -0.80, 0.0, 0.0, False, False),
        ("rev_curve", -0.50, 0.0, 0.50, False, False),
        ("rev_diag", -0.45, 0.18, 0.0, False, False),
        ("rev_both_blind", -0.50, 0.0, 0.0, True, True),
    ]
    report["reversing"] = {}
    print("3. Reversing:")
    for name, vx, vy, wz, bd, do in rev_tests:
        r = run_velocity_audit(runner, calib, rays_b, cam_pos_b, vx, vy, wz, mass_kg=args.mass, blind_depth=bd, drop_odom=do)
        report["reversing"][name] = r
        print(f"   {name:15s}: cmd=[{vx:+.2f},{vy:+.2f},{wz:+.2f}] -> vx={r['mean_vx']:+.3f} wz={r['mean_wz']:+.2f} pitch_max={r['max_pitch_deg']:.1f}deg ok={r['ok']}")
    report["reversing"]["stair_18_rev_normal"] = run_stair_reverse_test(runner, calib, rays_b, cam_pos_b, args.mass, blind=False)
    report["reversing"]["stair_18_rev_blind"] = run_stair_reverse_test(runner, calib, rays_b, cam_pos_b, args.mass, blind=True)
    print("   stair_18_rev_normal:", report["reversing"]["stair_18_rev_normal"])
    print("   stair_18_rev_blind :", report["reversing"]["stair_18_rev_blind"])

    # 4. Real-Robot Step-Contact Anti-Rollover Replay
    report["step_turn_anti_rollover"] = run_step_turn_anti_rollover(runner, calib, rays_b, cam_pos_b, args.mass)
    print("4. Step-Turn Anti-Rollover:", report["step_turn_anti_rollover"])

    # 5. Blind / No-Odom Resilience Matrix (stairs + slope + boulders + 8.5s pause!)
    matrix_cases = [
        ("solid_stairs_18", "normal", False, False, 0.0),
        ("solid_stairs_18", "no_odom", False, True, 0.0),
        ("solid_stairs_18", "blind_depth", True, False, 0.0),
        ("solid_stairs_18", "BOTH_BLIND", True, True, 0.0),
        ("solid_stairs_20", "BOTH_BLIND", True, True, 0.0),
        ("hollow_stairs_22", "BOTH_BLIND", True, True, 0.0),
        ("slope_up_24deg", "BOTH_BLIND", True, True, 0.0),
        ("boulder_road", "BOTH_BLIND", True, True, 0.0),
        ("solid_stairs_20", "pause_8.5s", False, False, 8.5),
        ("slope_up_24deg", "pause_8.5s", False, False, 8.5),
        ("solid_stairs_18", "BOTH_BLIND_pause_8.5s", True, True, 8.5),
    ]
    report["blind_matrix"] = []
    print("5. Blind / No-Odom / Pause Resilience Matrix (22.5 kg):")
    for c, tag, bd, do, ps in matrix_cases:
        r = run_course_test(runner, calib, rays_b, cam_pos_b, c, cmd_vx=0.75, mass_kg=args.mass, blind_depth=bd, drop_odom=do, pause_s=ps, max_s=30.0 if ps > 0 else 22.0)
        r["mode"] = tag
        report["blind_matrix"].append(r)
        print(f"   {c:20s} [{tag:21s}]: {'PASS' if r['success'] else 'FAIL':4s} ({r['reason']}) {r['fwd_m']:.2f}/{r['target_m']:.2f}m" + (f" pause_dh={r['pause_dh']:.1e} drift={r['pause_drift_m']:.3f}m" if ps > 0 else ""))

    # 6. Core Parkour Courses (normal sensors with 150ms lag & 20% drop, 22.5 kg)
    parkour_courses = [
        "flat_curbs", "crawl_50cm", "solid_stairs_24", "hollow_stairs_22",
        "spiral_stairs_solid", "slope_up_24deg", "slope_down_24deg",
        "boulder_road", "rodent_barrier_35", "high_platform_55",
        "gap_35", "balance_beam_25cm", "plum_blossom_piles", "combo_industrial",
    ]
    report["parkour"] = []
    print("6. Core Parkour Suite (22.5 kg, 150ms depth lag + 20% drops + 0.93x odom):")
    for c in parkour_courses:
        r = run_course_test(runner, calib, rays_b, cam_pos_b, c, cmd_vx=0.80, mass_kg=args.mass)
        report["parkour"].append(r)
        print(f"   {c:22s}: {'PASS' if r['success'] else 'FAIL':4s} ({r['reason']}) {r['fwd_m']:.2f}/{r['target_m']:.2f}m")

    # 7. Proactive Pre-Lift & Stair Riser-Kick Audit (VISION ON vs BLIND)
    report["stair_prelift"] = run_stair_prelift_audit(runner, calib, rays_b, cam_pos_b, args.mass)
    print("7. Stair Proactive Pre-Lift & Riser-Kick Audit (22.5 kg):")
    for r in report["stair_prelift"]:
        print(f"   {r['course']:16s} [{r['mode']:6s}]: {'PASS' if r['success'] else 'FAIL':4s} fwd={r['fwd_m']:4.2f}m pre_lift={r['pre_lift_cm']:4.1f}cm horiz_kicks={r['horiz_kicks']:3d} nosing={r['nosing_hits']:3d}")

    if args.out_json is not None:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(json.dumps(report, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()

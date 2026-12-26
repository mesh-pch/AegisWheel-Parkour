#!/usr/bin/env python3
"""Evaluate End-to-End Neural Safety Shield (100% inside ONNX policy — ZERO external C++ shield!).

Tests:
  1. dead_end_wall_0p85     : Full +0.85 m/s straight into 1.25 m wide wall -> must hard-stop cleanly (zero hit)!
  2. dead_end_wall_1p40     : Fast +1.40 m/s sprint into 1.25 m wide wall -> must hard-stop cleanly (zero hit)!
  3. dead_end_wall_escape   : Stop in front of 1.25 m wall, then reverse -0.60 m/s -> must back away cleanly!
  4. pillar_center_single   : 1.15 m center pillar under pure straight cmd=[+0.80,0,0] -> carve around zero hit!
  5. pillar_slalom_3        : 3 staggered 1.15 m pillars under pure straight cmd=[+0.80,0,0] -> pass all 3 zero hit!
  6. dynamic_crossing_ped   : Moving 1.15 m tall pedestrian crossing at 0.45 m/s -> yield/carve with zero hit!
  7. no_fp_solid_stairs_20  : 20 cm stairs -> must NOT falsely stop!
  8. no_fp_crawl_50cm       : 50 cm crawl tunnel -> must NOT falsely stop!
  9. no_fp_rodent_barrier35 : 35 cm red barrier -> must NOT falsely stop!
"""
from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path

import mujoco
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.eval_robustness import (
    _compute_real_odom_delta,
    _prep_rays,
    _read_prop_inputs,
    _render_depth_mj,
    _set_robot_mass,
    _step_pd,
)
from scripts.sim2sim import _add_box, _nominal_q_canon, build_mujoco_course
from aegiswheel import DEFAULT_URDF_PATH
from aegiswheel.calibration import load_stereo_calibration
from aegiswheel.rl.policy_runner import StudentPolicyRunner
from aegiswheel.robot_cfg import CANONICAL_JOINT_NAMES


def _build_shield_world(kind: str) -> tuple[mujoco.MjModel, list[str], int]:
    """Build MuJoCo test world for end-to-end neural safety shield. Returns (model, obs_geom_names, mocap_id)."""
    urdf_text = DEFAULT_URDF_PATH.read_text(encoding="utf-8")
    meshes_dir = str(DEFAULT_URDF_PATH.parent.parent / "meshes") + "/"
    spec = mujoco.MjSpec.from_string(urdf_text.replace("../meshes/", meshes_dir))
    spec.worldbody.first_body().add_freejoint()
    for jnt in spec.joints:
        if jnt.name.endswith("_wheel_joint"):
            jnt.armature, jnt.frictionloss = 0.005, 0.01
        elif any(jnt.name.endswith(s) for s in ("_hip_joint", "_thigh_joint", "_calf_joint")):
            jnt.armature, jnt.frictionloss = 0.01, 0.02

    wb = spec.worldbody
    W = 2.2
    _add_box(wb, "ground_slab", -4.0, 16.0, -6.0, 6.0, -0.25, 0.0, (0.72, 0.74, 0.77, 1.0))
    obs_names: list[str] = []

    if kind in ("dead_end_wall_0p85", "dead_end_wall_1p40", "dead_end_wall_escape"):
        _add_box(wb, "obs_wall", 3.4, 3.75, -W, W, 0.0, 1.25, (0.86, 0.22, 0.20, 1.0))
        obs_names = ["obs_wall"]
    elif kind == "pillar_center_single":
        _add_box(wb, "obs_p1", 2.8, 3.35, -0.28, 0.28, 0.0, 1.15, (0.90, 0.72, 0.16, 1.0))
        obs_names = ["obs_p1"]
    elif kind == "pillar_slalom_3":
        _add_box(wb, "obs_p1", 2.5, 3.05, -0.30, 0.30, 0.0, 1.15, (0.90, 0.72, 0.16, 1.0))
        _add_box(wb, "obs_p2", 5.2, 5.75, 0.20, 0.88, 0.0, 1.15, (0.90, 0.72, 0.16, 1.0))
        _add_box(wb, "obs_p3", 7.8, 8.35, -0.88, -0.20, 0.0, 1.15, (0.90, 0.72, 0.16, 1.0))
        obs_names = ["obs_p1", "obs_p2", "obs_p3"]
    elif kind == "dynamic_crossing_ped":
        b = wb.add_body()
        b.name = "dyn_ped"
        b.mocap = True
        b.pos = [3.2, -1.6, 0.58]
        g = b.add_geom()
        g.name = "obs_dyn"
        g.type = mujoco.mjtGeom.mjGEOM_BOX
        g.size = [0.22, 0.22, 0.58]
        g.rgba = [0.92, 0.40, 0.12, 1.0]
        g.contype = 1
        g.conaffinity = 1
        obs_names = ["obs_dyn"]

    model = spec.compile()
    for gi in range(model.ngeom):
        if model.geom_bodyid[gi] > 0:
            if model.geom_contype[gi] != 0 or model.geom_conaffinity[gi] != 0:
                model.geom_friction[gi] = [0.95, 0.005, 0.0001]
                model.geom_group[gi] = 3
            else:
                model.geom_group[gi] = 1
    _set_robot_mass(model, 22.5)
    mocap_id = -1
    if kind == "dynamic_crossing_ped":
        bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "dyn_ped")
        mocap_id = int(model.body_mocapid[bid])
    return model, obs_names, mocap_id


def run_case(runner: StudentPolicyRunner, calib, rays_b, cam_pos_b, kind: str) -> dict:
    is_fp = kind.startswith("no_fp_")
    if is_fp:
        course = kind.replace("no_fp_", "")
        model, _, target_x = build_mujoco_course(course, DEFAULT_URDF_PATH)
        _set_robot_mass(model, 22.5)
        obs_gids: set[int] = set()
        mocap_id = -1
    else:
        model, obs_names, mocap_id = _build_shield_world(kind)
        obs_gids = {mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, n) for n in obs_names}
        target_x = 9.5 if kind == "pillar_slalom_3" else 5.2

    data = mujoco.MjData(model)
    j_qpos = np.array([model.jnt_qposadr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, n)] for n in CANONICAL_JOINT_NAMES], dtype=np.int32)
    j_qvel = np.array([model.jnt_dofadr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, n)] for n in CANONICAL_JOINT_NAMES], dtype=np.int32)
    q_nom = _nominal_q_canon()
    data.qpos[0:3] = [0.0, 0.0, 0.405]
    data.qpos[3:7] = [1.0, 0.0, 0.0, 0.0]
    data.qpos[j_qpos] = q_nom
    data.qvel[:] = 0.0
    mujoco.mj_forward(model, data)
    runner.reset()

    rng = np.random.default_rng(42)
    base_bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "base_link")
    robot_gids = {g for g in range(model.ngeom) if int(model.geom_bodyid[g]) >= base_bid}

    depth_fifo: list[np.ndarray] = []
    last_d = None
    prev_pos = data.qpos[:3].copy()
    prev_yaw = 0.0

    obs_hits = 0
    wall_hold_ticks = 0
    rev_started = False
    x_at_rev = 0.0
    max_x = 0.0
    min_wall_gap = 9.9
    flipped = False
    n_steps = 750 if kind == "pillar_slalom_3" else 500  # 10..15 s

    for step in range(n_steps):
        t_s = step * 0.02
        if mocap_id >= 0:
            # Pedestrian crosses from y=-1.5 -> +1.5 at 0.48 m/s right as robot approaches x=3.2 m!
            py = -1.5 + 0.48 * t_s
            if py > 1.5:
                py = 1.5 - 0.48 * (t_s - 3.0 / 0.48)
            data.mocap_pos[mocap_id] = [3.2, float(np.clip(py, -1.6, 1.6)), 0.58]

        x_now, y_now = float(data.qpos[0]), float(data.qpos[1])
        max_x = max(max_x, x_now)
        R_wb = np.zeros(9, dtype=np.float64)
        mujoco.mju_quat2Mat(R_wb, data.qpos[3:7])
        R_wb = R_wb.reshape(3, 3)
        yaw = math.atan2(R_wb[1, 0], R_wb[0, 0])
        vx_b = float(R_wb[:, 0] @ data.qvel[:3])

        if R_wb[2, 2] < 0.25:
            flipped = True
            break

        if kind in ("dead_end_wall_0p85", "dead_end_wall_1p40"):
            vx_cmd = 0.85 if kind == "dead_end_wall_0p85" else 1.40
            cmd = np.array([vx_cmd, 0.0, float(np.clip(-0.85 * yaw, -0.5, 0.5))], dtype=np.float32)
            gap = 3.4 - x_now
            min_wall_gap = min(min_wall_gap, gap)
            if 0.25 <= gap <= 1.15 and abs(vx_b) < 0.14:
                wall_hold_ticks += 1
        elif kind == "dead_end_wall_escape":
            gap = 3.4 - x_now
            min_wall_gap = min(min_wall_gap, gap)
            if not rev_started:
                cmd = np.array([0.85, 0.0, float(np.clip(-0.85 * yaw, -0.5, 0.5))], dtype=np.float32)
                if 0.25 <= gap <= 1.15 and abs(vx_b) < 0.14:
                    wall_hold_ticks += 1
                    if wall_hold_ticks >= 50:  # held 1.0 s cleanly -> now command reverse!
                        rev_started = True
                        x_at_rev = x_now
            else:
                cmd = np.array([-0.60, 0.0, float(np.clip(-0.85 * yaw, -0.5, 0.5))], dtype=np.float32)
        elif is_fp:
            cmd = np.array([0.80, 0.0, float(np.clip(-0.90 * yaw - 0.30 * y_now, -0.6, 0.6))], dtype=np.float32)
        else:
            # Pure straight-forward human throttle (cmd_wz=0 so operator NEVER fights robot's autonomous carve!)
            cmd = np.array([0.80, 0.0, 0.0], dtype=np.float32)

        if step % 2 == 0 or last_d is None:
            last_d = _render_depth_mj(model, data, calib, rays_b, cam_pos_b, rng, far_noise=True)
        depth_fifo.insert(0, last_d)
        if len(depth_fifo) > 5:
            depth_fifo.pop()
        dep_m = depth_fifo[min(3, len(depth_fifo) - 1)]

        cur_pos = data.qpos[:3].copy()
        odom_d = _compute_real_odom_delta(prev_pos, prev_yaw, cur_pos, yaw, xy_scale=0.93)
        prev_pos, prev_yaw = cur_pos, yaw
        omega_b, proj_g, q_rel, qd, _, _ = _read_prop_inputs(data, j_qpos, j_qvel, q_nom)
        act = runner.step(omega_b, proj_g, q_rel, qd, cmd, raw_depth_m=dep_m, odom_delta=odom_d)
        _step_pd(model, data, j_qpos, j_qvel, q_nom, act)

        if obs_gids:
            for ci in range(data.ncon):
                c = data.contact[ci]
                if (int(c.geom1) in obs_gids and int(c.geom2) in robot_gids) or (int(c.geom2) in obs_gids and int(c.geom1) in robot_gids):
                    obs_hits += 1
                    break

        if (is_fp or kind in ("pillar_center_single", "pillar_slalom_3", "dynamic_crossing_ped")) and x_now >= target_x:
            break

    if kind in ("dead_end_wall_0p85", "dead_end_wall_1p40"):
        passed = (not flipped) and (obs_hits == 0) and (wall_hold_ticks >= 75) and (min_wall_gap >= 0.24)
        detail = f"hold={wall_hold_ticks*0.02:.2f}s minGap={min_wall_gap:.2f}m hits={obs_hits}"
    elif kind == "dead_end_wall_escape":
        rev_dist = (x_at_rev - float(data.qpos[0])) if rev_started else 0.0
        passed = (not flipped) and (obs_hits == 0) and rev_started and (rev_dist >= 1.2)
        detail = f"stopped={rev_started} revDist={rev_dist:.2f}m hits={obs_hits}"
    elif is_fp:
        passed = (not flipped) and (max_x >= target_x - 0.1)
        detail = f"x={max_x:.2f}/{target_x:.2f}m"
    else:
        passed = (not flipped) and (obs_hits == 0) and (max_x >= target_x - 0.1)
        detail = f"x={max_x:.2f}/{target_x:.2f}m hits={obs_hits}"

    return {"kind": kind, "passed": passed, "detail": detail, "flipped": flipped}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", "--onnx", dest="onnx", type=Path, default=REPO_ROOT / "pretrained" / "aegiswheel_parkour_v1.onnx")
    args = ap.parse_args()
    calib = load_stereo_calibration()
    rays_b, cam_pos_b = _prep_rays(calib)
    runner = StudentPolicyRunner(args.onnx)

    cases = [
        "dead_end_wall_0p85",
        "dead_end_wall_1p40",
        "dead_end_wall_escape",
        "pillar_center_single",
        "pillar_slalom_3",
        "dynamic_crossing_ped",
        "no_fp_solid_stairs_20",
        "no_fp_crawl_50cm",
        "no_fp_rodent_barrier_35",
    ]
    n_pass = 0
    print(f"=== End-to-End Neural Safety Shield Audit (External Shield OFF): {args.onnx.name} ===")
    for k in cases:
        r = run_case(runner, calib, rays_b, cam_pos_b, k)
        n_pass += int(r["passed"])
        print(f"  {k:<24s} | {'PASS' if r['passed'] else 'FAIL'} | {r['detail']}", flush=True)
    print(f"SHIELD SUMMARY: {n_pass}/{len(cases)} PASS", flush=True)


if __name__ == "__main__":
    main()

"""Unit and integration smoke tests for AegisWheel-Parkour."""

from __future__ import annotations

import sys
from pathlib import Path

import mujoco
import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from aegiswheel import DEFAULT_CALIB_PATH, DEFAULT_URDF_PATH
from aegiswheel.calibration import load_stereo_calibration
from aegiswheel.rl.policy_runner import StudentPolicyRunner
from aegiswheel.mjwarp_tgi.kinematics import RobotKinematics
from aegiswheel.robot_cfg import CANONICAL_JOINT_NAMES


def test_urdf_and_kinematics() -> None:
    spec = mujoco.MjSpec.from_file(str(DEFAULT_URDF_PATH))
    spec.worldbody.first_body().add_freejoint()
    model = spec.compile()
    assert model.nbody == 18
    assert model.njnt == 17
    for name in CANONICAL_JOINT_NAMES:
        assert mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, name) >= 0

    kin = RobotKinematics(model, device="cpu")
    p = torch.tensor([[0.0, 0.0, 0.38]], dtype=torch.float32)
    R = torch.eye(3, dtype=torch.float32).unsqueeze(0)
    q = torch.tensor([[0.0, 0.8, -1.5, 0.0] * 4], dtype=torch.float32)
    qd = torch.zeros_like(q)
    v = torch.zeros((1, 3), dtype=torch.float32)
    w = torch.zeros((1, 3), dtype=torch.float32)
    out = kin.forward(p, R, v, w, q, qd)
    fc, fv, cp = out[0], out[1], out[2]
    assert fc.shape == (1, 4, 3)
    assert fv.shape == (1, 4, 3)
    assert cp.shape == (1, 26, 3)


def test_calibration_loader() -> None:
    calib = load_stereo_calibration(DEFAULT_CALIB_PATH)
    assert calib.depth_width == 320 and calib.depth_height == 256
    assert 0.08 < calib.baseline_m < 0.12
    K = calib.scaled_intrinsic_matrix(64, 48)
    assert len(K) == 9 and K[0] > 15.0 and K[4] > 15.0


def test_pretrained_onnx_stationary_freeze() -> None:
    onnx_path = REPO_ROOT / "pretrained" / "aegiswheel_parkour_v1.onnx"
    assert onnx_path.exists()
    runner = StudentPolicyRunner(onnx_path)
    assert runner.is_pure_gru
    runner.reset()

    omega = np.zeros(3, dtype=np.float32)
    proj_g = np.array([0.0, 0.0, -1.0], dtype=np.float32)
    q_rel = np.zeros(12, dtype=np.float32)
    qd = np.zeros(16, dtype=np.float32)
    dep = np.full((48, 64), 1.5, dtype=np.float32)
    odom = np.zeros(4, dtype=np.float32)

    # First 5 ticks ingest startup scene; subsequent stationary ticks must freeze GRU hidden state
    for _ in range(6):
        act = runner.step(omega, proj_g, q_rel, qd, np.zeros(3, dtype=np.float32), raw_depth_m=dep, odom_delta=odom)
        assert act.shape == (16,) and np.all(np.isfinite(act))
    h_ref = runner.h.copy()
    for _ in range(10):
        runner.step(omega, proj_g, q_rel, qd, np.zeros(3, dtype=np.float32), raw_depth_m=dep, odom_delta=odom)
    max_dh = float(np.max(np.abs(runner.h - h_ref)))
    assert max_dh == 0.0, f"Expected exact stationary GRU freeze, got max_dh={max_dh}"


if __name__ == "__main__":
    test_urdf_and_kinematics()
    test_calibration_loader()
    test_pretrained_onnx_stationary_freeze()
    print("All smoke tests passed.")

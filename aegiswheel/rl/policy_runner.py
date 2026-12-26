"""Simulation policy runner for AegisWheel-Parkour visual student policies.

Supports evaluating either:
- a lightweight ``.onnx`` student policy via ONNX Runtime (CPU, no PyTorch required), or
- a trained PyTorch ``.pt`` / ``.pth`` student checkpoint directly via ``StudentActorCritic``.
"""

from __future__ import annotations

import math
import time
from collections import deque
from pathlib import Path

import cv2
import numpy as np

from aegiswheel import DEFAULT_CALIB_PATH
from aegiswheel.calibration import load_stereo_calibration
from aegiswheel.sensors.depth_artifacts import despeckle_depth_numpy


class DepthPreprocessor:
    """Deterministic 3x3 despeckle + resize + metric depth normalizer matching training."""

    def __init__(
        self,
        target_height: int = 48,
        target_width: int = 64,
        depth_min_m: float = 0.15,
        depth_max_m: float = 3.00,
        apply_despeckle: bool = True,
        despeckle_jump_thresh_m: float = 0.18,
    ) -> None:
        self.target_height = int(target_height)
        self.target_width = int(target_width)
        self.depth_min_m = float(depth_min_m)
        self.depth_max_m = float(depth_max_m)
        self.apply_despeckle = bool(apply_despeckle)
        self.despeckle_jump_thresh_m = float(despeckle_jump_thresh_m)

    def preprocess_metric(self, depth_m: np.ndarray) -> np.ndarray:
        """Clean, despeckle, and resize ``(H_src, W_src)`` metric depth [m] -> ``(48, 64)`` float32 [m]."""
        d = np.asarray(depth_m, dtype=np.float32).copy()
        invalid = (~np.isfinite(d)) | (d <= 0.0)
        d[invalid] = self.depth_max_m
        np.clip(d, self.depth_min_m, self.depth_max_m, out=d)

        if self.apply_despeckle and (d.shape[0] != self.target_height or d.shape[1] != self.target_width):
            d = despeckle_depth_numpy(
                d,
                jump_thresh_m=self.despeckle_jump_thresh_m,
                depth_min_m=self.depth_min_m,
                depth_max_m=self.depth_max_m,
            )

        if d.shape[0] != self.target_height or d.shape[1] != self.target_width:
            d = cv2.resize(d, (self.target_width, self.target_height), interpolation=cv2.INTER_AREA)

        if self.apply_despeckle:
            d = despeckle_depth_numpy(
                d,
                jump_thresh_m=self.despeckle_jump_thresh_m,
                depth_min_m=self.depth_min_m,
                depth_max_m=self.depth_max_m,
            )
        return d

    def normalize_metric(self, depth_48x64_m: np.ndarray) -> np.ndarray:
        """Convert ``(48, 64)`` metric depth [m] -> ``(1, 1, 48, 64)`` float32 in ``[0, 1]``."""
        norm = (np.asarray(depth_48x64_m, dtype=np.float32) - self.depth_min_m) / max(
            self.depth_max_m - self.depth_min_m, 1e-6
        )
        np.clip(norm, 0.0, 1.0, out=norm)
        return norm[None, None, :, :].astype(np.float32)

    def __call__(self, depth_m: np.ndarray) -> np.ndarray:
        return self.normalize_metric(self.preprocess_metric(depth_m))


def _quat_xyzw_to_yaw(q: np.ndarray) -> float:
    qx, qy, qz, qw = float(q[0]), float(q[1]), float(q[2]), float(q[3])
    return math.atan2(2.0 * (qw * qz + qx * qy), 1.0 - 2.0 * (qy * qy + qz * qz))


def _quat_mul_z_rot(dyaw: float, q_xyzw: np.ndarray) -> np.ndarray:
    cz, sz = math.cos(0.5 * dyaw), math.sin(0.5 * dyaw)
    x, y, z, w = float(q_xyzw[0]), float(q_xyzw[1]), float(q_xyzw[2]), float(q_xyzw[3])
    out = np.array(
        [cz * x - sz * y, cz * y + sz * x, cz * z + sz * w, cz * w - sz * z],
        dtype=np.float32,
    )
    out /= max(float(np.linalg.norm(out)), 1e-8)
    return out


class OdomPoseHistory:
    """Timestamped pose ring buffer used in MuJoCo delayed-odometry simulation."""

    def __init__(self, max_len: int = 250) -> None:
        self._buf: deque[tuple[float, np.ndarray, np.ndarray]] = deque(maxlen=int(max_len))

    def clear(self) -> None:
        self._buf.clear()

    @property
    def latest(self) -> tuple[float, np.ndarray, np.ndarray] | None:
        if not self._buf:
            return None
        t, p, q = self._buf[-1]
        return t, p.copy(), q.copy()

    def push(self, timestamp_s: float, pos_odom: np.ndarray, quat_xyzw: np.ndarray) -> None:
        p = np.asarray(pos_odom, dtype=np.float32).reshape(3).copy()
        q = np.asarray(quat_xyzw, dtype=np.float32).reshape(4).copy()
        n = float(np.linalg.norm(q))
        if n > 1e-8:
            q /= n
        self._buf.append((float(timestamp_s), p, q))

    def query(self, target_timestamp_s: float) -> tuple[np.ndarray, np.ndarray] | None:
        if not self._buf:
            return None
        if target_timestamp_s <= self._buf[0][0]:
            return self._buf[0][1].copy(), self._buf[0][2].copy()
        if target_timestamp_s >= self._buf[-1][0]:
            return self._buf[-1][1].copy(), self._buf[-1][2].copy()
        for i in range(len(self._buf) - 1, 0, -1):
            t1, p1, q1 = self._buf[i]
            t0, p0, q0 = self._buf[i - 1]
            if t0 <= target_timestamp_s <= t1:
                alpha = float((target_timestamp_s - t0) / max(t1 - t0, 1e-6))
                p = (1.0 - alpha) * p0 + alpha * p1
                if float(np.dot(q0, q1)) < 0.0:
                    q1 = -q1
                q = (1.0 - alpha) * q0 + alpha * q1
                q /= max(float(np.linalg.norm(q)), 1e-8)
                return p.astype(np.float32), q.astype(np.float32)
        return self._buf[-1][1].copy(), self._buf[-1][2].copy()


class DelayedOdomForwardPropagator:
    """Fuses delayed external odometry with local kinematics for MuJoCo sensor-lag simulation."""

    def __init__(self, max_len: int = 250) -> None:
        self.ext_history = OdomPoseHistory(max_len=max_len)
        self.loco_history = OdomPoseHistory(max_len=max_len)
        self._has_align = False
        self._dyaw_align = 0.0
        self._t_align = np.zeros(3, dtype=np.float32)

    def clear(self) -> None:
        self.ext_history.clear()
        self.loco_history.clear()
        self._has_align = False
        self._dyaw_align = 0.0
        self._t_align.fill(0.0)

    def push_loco(self, timestamp_s: float, pos_loco: np.ndarray, quat_xyzw: np.ndarray) -> None:
        self.loco_history.push(timestamp_s, pos_loco, quat_xyzw)

    def push_external_odom(self, timestamp_s: float, pos_ext: np.ndarray, quat_xyzw: np.ndarray) -> None:
        self.ext_history.push(timestamp_s, pos_ext, quat_xyzw)
        loco_at_ext = self.loco_history.query(timestamp_s)
        if loco_at_ext is not None:
            p_l, q_l = loco_at_ext
            p_e = np.asarray(pos_ext, dtype=np.float32).reshape(3)
            q_e = np.asarray(quat_xyzw, dtype=np.float32).reshape(4)
            dyaw = math.atan2(
                math.sin(_quat_xyzw_to_yaw(q_e) - _quat_xyzw_to_yaw(q_l)),
                math.cos(_quat_xyzw_to_yaw(q_e) - _quat_xyzw_to_yaw(q_l)),
            )
            c, s = math.cos(dyaw), math.sin(dyaw)
            rot_pl = np.array([c * p_l[0] - s * p_l[1], s * p_l[0] + c * p_l[1], p_l[2]], dtype=np.float32)
            self._dyaw_align = dyaw
            self._t_align = p_e - rot_pl
            self._has_align = True

    def _apply_align(self, pos_loco: np.ndarray, quat_loco: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        c, s = math.cos(self._dyaw_align), math.sin(self._dyaw_align)
        p_fused = np.array(
            [
                self._t_align[0] + c * pos_loco[0] - s * pos_loco[1],
                self._t_align[1] + s * pos_loco[0] + c * pos_loco[1],
                self._t_align[2] + pos_loco[2],
            ],
            dtype=np.float32,
        )
        return p_fused, _quat_mul_z_rot(self._dyaw_align, quat_loco)

    def get_current_pose(self) -> tuple[np.ndarray, np.ndarray] | None:
        if self._has_align and self.loco_history.latest is not None:
            _, p_l, q_l = self.loco_history.latest
            return self._apply_align(p_l, q_l)
        if self.ext_history.latest is not None:
            _, p_e, q_e = self.ext_history.latest
            return p_e, q_e
        if self.loco_history.latest is not None:
            _, p_l, q_l = self.loco_history.latest
            return p_l, q_l
        return None


def compute_motion_gate(
    prop: np.ndarray,
    cmd: np.ndarray,
    ep_step: int,
    *,
    prop_motion_deadband: float = 0.055,
    prop_motion_ramp: float = 0.150,
    startup_ingest_steps: int = 5,
    cmd_fwd_move_th: float = 0.0,
) -> tuple[np.ndarray, float]:
    """Compute effective velocity command and proprioception-based GRU freeze gate ``g_move``."""
    cvx, cvy, cwz = float(cmd[0, 0]), float(cmd[0, 1]), float(cmd[0, 2])
    if cmd_fwd_move_th > 0.0 and (cvx >= -0.04) and (cvx < cmd_fwd_move_th) and (abs(cvy) < 0.08) and (abs(cwz) < 0.08):
        cmd_eff = np.zeros((1, 3), dtype=np.float32)
    else:
        cmd_eff = cmd.astype(np.float32).copy()

    evx, evy, ewz = float(cmd_eff[0, 0]), float(cmd_eff[0, 1]), float(cmd_eff[0, 2])
    cmd_mag = float(np.sqrt(evx * evx + evy * evy + (0.30 * ewz) ** 2 + 1e-12))
    if cmd_mag >= 0.04 or (startup_ingest_steps > 0 and ep_step < startup_ingest_steps):
        g_move = 1.0
    else:
        wx, wy, wz = float(prop[0, 0]), float(prop[0, 1]), float(prop[0, 2])
        w_gyro = float(np.sqrt(wx * wx + wy * wy + wz * wz + 1e-12))
        qd_all = prop[0, 18:34]
        v_wheel = 0.25 * 0.080 * float(np.sum(np.abs(qd_all[[3, 7, 11, 15]])))
        v_leg = float(np.max(np.abs(qd_all[[0, 1, 2, 4, 5, 6, 8, 9, 10, 12, 13, 14]])))
        motion = float(np.sqrt(v_wheel * v_wheel + (0.30 * w_gyro) ** 2 + (0.06 * v_leg) ** 2 + 1e-12))
        denom = max(prop_motion_ramp - prop_motion_deadband, 1e-3)
        g_move = float(np.clip((motion - prop_motion_deadband) / denom, 0.0, 1.0))

    cmd_gate = np.array([[cmd_eff[0, 0], cmd_eff[0, 1], cmd_eff[0, 2], g_move]], dtype=np.float32)
    return cmd_gate, g_move


def apply_parking_brake(
    actions_raw: np.ndarray,
    prop: np.ndarray,
    cmd_eff: np.ndarray,
    action_clip: float = 6.0,
) -> np.ndarray:
    """Apply pure-IMU wheel parking brake when standing still and clip actions to ``[-6, 6]``."""
    actions = actions_raw.astype(np.float32).copy()
    is_stand = (abs(float(cmd_eff[0, 0])) < 0.04) and (abs(float(cmd_eff[0, 1])) < 0.04) and (abs(float(cmd_eff[0, 2])) < 0.04)
    if is_stand and actions.shape[-1] == 16 and prop.shape[-1] >= 34:
        w_idx = [3, 7, 11, 15]
        g_x = float(prop[0, 3])
        qd_all = prop[0, 18:34]
        qd_w = qd_all[w_idx]
        qd_w_max = float(np.max(np.abs(qd_w)))
        g_settle = float(np.clip((4.0 - qd_w_max) / 2.5, 0.0, 1.0))
        qd_common = 0.25 * float(np.sum(qd_w))
        is_flat = abs(g_x) <= 0.10
        a_w_mean = 0.25 * float(np.sum(actions[0, w_idx]))
        for idx in w_idx:
            a_raw = float(actions[0, idx])
            a_diff = a_raw - a_w_mean
            qd_i = float(qd_all[idx])
            if is_flat:
                a_park = float(np.clip(a_diff - 0.08 * qd_common - 0.02 * qd_i, -0.75, 0.75))
            else:
                a_park = float(np.clip(a_raw - 0.10 * qd_common - 0.02 * qd_i, -1.35, 1.35))
            actions[0, idx] = a_raw + g_settle * (a_park - a_raw)
    return np.clip(actions, -action_clip, action_clip)


def load_student_checkpoint(ckpt_path: Path | str, device: str = "cpu"):
    """Load a Stage 2 PyTorch ``StudentActorCritic`` checkpoint for simulation evaluation."""
    import torch
    from aegiswheel.rl.networks import StudentActorCritic

    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    state_dict = ckpt["model_state_dict"]
    has_aux = any(k.startswith("aux_head.") for k in state_dict.keys())
    has_teacher_actor = any(k.startswith("teacher_actor.") for k in state_dict.keys())
    teacher_head_actor = bool(ckpt.get("teacher_head_actor", has_teacher_actor))
    inferred_moe = int(state_dict["blind_resid_mlp.router.2.weight"].shape[0]) if "blind_resid_mlp.router.2.weight" in state_dict else 0
    moe_experts = int(ckpt.get("moe_experts", inferred_moe))
    inferred_lat = int(state_dict["latent_ln.weight"].shape[0]) if "latent_ln.weight" in state_dict else 0
    terrain_latent_dim = int(ckpt.get("terrain_latent_dim", inferred_lat))
    has_explicit_proj = any(k.startswith("explicit_proj.") for k in state_dict.keys())
    has_tr_net = any(k.startswith("tr_net.") for k in state_dict.keys())
    use_start_trnet = bool(ckpt.get("use_start_trnet", has_tr_net)) and (not teacher_head_actor)
    pie_explicit_actor = (bool(ckpt.get("pie_explicit_actor", has_explicit_proj)) or use_start_trnet) and (not teacher_head_actor)
    default_vis_skip = teacher_head_actor or pie_explicit_actor or use_start_trnet
    vis_skip_action = bool(ckpt.get("vis_skip_action", default_vis_skip))

    student = StudentActorCritic(
        prop_dim=int(ckpt.get("prop_dim", 50)),
        cmd_dim=int(ckpt.get("cmd_dim", 3)),
        odom_delta_dim=int(ckpt.get("odom_delta_dim", 4)),
        critic_obs_dim=int(ckpt.get("critic_obs_dim", 304)),
        priv_target_dim=int(ckpt.get("priv_target_dim", 185)),
        action_dim=int(ckpt.get("action_dim", 16)),
        in_channels=1,
        image_height=int(ckpt.get("image_height", 48)),
        image_width=int(ckpt.get("image_width", 64)),
        gru_dim=int(ckpt.get("gru_dim", 256)),
        use_local_map=False,
        vis_skip_action=vis_skip_action,
        pie_explicit_actor=pie_explicit_actor,
        use_start_trnet=use_start_trnet,
        teacher_head_actor=teacher_head_actor,
        moe_experts=moe_experts,
        terrain_latent_dim=terrain_latent_dim,
        enable_motion_gated_gru=bool(ckpt.get("enable_motion_gated_gru", True)),
        prop_motion_deadband=float(ckpt.get("prop_motion_deadband", 0.055)),
        prop_motion_ramp=float(ckpt.get("prop_motion_ramp", 0.150)),
        startup_ingest_steps=int(ckpt.get("startup_ingest_steps", 5)),
        cmd_fwd_move_th=float(ckpt.get("cmd_fwd_move_th", 0.0)),
        enable_aux_memory_head=has_aux,
    )
    student.load_state_dict(state_dict, strict=False)
    student.to(device)
    student.eval()
    return student, ckpt


class StudentPolicyRunner:
    """50 Hz MuJoCo simulation runner for Pure-GRU visual student policies (``.onnx`` or ``.pt``)."""

    def __init__(
        self,
        model_path: Path | str,
        params_dir: Path | str = DEFAULT_CALIB_PATH,
        gru_dim: int = 256,
        cmd_fwd_move_th: float = 0.0,
    ) -> None:
        self.model_path = Path(model_path)
        self.calib = load_stereo_calibration(params_dir)
        self.preprocessor = DepthPreprocessor()
        self.odom_bridge = DelayedOdomForwardPropagator(max_len=250)

        self.cmd_fwd_move_th: float = float(cmd_fwd_move_th)
        self.prop_motion_deadband: float = 0.055
        self.prop_motion_ramp: float = 0.150
        self.startup_ingest_steps: int = 5
        self.hardware_target_clamp: bool = True
        self.is_pure_gru: bool = True

        self._session = None
        self._torch_student = None
        if self.model_path.suffix.lower() in (".pt", ".pth"):
            student, ckpt = load_student_checkpoint(self.model_path, device="cpu")
            self._torch_student = student
            self.gru_dim = int(ckpt.get("gru_dim", gru_dim))
            self.cmd_fwd_move_th = float(ckpt.get("cmd_fwd_move_th", self.cmd_fwd_move_th))
            self.prop_motion_deadband = float(ckpt.get("prop_motion_deadband", self.prop_motion_deadband))
            self.prop_motion_ramp = float(ckpt.get("prop_motion_ramp", self.prop_motion_ramp))
            self.startup_ingest_steps = int(ckpt.get("startup_ingest_steps", self.startup_ingest_steps))
        else:
            import onnxruntime as ort

            sess_opts = ort.SessionOptions()
            sess_opts.intra_op_num_threads = 2
            self._session = ort.InferenceSession(
                str(self.model_path), sess_options=sess_opts, providers=["CPUExecutionProvider"]
            )
            self.gru_dim = int(gru_dim)

        self.h = np.zeros((1, self.gru_dim), dtype=np.float32)
        self.last_action = np.zeros((16,), dtype=np.float32)
        self._last_norm_depth = np.ones((1, 1, 48, 64), dtype=np.float32)
        self._ep_step_count: int = 0
        self._prev_delta_pos: np.ndarray | None = None
        self._prev_delta_yaw: float | None = None
        self._prev_delta_stamp_s: float | None = None
        self._last_step_odom_delta = np.zeros((1, 4), dtype=np.float32)
        self._stale_delta_steps: int = 0
        self._q_nom_16 = np.array([0.0, 0.8, -1.5, 0.0] * 4, dtype=np.float32)
        self._hw_lo_12 = np.array([-0.50, -2.00, -2.72] * 4, dtype=np.float32)
        self._hw_hi_12 = np.array([0.50, 3.50, -0.70] * 4, dtype=np.float32)
        self._leg_12_idx = np.array([0, 1, 2, 4, 5, 6, 8, 9, 10, 12, 13, 14], dtype=np.int64)

    def reset(self) -> None:
        self.h.fill(0.0)
        self.last_action.fill(0.0)
        self._last_norm_depth.fill(1.0)
        self.odom_bridge.clear()
        self._ep_step_count = 0
        self._prev_delta_pos = None
        self._prev_delta_yaw = None
        self._prev_delta_stamp_s = None
        self._last_step_odom_delta.fill(0.0)
        self._stale_delta_steps = 0

    def record_loco_pose(self, timestamp_s: float, pos_loco: np.ndarray, quat_xyzw: np.ndarray) -> None:
        self.odom_bridge.push_loco(timestamp_s, pos_loco, quat_xyzw)

    def record_external_odom(self, timestamp_s: float, pos_odom: np.ndarray, quat_xyzw: np.ndarray) -> None:
        self.odom_bridge.push_external_odom(timestamp_s, pos_odom, quat_xyzw)

    def _compute_odom_delta(
        self,
        cur_pos: np.ndarray,
        cur_yaw: float,
        stamp_s: float | None = None,
        policy_dt_s: float = 0.02,
    ) -> np.ndarray:
        if self._prev_delta_pos is None or self._prev_delta_yaw is None:
            self._prev_delta_pos = cur_pos.copy()
            self._prev_delta_yaw = float(cur_yaw)
            self._prev_delta_stamp_s = stamp_s
            self._last_step_odom_delta.fill(0.0)
            self._stale_delta_steps = 0
            return self._last_step_odom_delta.copy()

        if stamp_s is not None and self._prev_delta_stamp_s is not None and abs(stamp_s - self._prev_delta_stamp_s) < 1e-6:
            self._stale_delta_steps += 1
            if self._stale_delta_steps > 6:
                self._last_step_odom_delta.fill(0.0)
            return self._last_step_odom_delta.copy()

        dt_steps = 1.0
        if stamp_s is not None and self._prev_delta_stamp_s is not None:
            dt_s = float(stamp_s - self._prev_delta_stamp_s)
            if dt_s > 1e-4:
                dt_steps = max(1.0, dt_s / policy_dt_s)

        dp = cur_pos - self._prev_delta_pos
        cy, sy = math.cos(self._prev_delta_yaw), math.sin(self._prev_delta_yaw)
        dx_b = (cy * dp[0] + sy * dp[1]) / dt_steps
        dy_b = (-sy * dp[0] + cy * dp[1]) / dt_steps
        dz = dp[2] / dt_steps
        dyaw = math.atan2(math.sin(cur_yaw - self._prev_delta_yaw), math.cos(cur_yaw - self._prev_delta_yaw)) / dt_steps

        self._prev_delta_pos = cur_pos.copy()
        self._prev_delta_yaw = float(cur_yaw)
        self._prev_delta_stamp_s = stamp_s
        self._stale_delta_steps = 0
        self._last_step_odom_delta = np.array([[dx_b, dy_b, dz, dyaw]], dtype=np.float32)
        return self._last_step_odom_delta.copy()

    def step(
        self,
        omega_body: np.ndarray,
        proj_gravity_body: np.ndarray,
        q_leg_rel: np.ndarray,
        qd_all: np.ndarray,
        cmd_vel: np.ndarray,
        *,
        raw_depth_m: np.ndarray | None = None,
        depth_capture_time_s: float | None = None,
        cur_pos_odom: np.ndarray | None = None,
        cur_quat_xyzw: np.ndarray | None = None,
        cur_time_s: float | None = None,
        cur_pos_loco: np.ndarray | None = None,
        cur_quat_loco: np.ndarray | None = None,
        norm_depth: np.ndarray | None = None,
        odom_delta: np.ndarray | None = None,
    ) -> np.ndarray:
        """Run one 50 Hz visual student step in MuJoCo simulation."""
        del depth_capture_time_s
        if cur_pos_loco is not None and cur_quat_loco is not None and cur_time_s is not None:
            self.record_loco_pose(cur_time_s, cur_pos_loco, cur_quat_loco)
        if cur_pos_odom is not None and cur_quat_xyzw is not None and cur_time_s is not None:
            self.record_external_odom(cur_time_s, cur_pos_odom, cur_quat_xyzw)

        if raw_depth_m is not None:
            depth_48x64_m = self.preprocessor.preprocess_metric(raw_depth_m)
            self._last_norm_depth = self.preprocessor.normalize_metric(depth_48x64_m)

        fused = self.odom_bridge.get_current_pose()
        if fused is None and cur_pos_odom is not None and cur_quat_xyzw is not None:
            fused = (
                np.asarray(cur_pos_odom, dtype=np.float32).reshape(3),
                np.asarray(cur_quat_xyzw, dtype=np.float32).reshape(4),
            )

        if fused is not None and odom_delta is None:
            if self.odom_bridge.loco_history.latest is not None:
                t_src, dp_src, dq_src = self.odom_bridge.loco_history.latest
                odom_delta = self._compute_odom_delta(dp_src, _quat_xyzw_to_yaw(dq_src), stamp_s=t_src)
            elif self.odom_bridge.ext_history.latest is not None:
                t_src, dp_src, dq_src = self.odom_bridge.ext_history.latest
                odom_delta = self._compute_odom_delta(dp_src, _quat_xyzw_to_yaw(dq_src), stamp_s=t_src)
            else:
                cur_p, cur_q = fused
                odom_delta = self._compute_odom_delta(cur_p, _quat_xyzw_to_yaw(cur_q), stamp_s=cur_time_s)

        if norm_depth is None:
            norm_depth = self._last_norm_depth
        if odom_delta is None:
            odom_delta = np.zeros((1, 4), dtype=np.float32)
        else:
            odom_delta = np.asarray(odom_delta, dtype=np.float32).reshape(1, 4).copy()
            odom_delta[0, 0] = float(np.clip(odom_delta[0, 0], -0.10, 0.10))
            odom_delta[0, 1] = float(np.clip(odom_delta[0, 1], -0.10, 0.10))
            odom_delta[0, 2] = float(np.clip(odom_delta[0, 2], -0.06, 0.06))
            odom_delta[0, 3] = float(np.clip(odom_delta[0, 3], -0.15, 0.15))

        prop = np.concatenate(
            [
                np.asarray(omega_body, dtype=np.float32).reshape(3),
                np.asarray(proj_gravity_body, dtype=np.float32).reshape(3),
                np.asarray(q_leg_rel, dtype=np.float32).reshape(12),
                np.asarray(qd_all, dtype=np.float32).reshape(16),
                self.last_action,
            ],
            axis=0,
        )[None, :]
        cmd = np.asarray(cmd_vel, dtype=np.float32).reshape(1, 3)

        depth_in = np.asarray(norm_depth, dtype=np.float32).reshape(1, 1, 48, 64)
        if self._torch_student is not None:
            import torch

            with torch.no_grad():
                mean_t, h_next_t = self._torch_student.forward_step(
                    torch.from_numpy(depth_in),
                    None,
                    torch.from_numpy(odom_delta),
                    torch.from_numpy(prop),
                    torch.from_numpy(cmd),
                    torch.from_numpy(self.h).unsqueeze(0),
                    ep_step=torch.tensor([self._ep_step_count], dtype=torch.long),
                )
            self._ep_step_count += 1
            self.h = h_next_t.squeeze(0).cpu().numpy().astype(np.float32)
            act = np.clip(mean_t.squeeze(0).cpu().numpy().astype(np.float32), -6.0, 6.0)
        else:
            assert self._session is not None
            cmd_gate, g_move = compute_motion_gate(
                prop,
                cmd,
                self._ep_step_count,
                prop_motion_deadband=self.prop_motion_deadband,
                prop_motion_ramp=self.prop_motion_ramp,
                startup_ingest_steps=self.startup_ingest_steps,
                cmd_fwd_move_th=self.cmd_fwd_move_th,
            )
            self._ep_step_count += 1
            actions_raw, h_next = self._session.run(
                None,
                {
                    "depth": depth_in,
                    "odom_delta": odom_delta,
                    "prop": prop,
                    "cmd_gate": cmd_gate,
                    "h_in": self.h,
                },
            )
            if g_move > 0.0:
                self.h = h_next
            act = apply_parking_brake(actions_raw, prop, cmd_gate[:, :3], action_clip=6.0)[0]

        if self.hardware_target_clamp:
            q_des = self._q_nom_16[self._leg_12_idx] + 0.25 * act[self._leg_12_idx]
            q_clamped = np.clip(q_des, self._hw_lo_12, self._hw_hi_12)
            act[self._leg_12_idx] = (q_clamped - self._q_nom_16[self._leg_12_idx]) / 0.25
        self.last_action = act.astype(np.float32)
        return self.last_action.copy()

    def benchmark_latency_ms(self, n_iters: int = 200) -> float:
        depth = np.random.rand(1, 1, 48, 64).astype(np.float32)
        odom_delta = np.array([[0.015, 0.0, 0.0, 0.0]], dtype=np.float32)
        prop = np.zeros((1, 50), dtype=np.float32)
        cmd = np.array([[0.6, 0.0, 0.0]], dtype=np.float32)
        self.reset()
        for _ in range(10):
            self.step(prop[0, 0:3], prop[0, 3:6], prop[0, 6:18], prop[0, 18:34], cmd[0], norm_depth=depth, odom_delta=odom_delta)
        t0 = time.perf_counter()
        for _ in range(n_iters):
            self.step(prop[0, 0:3], prop[0, 3:6], prop[0, 6:18], prop[0, 18:34], cmd[0], norm_depth=depth, odom_delta=odom_delta)
        return (time.perf_counter() - t0) * 1000.0 / float(n_iters)


__all__ = [
    "DepthPreprocessor",
    "OdomPoseHistory",
    "DelayedOdomForwardPropagator",
    "StudentPolicyRunner",
    "compute_motion_gate",
    "apply_parking_brake",
    "load_student_checkpoint",
]

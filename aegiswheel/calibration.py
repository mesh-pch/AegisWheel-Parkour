"""Rectified front stereo camera calibration loader for AegisW-16."""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import yaml

from aegiswheel import DEFAULT_CALIB_PATH


def rotation_matrix_to_quat_xyzw(R: np.ndarray) -> tuple[float, float, float, float]:
    """Convert a 3x3 rotation matrix to unit quaternion (x, y, z, w)."""
    R = np.asarray(R, dtype=np.float64)
    tr = float(R[0, 0] + R[1, 1] + R[2, 2])
    if tr > 0.0:
        s = math.sqrt(tr + 1.0) * 2.0
        qw = 0.25 * s
        qx = (R[2, 1] - R[1, 2]) / s
        qy = (R[0, 2] - R[2, 0]) / s
        qz = (R[1, 0] - R[0, 1]) / s
    elif R[0, 0] > R[1, 1] and R[0, 0] > R[2, 2]:
        s = math.sqrt(1.0 + R[0, 0] - R[1, 1] - R[2, 2]) * 2.0
        qw = (R[2, 1] - R[1, 2]) / s
        qx = 0.25 * s
        qy = (R[0, 1] + R[1, 0]) / s
        qz = (R[0, 2] + R[2, 0]) / s
    elif R[1, 1] > R[2, 2]:
        s = math.sqrt(1.0 + R[1, 1] - R[0, 0] - R[2, 2]) * 2.0
        qw = (R[0, 2] - R[2, 0]) / s
        qx = (R[0, 1] + R[1, 0]) / s
        qy = 0.25 * s
        qz = (R[1, 2] + R[2, 1]) / s
    else:
        s = math.sqrt(1.0 + R[2, 2] - R[0, 0] - R[1, 1]) * 2.0
        qw = (R[1, 0] - R[0, 1]) / s
        qx = (R[0, 2] + R[2, 0]) / s
        qy = (R[1, 2] + R[2, 1]) / s
        qz = 0.25 * s
    q = np.array([qx, qy, qz, qw], dtype=np.float64)
    q /= np.linalg.norm(q)
    return (float(q[0]), float(q[1]), float(q[2]), float(q[3]))


@dataclass
class StereoCameraCalibration:
    """Resolved rectified left stereo camera parameters in base_link frame."""

    T_base_cam_rect: np.ndarray
    depth_width: int
    depth_height: int
    depth_fx: float
    depth_fy: float
    depth_cx: float
    depth_cy: float
    stereo_width: int
    stereo_height: int
    stereo_fx: float
    stereo_fy: float
    stereo_cx: float
    stereo_cy: float
    baseline_m: float
    imu_cam_time_offset_ms: float

    @property
    def pos_in_base(self) -> tuple[float, float, float]:
        t = self.T_base_cam_rect[:3, 3]
        return (float(t[0]), float(t[1]), float(t[2]))

    @property
    def quat_ros_xyzw_in_base(self) -> tuple[float, float, float, float]:
        return rotation_matrix_to_quat_xyzw(self.T_base_cam_rect[:3, :3])

    @property
    def quat_ros_wxyz_in_base(self) -> tuple[float, float, float, float]:
        qx, qy, qz, qw = self.quat_ros_xyzw_in_base
        return (qw, qx, qy, qz)

    @property
    def hfov_deg(self) -> float:
        return math.degrees(
            math.atan(self.depth_cx / self.depth_fx)
            + math.atan((self.depth_width - self.depth_cx) / self.depth_fx)
        )

    @property
    def vfov_deg(self) -> float:
        return math.degrees(
            math.atan(self.depth_cy / self.depth_fy)
            + math.atan((self.depth_height - self.depth_cy) / self.depth_fy)
        )

    @property
    def optical_axis_pitch_deg(self) -> float:
        z_cam = self.T_base_cam_rect[:3, 2]
        return math.degrees(math.atan2(float(z_cam[2]), math.hypot(float(z_cam[0]), float(z_cam[1]))))

    def scaled_intrinsic_matrix(self, target_width: int, target_height: int) -> list[float]:
        sx = float(target_width) / float(self.depth_width)
        sy = float(target_height) / float(self.depth_height)
        fx = self.depth_fx * sx
        fy = self.depth_fy * sy
        cx = self.depth_cx * sx
        cy = self.depth_cy * sy
        return [fx, 0.0, cx, 0.0, fy, cy, 0.0, 0.0, 1.0]


def load_stereo_calibration(calib_path: Path | str = DEFAULT_CALIB_PATH) -> StereoCameraCalibration:
    """Load rectified stereo camera intrinsics and base_link extrinsics from YAML."""
    p = Path(calib_path)
    if p.is_dir():
        p = p / "camera_calibration.yaml"
    with p.open("r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    dep = cfg["depth_image"]
    st = cfg["stereo_rectified"]
    T = np.asarray(cfg["T_base_cam_rect"], dtype=np.float64)
    return StereoCameraCalibration(
        T_base_cam_rect=T,
        depth_width=int(dep["width"]),
        depth_height=int(dep["height"]),
        depth_fx=float(dep["fx"]),
        depth_fy=float(dep["fy"]),
        depth_cx=float(dep["cx"]),
        depth_cy=float(dep["cy"]),
        stereo_width=int(st["width"]),
        stereo_height=int(st["height"]),
        stereo_fx=float(st["fx"]),
        stereo_fy=float(st["fy"]),
        stereo_cx=float(st["cx"]),
        stereo_cy=float(st["cy"]),
        baseline_m=float(cfg["baseline_m"]),
        imu_cam_time_offset_ms=float(cfg.get("imu_cam_time_offset_ms", 0.0)),
    )

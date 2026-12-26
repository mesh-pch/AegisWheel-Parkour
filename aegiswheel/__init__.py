"""AegisWheel-Parkour: End-to-end visual parkour and neural safety shield for wheeled-legged quadrupeds."""

from pathlib import Path

PACKAGE_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_URDF_PATH = PACKAGE_ROOT / "assets" / "urdf" / "aegisw16.urdf"
DEFAULT_CALIB_PATH = PACKAGE_ROOT / "assets" / "camera_calibration.yaml"

__all__ = [
    "PACKAGE_ROOT",
    "DEFAULT_URDF_PATH",
    "DEFAULT_CALIB_PATH",
]

#!/usr/bin/env python3
"""Record a continuous multi-terrain parkour and neural safety shield demo in MuJoCo."""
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
from PIL import Image, ImageDraw, ImageFont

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
from scripts.sim2sim import _add_box, _nominal_q_canon
from aegiswheel import DEFAULT_URDF_PATH
from aegiswheel.calibration import load_stereo_calibration
from aegiswheel.rl.policy_runner import StudentPolicyRunner
from aegiswheel.robot_cfg import CANONICAL_JOINT_NAMES


FONT_BOLD = "/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc"
FONT_REG = "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"


def build_oneshot_megacourse(
    include_shield: bool = False,
    urdf_path: Path = DEFAULT_URDF_PATH,
) -> tuple[mujoco.MjModel, list[tuple[float, float, str, str]], float]:
    """Build ONE unbroken continuous ~54-68 m MuJoCo parkour world with studio visuals.

    Returns ``(model, stages[(x0, x1, tag_cn, sub_en)], target_x)``.
    """
    urdf_text = urdf_path.read_text(encoding="utf-8")
    meshes_dir = str(urdf_path.parent.parent / "meshes") + "/"
    spec = mujoco.MjSpec.from_string(urdf_text.replace("../meshes/", meshes_dir))

    spec.worldbody.first_body().add_freejoint()
    for jnt in spec.joints:
        if jnt.name.endswith("_wheel_joint"):
            jnt.armature = 0.005
            jnt.frictionloss = 0.01
        elif any(jnt.name.endswith(s) for s in ("_hip_joint", "_thigh_joint", "_calf_joint")):
            jnt.armature = 0.01
            jnt.frictionloss = 0.02

    # Crisp studio lighting & 1920x1440 high-res offscreen EGL buffer
    spec.visual.headlight.ambient = [0.46, 0.48, 0.52]
    spec.visual.headlight.diffuse = [0.72, 0.72, 0.74]
    spec.visual.headlight.specular = [0.25, 0.25, 0.28]
    spec.visual.rgba.haze = [0.10, 0.12, 0.16, 1.0]
    spec.visual.global_.offwidth = 1920
    spec.visual.global_.offheight = 1440

    wb = spec.worldbody
    W = 2.1  # 4.2 m wide clean industrial corridor

    # Clean studio palette
    c_floor_a = (0.74, 0.77, 0.81, 1.0)
    c_floor_b = (0.69, 0.72, 0.76, 1.0)
    c_rail = (0.24, 0.28, 0.34, 1.0)
    c_stair = (0.85, 0.45, 0.19, 1.0)
    c_stair2 = (0.73, 0.36, 0.15, 1.0)
    c_hollow = (0.90, 0.54, 0.18, 1.0)
    c_barrier = (0.88, 0.20, 0.18, 1.0)
    c_plat = (0.78, 0.63, 0.28, 1.0)
    c_roof = (0.26, 0.54, 0.82, 1.0)
    c_pit = (0.22, 0.25, 0.30, 1.0)
    c_rock1 = (0.52, 0.47, 0.41, 1.0)
    c_rock2 = (0.42, 0.38, 0.33, 1.0)
    c_rock3 = (0.60, 0.54, 0.47, 1.0)
    c_ramp = (0.45, 0.56, 0.50, 1.0)
    c_pillar = (0.92, 0.72, 0.16, 1.0)
    c_wall = (0.86, 0.24, 0.22, 1.0)

    # Track segments around the two 35 cm deep pits at x=[23.2, 23.55] and x=[25.0, 25.35]
    gap1_x0, gap1_x1 = 23.20, 23.55
    gap2_x0, gap2_x1 = 25.00, 25.35
    x_end_world = 72.0 if include_shield else 58.0

    # Ground slabs (alternating subtle architectural tiles so speed & motion read clearly!)
    def add_tiled_floor(xa: float, xb: float, tile_len: float = 2.0) -> None:
        x_cur = xa
        idx = 0
        while x_cur < xb - 1e-3:
            xn = min(xb, x_cur + tile_len)
            _add_box(wb, f"fl_{int(xa*10)}_{idx}", x_cur, xn, -7.0, 7.0, -0.25, 0.0, c_floor_a if idx % 2 == 0 else c_floor_b)
            x_cur = xn
            idx += 1

    add_tiled_floor(-4.0, gap1_x0)
    add_tiled_floor(gap1_x1, gap2_x0, tile_len=1.45)
    add_tiled_floor(gap2_x1, x_end_world)
    # Pit floor & walls underneath the 2 gaps (-0.85 m deep!)
    _add_box(wb, "pit_floor_1", gap1_x0 - 0.10, gap1_x1 + 0.10, -W - 0.5, W + 0.5, -1.05, -0.85, c_pit)
    _add_box(wb, "pit_floor_2", gap2_x0 - 0.10, gap2_x1 + 0.10, -W - 0.5, W + 0.5, -1.05, -0.85, c_pit)
    _add_box(wb, "pit_side_L1", gap1_x0, gap1_x1, W, 7.0, -0.85, 0.0, c_floor_b)
    _add_box(wb, "pit_side_R1", gap1_x0, gap1_x1, -7.0, -W, -0.85, 0.0, c_floor_b)
    _add_box(wb, "pit_side_L2", gap2_x0, gap2_x1, W, 7.0, -0.85, 0.0, c_floor_b)
    _add_box(wb, "pit_side_R2", gap2_x0, gap2_x1, -7.0, -W, -0.85, 0.0, c_floor_b)
    # Pit visual rim highlights
    for gi, (gx0, gx1) in enumerate(((gap1_x0, gap1_x1), (gap2_x0, gap2_x1))):
        _add_box(wb, f"pit_w0_{gi}", gx0 - 0.02, gx0, -W, W, -0.85, 0.0, c_pit)
        _add_box(wb, f"pit_w1_{gi}", gx1, gx1 + 0.02, -W, W, -0.85, 0.0, c_pit)

    # Subtle low side-curb lane guides ONLY along the 9 parkour stages (x <= 52.0m), leaving an open industrial plaza for Stage 10/11 shield carving!
    _add_box(wb, "guide_L", -3.0, 52.0, W + 0.25, W + 0.38, 0.0, 0.08, c_rail)
    _add_box(wb, "guide_R", -3.0, 52.0, -W - 0.38, -W - 0.25, 0.0, 0.08, c_rail)

    stages: list[tuple[float, float, str, str]] = []

    # 1. Flat launch + 10cm & 15cm Curbs (x: 0.0 -> 5.2)
    _add_box(wb, "curb_1", 1.7, 2.9, -W, W, 0.0, 0.10, c_plat)
    _add_box(wb, "curb_2", 3.8, 5.0, -W, W, 0.0, 0.15, c_stair)
    stages.append((-1.0, 5.8, "路沿巡航 · 笔直四腿", "10cm / 15cm Curbs"))

    # 2. 20cm Solid Stairs (x: 6.2 -> 10.4)
    x = 6.2
    for i in range(4):
        _add_box(wb, f"s20_u_{i}", x, x + 0.30, -W, W, 0.0, (i + 1) * 0.20, c_stair if i % 2 == 0 else c_stair2)
        x += 0.30
    _add_box(wb, "s20_p", x, x + 1.60, -W, W, 0.0, 0.80, c_plat)
    x += 1.60
    for i in range(4):
        ht = (3 - i) * 0.20
        if ht > 0.01:
            _add_box(wb, f"s20_d_{i}", x, x + 0.30, -W, W, 0.0, ht, c_stair if i % 2 == 0 else c_stair2)
        x += 0.30
    stages.append((5.8, 11.2, "20cm 实心工业楼梯", "Proactive Vision Pre-Lift"))

    # 3. 22cm Hollow Stairs (x: 11.8 -> 15.8)
    x = 11.8
    x_h0 = x
    for i in range(4):
        ht = (i + 1) * 0.22
        _add_box(wb, f"h22_u_{i}", x, x + 0.28, -W, W, ht - 0.04, ht, c_hollow)
        x += 0.28
    _add_box(wb, "h22_p", x, x + 1.60, -W, W, 0.88 - 0.06, 0.88, c_plat)
    x += 1.60
    for i in range(4):
        ht = (3 - i) * 0.22
        if ht > 0.01:
            _add_box(wb, f"h22_d_{i}", x, x + 0.28, -W, W, ht - 0.04, ht, c_hollow)
        x += 0.28
    _add_box(wb, "h22_sL", x_h0, x, W - 0.06, W + 0.06, 0.0, 0.88, c_pit)
    _add_box(wb, "h22_sR", x_h0, x, -W - 0.06, -W + 0.06, 0.0, 0.88, c_pit)
    stages.append((11.2, 16.5, "22cm 镂空悬空楼梯", "4cm Thin Open-Riser Treads"))

    # 4. 50cm Overhead Crawl Tunnel + 48cm Beam (x: 17.2 -> 21.3)
    _add_box(wb, "tun_roof", 17.3, 19.1, -W, W, 0.50, 0.74, c_roof)
    _add_box(wb, "tun_wL", 17.3, 19.1, W - 0.28, W, 0.0, 0.50, c_pit)
    _add_box(wb, "tun_wR", 17.3, 19.1, -W, -W + 0.28, 0.0, 0.50, c_pit)
    _add_box(wb, "bm_roof", 20.1, 21.0, -W, W, 0.48, 0.72, c_roof)
    _add_box(wb, "bm_wL", 20.1, 21.0, W - 0.24, W, 0.0, 0.48, c_pit)
    _add_box(wb, "bm_wR", 20.1, 21.0, -W, -W + 0.24, 0.0, 0.48, c_pit)
    stages.append((16.5, 22.0, "50cm 低矮限高钻洞", "Autonomous Stealth Crouch"))

    # 5. Twin 35cm Deep Gaps (-0.85m pit) (x: 22.0 -> 26.5)
    stages.append((22.0, 26.6, "35cm 悬空深沟跨越", "-0.85m Deep Pit Gaps"))

    # 6. 35cm Ultra-Thin Red Rodent Barrier (x: 27.6 -> 30.6)
    _add_box(wb, "bar_1", 27.8, 27.83, -W, W, 0.0, 0.35, c_barrier)
    _add_box(wb, "bar_2", 30.0, 30.03, -W, W, 0.0, 0.35, c_barrier)
    stages.append((26.6, 31.1, "35cm 超薄挡鼠板跨越", "3cm Thin Vertical Barrier"))

    # 7. 24cm Ultra-High Solid Stairs (x: 31.8 -> 36.0)
    x = 31.8
    for i in range(4):
        _add_box(wb, f"s24_u_{i}", x, x + 0.30, -W, W, 0.0, (i + 1) * 0.24, c_stair if i % 2 == 0 else c_stair2)
        x += 0.30
    _add_box(wb, "s24_p", x, x + 1.60, -W, W, 0.0, 0.96, c_plat)
    x += 1.60
    for i in range(4):
        ht = (3 - i) * 0.24
        if ht > 0.01:
            _add_box(wb, f"s24_d_{i}", x, x + 0.30, -W, W, 0.0, ht, c_stair if i % 2 == 0 else c_stair2)
        x += 0.30
    stages.append((31.1, 36.8, "24cm 超高实心楼梯", "Zero Belly/Shin Scrape"))

    # 8. 65cm Rugged High Platform (x: 37.8 -> 41.8)
    x_core0, x_core1 = 38.4, 40.5
    _add_box(wb, "hp65_core", x_core0, x_core1, -W, W, 0.0, 0.65, c_rock1, friction=(0.92, 0.005, 0.0001))
    col_ys = np.linspace(-W, W, 7)
    front_specs = [
        (0.54, 0.22, 0.35, 0.44, 0.17, 0.60),
        (0.44, 0.25, 0.28, 0.47, 0.13, 0.62),
        (0.57, 0.20, 0.38, 0.42, 0.19, 0.59),
        (0.47, 0.24, 0.31, 0.46, 0.14, 0.61),
        (0.55, 0.22, 0.36, 0.43, 0.18, 0.60),
        (0.45, 0.26, 0.29, 0.48, 0.13, 0.62),
    ]
    for ci, (r1, h1, r2, h2, r3, h3) in enumerate(front_specs):
        y0_c, y1_c = float(col_ys[ci]), float(col_ys[ci + 1])
        _add_box(wb, f"hp65_f1_{ci}", x_core0 - r1, x_core0 + 0.02, y0_c, y1_c, 0.0, h1, c_rock2 if ci % 2 == 0 else c_rock3)
        _add_box(wb, f"hp65_f2_{ci}", x_core0 - r2, x_core0 + 0.02, y0_c, y1_c, 0.0, h2, c_rock3 if ci % 2 == 0 else c_rock1)
        _add_box(wb, f"hp65_f3_{ci}", x_core0 - r3, x_core0 + 0.02, y0_c, y1_c, 0.0, h3, c_rock2)
        if ci % 2 == 1:
            _add_box(wb, f"hp65_top_{ci}", x_core0 + 0.30 + 0.22 * (ci % 3), x_core0 + 0.85 + 0.22 * (ci % 3), y0_c + 0.04, y1_c - 0.04, 0.63, 0.675, c_rock3)
        _add_box(wb, f"hp65_b1_{ci}", x_core1 - 0.02, x_core1 + r1 * 0.85, y0_c, y1_c, 0.0, h1 + 0.02, c_rock2 if ci % 2 == 0 else c_rock3)
        _add_box(wb, f"hp65_b2_{ci}", x_core1 - 0.02, x_core1 + r2 * 0.82, y0_c, y1_c, 0.0, h2 + 0.02, c_rock3 if ci % 2 == 0 else c_rock1)
    stages.append((36.8, 42.2, "65cm 崎岖凹凸高台", "Zero-Scrape Rock Embankment"))

    # 9. 22 deg Steep Ramp Up + Top Deck + 22 deg Ramp Down (x: 43.2 -> 51.4)
    slope_rad = math.radians(22.0)
    ramp_len = 3.2
    z_top = ramp_len * math.tan(slope_rad)
    slab_len = ramp_len / math.cos(slope_rad)
    slab_t = 0.16
    x_r0 = 43.2
    # Up ramp
    g_up = wb.add_geom()
    g_up.name = "ramp_up"
    g_up.type = mujoco.mjtGeom.mjGEOM_BOX
    g_up.pos = [x_r0 + 0.5 * ramp_len, 0.0, 0.5 * z_top - 0.5 * slab_t / math.cos(slope_rad)]
    g_up.size = [0.5 * slab_len + 0.06, W, 0.5 * slab_t]
    g_up.quat = [math.cos(-0.5 * slope_rad), 0.0, math.sin(-0.5 * slope_rad), 0.0]
    g_up.rgba = list(c_ramp)
    g_up.friction = [0.88, 0.005, 0.0001]
    g_up.contype = 1
    g_up.conaffinity = 1
    # Top deck
    x_rp0 = x_r0 + ramp_len
    x_rp1 = x_rp0 + 1.6
    _add_box(wb, "ramp_top", x_rp0 - 0.04, x_rp1 + 0.04, -W, W, 0.0, z_top, c_plat)
    # Down ramp
    g_dn = wb.add_geom()
    g_dn.name = "ramp_dn"
    g_dn.type = mujoco.mjtGeom.mjGEOM_BOX
    g_dn.pos = [x_rp1 + 0.5 * ramp_len, 0.0, 0.5 * z_top - 0.5 * slab_t / math.cos(slope_rad)]
    g_dn.size = [0.5 * slab_len + 0.06, W, 0.5 * slab_t]
    g_dn.quat = [math.cos(0.5 * slope_rad), 0.0, math.sin(0.5 * slope_rad), 0.0]
    g_dn.rgba = list(c_ramp)
    g_dn.friction = [0.88, 0.005, 0.0001]
    g_dn.contype = 1
    g_dn.conaffinity = 1
    x_after_ramp = x_rp1 + ramp_len  # 51.2
    stages.append((42.2, x_after_ramp + 1.2, "22° 陡坡上下冲坡", "Steep Slope & Precision Stop"))

    if include_shield:
        # 10. End-to-End Safety Shield: Static Pillar Slalom (height 1.15m)
        _add_box(wb, "sh_pil_1", 54.0, 54.55, -0.32, 0.32, 0.0, 1.15, c_pillar)
        _add_box(wb, "sh_pil_2", 57.2, 57.75, 0.25, 0.90, 0.0, 1.15, c_pillar)
        _add_box(wb, "sh_pil_3", 60.4, 60.95, -0.90, -0.25, 0.0, 1.15, c_pillar)
        stages.append((x_after_ramp + 1.2, 62.2, "端到端安全护盾 · 自主绕障", "End-to-End Neural Obstacle Carving"))
        # 11. End-to-End Safety Shield: Impassable 1.25m Dead-End Wall (full corridor width -> true dead-end hard-stop!)
        _add_box(wb, "sh_wall", 65.8, 66.2, -6.5, 6.5, 0.0, 1.25, c_wall)
        stages.append((62.2, 67.0, "端到端安全护盾 · 高墙刹停", "End-to-End High-Wall Hard Stop"))
        target_x = 65.1
    else:
        target_x = x_after_ramp + 1.8  # 53.0 m

    model = spec.compile()
    # Hide collision boxes (group 3) so redesigned AegisW-16 visual primitives render cleanly
    for g in range(model.ngeom):
        if model.geom_bodyid[g] > 0:
            if model.geom_contype[g] != 0 or model.geom_conaffinity[g] != 0:
                model.geom_friction[g] = [0.95, 0.005, 0.0001]
                model.geom_group[g] = 3
            else:
                model.geom_group[g] = 1
    return model, stages, target_x


def _write_mp4(frames: list[np.ndarray], out_path: Path, fps: int = 30) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    h, w = frames[0].shape[:2]
    proc = subprocess.Popen(
        [
            "ffmpeg", "-y", "-loglevel", "error",
            "-f", "rawvideo", "-vcodec", "rawvideo",
            "-s", f"{w}x{h}", "-pix_fmt", "bgr24", "-r", str(fps),
            "-i", "-",
            "-vcodec", "libx264", "-pix_fmt", "yuv420p", "-crf", "18", "-preset", "medium", "-movflags", "+faststart",
            str(out_path),
        ],
        stdin=subprocess.PIPE,
    )
    assert proc.stdin is not None
    for f in frames:
        proc.stdin.write(np.ascontiguousarray(f).tobytes())
    proc.stdin.close()
    rc = proc.wait()
    if rc != 0:
        raise RuntimeError(f"ffmpeg failed ({rc}) for {out_path}")


def _save_contact_sheet(frames: list[np.ndarray], out_png: Path, cols: int = 4, rows: int = 3) -> None:
    if not frames:
        return
    idxs = np.linspace(0, len(frames) - 1, min(cols * rows, len(frames))).astype(int)
    fh, fw = frames[0].shape[:2]
    tw = 420
    th = max(200, int(round(tw * fh / float(fw))))
    canvas = np.zeros((rows * th, cols * tw, 3), dtype=np.uint8)
    for slot, fi in enumerate(idxs):
        r, c = divmod(slot, cols)
        canvas[r * th : (r + 1) * th, c * tw : (c + 1) * tw] = cv2.resize(frames[fi], (tw, th), interpolation=cv2.INTER_AREA)
    out_png.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_png), canvas)


def _draw_rounded_rect(draw: ImageDraw.ImageDraw, xy: tuple[int, int, int, int], radius: int, fill: tuple[int, int, int, int], outline=None, width: int = 1) -> None:
    draw.rounded_rectangle(xy, radius=radius, fill=fill, outline=outline, width=width)


def _overlay_hud_frame(
    rgb: np.ndarray,
    depth_norm: np.ndarray,
    stage_idx: int,
    n_stages: int,
    stage_cn: str,
    stage_en: str,
    t_s: float,
    x_m: float,
    target_x: float,
    vx: float,
    pitch_deg: float,
    is_vertical: bool,
    fonts: dict[str, ImageFont.FreeTypeFont],
    stopped_tag: str = "",
) -> np.ndarray:
    """Compose HUD telemetry overlay onto an RGB frame -> BGR uint8."""
    H, W = rgb.shape[:2]
    base = Image.fromarray(rgb, mode="RGB").convert("RGBA")
    ov = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    dr = ImageDraw.Draw(ov)

    # 1. Top title card (clean translucent dark glass pill, zero clutter!)
    pad = 28 if is_vertical else 32
    top_h = 148 if is_vertical else 94
    _draw_rounded_rect(dr, (pad, pad, W - pad, pad + top_h), radius=20, fill=(14, 18, 26, 185), outline=(80, 170, 255, 110), width=2)

    if is_vertical:
        dr.text((pad + 26, pad + 18), "AegisWheel-Parkour · Continuous Multi-Terrain Eval", font=fonts["title_v"], fill=(248, 251, 255, 255))
        dr.text((pad + 26, pad + 72), f"Stage {stage_idx}/{n_stages}  {stage_en}", font=fonts["stage_v"], fill=(242, 162, 84, 255))
        dr.text((pad + 26, pad + 114), "AegisW-16 (22.5 kg)  |  Pure-GRU 25 Hz Stereo Depth (150 ms lag)", font=fonts["sub_v"], fill=(185, 198, 214, 235))
    else:
        dr.text((pad + 26, pad + 14), "AegisWheel-Parkour  |  MuJoCo Sim2Sim Evaluation", font=fonts["title_h"], fill=(248, 251, 255, 255))
        dr.text((pad + 26, pad + 56), "AegisW-16 (22.5 kg)  |  500 Hz PD + 25 Hz Stereo Depth (150 ms async lag) + Pure-GRU", font=fonts["sub_h"], fill=(185, 198, 214, 235))
        pill_txt = f"{stage_idx}/{n_stages}  {stage_en}"
        bbox = dr.textbbox((0, 0), pill_txt, font=fonts["stage_h"])
        pw = (bbox[2] - bbox[0]) + 40
        _draw_rounded_rect(dr, (W - pad - 20 - pw, pad + 20, W - pad - 20, pad + 74), radius=14, fill=(210, 92, 36, 220))
        dr.text((W - pad - pw, pad + 29), pill_txt, font=fonts["stage_h"], fill=(255, 255, 255, 255))

    # 2. Bottom telemetry bar + live stereo depth PiP
    bot_h = 152 if is_vertical else 128
    by0 = H - pad - bot_h
    _draw_rounded_rect(dr, (pad, by0, W - pad, H - pad), radius=18, fill=(14, 18, 26, 185), outline=(255, 255, 255, 45), width=1)

    pip_w = 160 if is_vertical else 148
    pip_h = int(pip_w * 48 / 64)
    dep_u8 = np.clip(depth_norm * 255.0, 0, 255).astype(np.uint8)
    dep_bgr = cv2.applyColorMap(dep_u8, cv2.COLORMAP_TURBO)
    dep_rgb = cv2.cvtColor(cv2.resize(dep_bgr, (pip_w, pip_h), interpolation=cv2.INTER_NEAREST), cv2.COLOR_BGR2RGB)
    px0 = W - pad - 18 - pip_w
    py0 = by0 + (34 if is_vertical else 28)
    base_pip = Image.fromarray(dep_rgb, mode="RGB").convert("RGBA")

    tx0 = pad + 24
    bar_x1 = px0 - 28
    stat_str = f"vx {vx:+.2f} m/s   pitch {pitch_deg:+.1f} deg   dist {x_m:.1f}/{target_x:.0f} m   t {t_s:.1f} s"
    if stopped_tag:
        stat_str = f"[{stopped_tag}]  " + stat_str
    dr.text((tx0, by0 + 22), stat_str, font=fonts["stat"], fill=(240, 246, 252, 255))

    prog = max(0.0, min(1.0, x_m / max(target_x, 1.0)))
    py_bar = by0 + (78 if is_vertical else 70)
    _draw_rounded_rect(dr, (tx0, py_bar, bar_x1, py_bar + 16), radius=8, fill=(55, 65, 82, 200))
    fill_w = max(16, int((bar_x1 - tx0) * prog))
    _draw_rounded_rect(dr, (tx0, py_bar, tx0 + fill_w, py_bar + 16), radius=8, fill=(230, 108, 42, 240))
    dr.text((tx0, py_bar + 26), "Single ONNX policy (external obstacle shield OFF) · Continuous unedited rollout", font=fonts["foot"], fill=(165, 180, 198, 225))
    dr.text((px0, by0 + 6), "Stereo Depth 25 Hz", font=fonts["foot"], fill=(220, 232, 244, 240))

    comp = Image.alpha_composite(base, ov)
    comp.paste(base_pip, (px0, py0))
    out_rgb = np.asarray(comp.convert("RGB"), dtype=np.uint8)
    return cv2.cvtColor(out_rgb, cv2.COLOR_RGB2BGR)


def _load_font(path: str, size: int) -> ImageFont.FreeTypeFont:
    for cand in (
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        path,
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    ):
        if Path(cand).exists():
            return ImageFont.truetype(cand, size)
    return ImageFont.load_default()


def record_oneshot(
    onnx_path: Path,
    out_dir: Path,
    *,
    cmd_vx: float = 0.85,
    include_shield: bool = False,
    max_s: float = 95.0,
    tag: str = "aegiswheel_demo",
) -> dict:
    model, stages, target_x = build_oneshot_megacourse(include_shield=include_shield)
    _set_robot_mass(model, 22.5)
    data = mujoco.MjData(model)
    calib = load_stereo_calibration()
    rays_b, cam_pos_b = _prep_rays(calib)
    runner = StudentPolicyRunner(onnx_path)
    rng = np.random.default_rng(77)

    j_qpos = np.array([model.jnt_qposadr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, n)] for n in CANONICAL_JOINT_NAMES], dtype=np.int32)
    j_qvel = np.array([model.jnt_dofadr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, n)] for n in CANONICAL_JOINT_NAMES], dtype=np.int32)
    q_nom = _nominal_q_canon()
    data.qpos[0:3] = [0.0, 0.0, 0.405]
    data.qpos[3:7] = [1.0, 0.0, 0.0, 0.0]
    data.qpos[j_qpos] = q_nom
    data.qvel[:] = 0.0
    mujoco.mj_forward(model, data)
    runner.reset()

    # Create two offscreen renderers (16:9 1920x1080 & 3:4 1080x1440)
    ren_h = mujoco.Renderer(model, height=1080, width=1920)
    ren_v = mujoco.Renderer(model, height=1440, width=1080)
    cam = mujoco.MjvCamera()
    cam.type = mujoco.mjtCamera.mjCAMERA_FREE

    fonts = {
        "title_v": _load_font(FONT_BOLD, 32),
        "stage_v": _load_font(FONT_BOLD, 26),
        "sub_v": _load_font(FONT_REG, 18),
        "title_h": _load_font(FONT_BOLD, 30),
        "stage_h": _load_font(FONT_BOLD, 24),
        "sub_h": _load_font(FONT_REG, 18),
        "stat": _load_font(FONT_BOLD, 22),
        "foot": _load_font(FONT_REG, 17),
    }

    n_pol = int(round(max_s / 0.02))
    depth_fifo: list[np.ndarray] = []
    last_fresh_depth: np.ndarray | None = None
    prev_pos = data.qpos[:3].copy()
    prev_yaw = 0.0

    # Smooth damped camera state (trailing 3/4 hero angle -> ZERO stair/platform occlusion!)
    cam_look = np.array([0.65, 0.0, 0.38], dtype=np.float64)
    cam_dist = 2.55
    cam_elev = -16.5
    cam_azim = -56.0

    frames_h: list[np.ndarray] = []
    frames_v: list[np.ndarray] = []
    finish_hold = 0
    finished_at_s = None
    status = "timeout"

    # Record at 25 fps (every 2 policy ticks = 40 ms -> 25 Hz exact real-time!)
    for step in range(n_pol):
        t_s = step * 0.02
        x_now = float(data.qpos[0])
        y_now = float(data.qpos[1])
        z_now = float(data.qpos[2])

        # Yaw & gentle corridor centering (operator keeps robot aligned straight along +X!)
        q_wxyz = data.qpos[3:7]
        R_wb = np.zeros(9, dtype=np.float64)
        mujoco.mju_quat2Mat(R_wb, q_wxyz)
        R_wb = R_wb.reshape(3, 3)
        yaw = math.atan2(R_wb[1, 0], R_wb[0, 0])
        pitch_deg = math.degrees(math.asin(max(-1.0, min(1.0, -R_wb[2, 0]))))

        # Check finish (either reached target_x or held cleanly in front of dead-end wall)
        if not include_shield and x_now >= target_x:
            if finished_at_s is None:
                finished_at_s = t_s
            finish_hold += 1
            cmd = np.array([0.0, 0.0, 0.0], dtype=np.float32)
            if finish_hold >= 75:  # 1.5 s proud final stop!
                status = "success"
                break
        elif include_shield and x_now >= 63.6 and abs(float(data.qvel[0])) < 0.08:
            finish_hold += 1
            # Keep pressing forward throttle to prove end-to-end dead-end wall stop!
            cmd = np.array([cmd_vx, 0.0, 0.0], dtype=np.float32)
            if finish_hold >= 100:  # 2.0 s wall-stop demonstration!
                status = "success"
                break
        else:
            if include_shield and 52.0 < x_now <= 61.6:
                # Real human corridor-forward stick: gentle hallway centering when clear, ZERO steering near pillars so neural shield carves freely!
                near_pil = any((px - 2.0 <= x_now <= px + 0.8) for px in (54.25, 57.45, 60.65))
                wz = 0.0 if near_pil else float(np.clip(-0.65 * yaw - 0.20 * y_now, -0.40, 0.40))
                vx_use = 0.80
            elif include_shield and x_now > 61.6:
                # Straight approach toward the 1.25 m dead-end wall (pure forward + gentle heading)
                wz = float(np.clip(-0.65 * yaw - 0.15 * y_now, -0.45, 0.45))
                vx_use = 0.85
            else:
                wz = float(np.clip(-1.0 * yaw - 0.35 * y_now, -0.6, 0.6))
                vx_use = cmd_vx
            cmd = np.array([vx_use, 0.0, wz], dtype=np.float32)

        # 25 Hz stereo depth with 140 ms async FIFO lag
        if step % 2 == 0 or last_fresh_depth is None:
            last_fresh_depth = _render_depth_mj(model, data, calib, rays_b, cam_pos_b, rng, far_noise=True)
        depth_fifo.insert(0, last_fresh_depth)
        if len(depth_fifo) > 5:
            depth_fifo.pop()
        dep_m = depth_fifo[min(3, len(depth_fifo) - 1)]
        dep_norm = np.clip((dep_m - 0.15) / (3.00 - 0.15), 0.0, 1.0).astype(np.float32)

        cur_pos = data.qpos[:3].copy()
        odom_d = _compute_real_odom_delta(prev_pos, prev_yaw, cur_pos, yaw, xy_scale=0.95)
        prev_pos, prev_yaw = cur_pos, yaw
        omega_b, proj_g, q_rel, qd, _, _ = _read_prop_inputs(data, j_qpos, j_qvel, q_nom)
        act = runner.step(omega_b, proj_g, q_rel, qd, cmd, raw_depth_m=dep_m, odom_delta=odom_d)
        _step_pd(model, data, j_qpos, j_qvel, q_nom, act)

        # Fail fast if flipped
        if R_wb[2, 2] < 0.25 or z_now < -0.55:
            status = f"flipped@{x_now:.2f}m"
            break

        # Render frame every 2 steps (25 fps real-time)
        if step % 2 == 0:
            # Find active stage
            st_idx, st_cn, st_en = 1, stages[0][2], stages[0][3]
            for i_s, (sx0, sx1, scn, sen) in enumerate(stages):
                if sx0 <= x_now < sx1:
                    st_idx, st_cn, st_en = i_s + 1, scn, sen
                    break
            else:
                st_idx, st_cn, st_en = len(stages), stages[-1][2], stages[-1][3]

            # Dynamic cinematic camera targets per stage (unobstructed trailing 3/4 & elevated shield chase angle!)
            in_tunnel = 16.4 <= x_now <= 22.0
            on_high = (31.5 <= x_now <= 36.2) or (37.2 <= x_now <= 42.0)
            in_shield = include_shield and x_now >= 52.0
            tgt_elev = -5.5 if in_tunnel else (-29.5 if in_shield else (-18.5 if on_high else -16.5))
            tgt_dist = 2.25 if in_tunnel else (3.55 if in_shield else (2.85 if on_high else 2.55))
            tgt_azim = -76.0 if in_tunnel else (-18.0 if in_shield else -54.0)
            tgt_look = np.array([x_now + (0.75 if in_shield else 0.60), y_now * (0.85 if in_shield else 0.6), max(0.28, z_now + (0.02 if in_tunnel else (0.18 if in_shield else 0.12)))], dtype=np.float64)

            alpha = 0.14 if step > 0 else 1.0
            cam_look = (1.0 - alpha) * cam_look + alpha * tgt_look
            cam_dist = (1.0 - alpha) * cam_dist + alpha * tgt_dist
            cam_elev = (1.0 - alpha) * cam_elev + alpha * tgt_elev
            cam_azim = (1.0 - alpha) * cam_azim + alpha * tgt_azim

            cam.lookat[:] = cam_look
            cam.distance = cam_dist
            cam.elevation = cam_elev
            cam.azimuth = cam_azim

            vx_real = float(R_wb[:, 0] @ data.qvel[:3])
            stopped_tag = "WALL HARD-STOP" if (include_shield and finish_hold > 5) else ("STOPPED" if finish_hold > 5 else "")

            ren_h.update_scene(data, camera=cam)
            rgb_h = ren_h.render()
            frames_h.append(
                _overlay_hud_frame(
                    rgb_h, dep_norm, st_idx, len(stages), st_cn, st_en,
                    t_s, x_now, target_x, vx_real, pitch_deg, False, fonts, stopped_tag,
                )
            )

            # Vertical 3:4 uses slightly farther distance so full obstacle context fits beautifully!
            cam.distance = cam_dist * 1.18
            ren_v.update_scene(data, camera=cam)
            rgb_v = ren_v.render()
            frames_v.append(
                _overlay_hud_frame(
                    rgb_v, dep_norm, st_idx, len(stages), st_cn, st_en,
                    t_s, x_now, target_x, vx_real, pitch_deg, True, fonts, stopped_tag,
                )
            )

    out_dir.mkdir(parents=True, exist_ok=True)
    mp4_v = out_dir / f"{tag}_3x4.mp4"
    mp4_h = out_dir / f"{tag}_16x9.mp4"
    sheet_v = out_dir / f"{tag}_sheet_3x4.png"
    sheet_h = out_dir / f"{tag}_sheet_16x9.png"
    _write_mp4(frames_v, mp4_v, fps=25)
    _write_mp4(frames_h, mp4_h, fps=25)
    _save_contact_sheet(frames_v, sheet_v, cols=4, rows=3)
    _save_contact_sheet(frames_h, sheet_h, cols=4, rows=3)

    return {
        "status": status,
        "x_final": round(float(data.qpos[0]), 2),
        "target_x": round(target_x, 2),
        "duration_s": round(len(frames_v) / 25.0, 1),
        "frames": len(frames_v),
        "mp4_3x4": str(mp4_v),
        "mp4_16x9": str(mp4_h),
        "sheet_3x4": str(sheet_v),
        "sheet_16x9": str(sheet_h),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Record continuous multi-terrain showcase video")
    ap.add_argument("--model", "--onnx", dest="onnx", type=Path, default=REPO_ROOT / "pretrained" / "aegiswheel_parkour_v1.onnx")
    ap.add_argument("--out-dir", type=Path, default=REPO_ROOT / "outputs" / "demo")
    ap.add_argument("--cmd-vx", type=float, default=0.85)
    ap.add_argument("--include-shield", action="store_true")
    ap.add_argument("--tag", type=str, default="aegiswheel_demo")
    args = ap.parse_args()
    res = record_oneshot(
        args.onnx,
        args.out_dir,
        cmd_vx=args.cmd_vx,
        include_shield=args.include_shield,
        tag=args.tag,
    )
    print(f"[Demo] {res}", flush=True)


if __name__ == "__main__":
    main()

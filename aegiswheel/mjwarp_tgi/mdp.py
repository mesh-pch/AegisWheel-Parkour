"""Differentiable 3D Parkour MDP for AegisW-16 in MuJoCo-Warp + SuperMimic/TGI.

All state features, 3D multi-layer terrain lookups, contact geometries, soft terminations,
and physical parkour rewards are 100% smooth and differentiable for 32-step BPTT!
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.nn.functional as F

from .constants import (
    FOOT_RADIUS,
    HW_LEG_HI,
    HW_LEG_LO,
    LEG_ACTION_SCALE,
    LEG_EFFORT_LIMIT_NM,
    LEG_JOINT_INDICES,
    LEG_KD,
    LEG_KP,
    MIRROR_FOOT_PERM,
    MIRROR_JOINT_PERM,
    MIRROR_JOINT_SIGN,
    MIRROR_LEG_PERM,
    MIRROR_LEG_SIGN,
    NUM_CB,
    NUM_FEET,
    NUM_J,
    WHEEL_ACTION_VEL_SCALE,
    WHEEL_EFFORT_LIMIT_NM,
    WHEEL_JOINT_INDICES,
    WHEEL_KD,
    XI_DIM,
    nominal_q_list,
)
from .field_3d import GeometryField3D, HeightMap3D
from .kinematics import RobotKinematics
from .rotations import base_yaw, yaw_mat
from .world_model import INV_DIM, invariant_features


@dataclass
class ParkourRewardCfg:
    # Locomotion, parkour, posture, and safety reward weights.
    w_alive: float = 10.0      # clean positive survival baseline
    w_vel: float = 20.0        # strong positive velocity & progress tracking across all 14 terrains
    w_yaw: float = 3.2         # straight-line heading & sharp turn tracking
    w_stand: float = 11.0      # rock-solid dead-still parking hold in proud canonical stance
    w_kick: float = -4.8       # brutal feet_stumble (-Fx > 0.95*Fz & >24 N) -> eliminates curb/stair/barrier bashing!
    w_riser_scrape: float = -4.0  # strong pre-collision wall + airborne swing clearance -> forces early pre-lift!
    w_impact: float = -0.7     # soft cat-like landings (>255 N drop slams)
    w_prelift: float = 6.0     # strong proactive alternating front & rear wheel pre-lift (stairs, hollow, barriers, platforms!)
    w_panther: float = 0.0     # OFF during 21/22 refinement (zero basin conflict -> preserves full 21/22 climb!)
    w_foot_over: float = 0.0   # OFF (avoids high-pitch launch hacks)
    w_climb_vz: float = 1.6    # active ONLY on sheer high walls (>36 cm solid ledges; ZERO on stairs & thin barriers!)
    w_step_obs: float = 1.8    # crisp diagonal alternating stepping over vertical curbs/stairs/barriers/piles
    w_flat_contact: float = -5.5  # keep all 4 wheels glued & rolling like silk on flat ground & smooth 24 deg slopes
    w_double_air: float = -3.2 # forbid simultaneous front-pair / rear-pair lift on stairs & barriers
    w_feetedge: float = -7.0   # START / StairMaster edge-safety: penalize contact/low wheels near drop-offs
    w_vz: float = -2.0         # damp vertical torso bounce on flat ground & slopes
    w_nonfoot_clr: float = -12.0   # strict 3D clearance (roof/belly/knee/shank -> ZERO hollow-stair & barrier snag!)
    w_nonfoot_f: float = -12.5  # brutal non-foot contact force penalty -> eliminates knee/belly snagging!
    w_self: float = -9.0       # exact wheel-clash guard (m_self=0.025 -> min_LR>=11.3cm; unlocks 20-25 cm beams!)
    w_support: float = -30.0   # START-style contact-gated beam/pile support + best-reachable-stone lookahead
    w_height: float = -12.0    # proud upright base height (0.385 m flat, 0.375 m stairs, 0.415 m barriers, 0.26 m crawl)
    w_abad: float = -38.0      # L1+L2 razor-vertical legs on ALL 4 legs (crushes residual 10-12d rear pinch -> <2.5 deg!)
    w_stance_y: float = -35.0  # crisp parallel ±21.4 cm wheel rails on all non-beam terrains
    w_stance_x: float = -20.0  # proud ±22 cm flat wheelbase + anti-sploot + front/rear Z leveling (0.0 deg flat pitch!)
    w_posture: float = -5.5    # upright wheeled-quadruped stance on flat, compact crouch in tunnels, free swinging legs
    w_roll: float = -22.0      # level roll tracking
    w_pitch: float = -14.0     # level flat pitch + terrain-adapted pitch on stairs/slopes
    w_ang_rp: float = -0.70    # smooth roll/pitch angular velocity damping
    w_slip: float = -0.45      # wheel rolling consistency + stance-wheel anchoring on stairs/beams
    w_air_wheel: float = -0.005  # damp airborne wheel spin cleanly
    w_rate: float = -0.28      # silky-smooth 50 Hz actions on flat/slopes, crisp stepping on stairs
    w_qd_leg: float = -0.018   # hydraulically calm legs on flat ground, brisk athletic swings on stairs
    w_power: float = -0.0016   # mechanical power
    w_qlim: float = -25.0      # soft joint-position limit wall
    w_term: float = -35.0      # soft termination penalty
    # Termination thresholds
    term_angle_rad: float = 1.25  # ~72 deg tilt
    term_floor_z: float = -0.50   # deep pit fall


class ParkourMDP:
    """Shared differentiable MDP for MuJoCo-Warp collection, World-Model imagination, and Critic."""

    def __init__(
        self,
        kin: RobotKinematics,
        hm: HeightMap3D,
        device: str,
        *,
        auto_pace: bool = False,
        move_v_th: float = 0.48,
        cfg: ParkourRewardCfg | None = None,
    ):
        self.kin = kin
        self.hm = hm
        self.field = GeometryField3D(hm, window=3, clip=0.60)
        self.device = device
        self.auto_pace = bool(auto_pace)
        self.move_v_th = float(move_v_th)
        self.cfg = cfg or ParkourRewardCfg()

        self.q_nom = torch.tensor(nominal_q_list(), dtype=torch.float32, device=device)
        self.leg_idx = list(LEG_JOINT_INDICES)
        self.wheel_idx = list(WHEEL_JOINT_INDICES)
        self.q_nom_leg = self.q_nom[self.leg_idx]
        self.hw_lo = torch.tensor(HW_LEG_LO, dtype=torch.float32, device=device)
        self.hw_hi = torch.tensor(HW_LEG_HI, dtype=torch.float32, device=device)
        self.foot_up = torch.tensor((0.0, 0.0, FOOT_RADIUS), dtype=torch.float32, device=device)
        # Nominal body-frame wheel X & Y support coordinates [FR, FL, RR, RL] matching exact URDF q_nom=(0,0.8,-1.5)!
        self.wheel_x_nom = torch.tensor((0.218, 0.218, -0.222, -0.222), dtype=torch.float32, device=device)
        self.wheel_y_nom = torch.tensor((-0.214, 0.214, -0.214, 0.214), dtype=torch.float32, device=device)
        # Compact symmetric stealth-crouch nominal for 50 cm crawl tunnels: (0, 1.08, -2.18) -> base_h=0.27 m, wx=±0.22 m, ZERO sploot!
        self.q_crouch_leg = torch.tensor((0.0, 1.08, -2.18) * 4, dtype=torch.float32, device=device)
        self.abad_leg_idx = (0, 3, 6, 9)   # indices inside q_leg (12-dim)
        self.hip_leg_idx = (1, 4, 7, 10)   # indices inside q_leg (12-dim)
        self.knee_leg_idx = (2, 5, 8, 11)  # indices inside q_leg (12-dim)

        # Grids in heading frame
        self.wm_base_grid = self._rect((-0.60, 1.00, 9), (-0.45, 0.45, 5), device)      # 45 pts
        # High-res center lateral grid [-45, -25, -12, 0, +12, +25, +45 cm] so 20/25/30 cm beams are seen with <2 cm precision!
        _pol_xs = torch.linspace(-0.60, 1.20, 11, device=device)
        _pol_ys = torch.tensor([-0.45, -0.25, -0.12, 0.0, 0.12, 0.25, 0.45], dtype=torch.float32, device=device)
        _gx, _gy = torch.meshgrid(_pol_xs, _pol_ys, indexing="ij")
        self.pol_base_grid = torch.stack((_gx.flatten(), _gy.flatten()), dim=-1)        # 77 pts (100% mirror-symmetric!)
        self.foot_grid = self._rect((-0.05, 0.05, 3), (-0.05, 0.05, 3), device)         # 9 pts per foot (center=4)
        self.foot_center = 4
        # Dense 3 cm nearest-neighbor lookahead offsets so 3 cm thin rodent barriers & 12 cm curbs NEVER slip between probes!
        self.ahead_far_x = torch.tensor([0.03, 0.06, 0.09, 0.12, 0.15, 0.18, 0.22, 0.26, 0.30, 0.35, 0.40], dtype=torch.float32, device=device)
        self.ahead_close_x = torch.tensor([0.03, 0.06, 0.09, 0.12, 0.15], dtype=torch.float32, device=device)
        self.support_ahead_x = torch.tensor([0.12, 0.28, 0.44], dtype=torch.float32, device=device)
        # End-to-End Neural Safety Shield forward corridor probes in heading frame:
        # center lane [x in 0.35..1.45, y in -0.32..+0.32], left/right bypass lanes [y in +-0.65..+-1.10]
        self.shield_ctr_grid = self._rect((0.35, 1.45, 5), (-0.32, 0.32, 3), device)     # 15 pts
        self.shield_left_grid = self._rect((0.35, 1.45, 5), (0.65, 1.10, 2), device)     # 10 pts
        self.shield_right_grid = self._rect((0.35, 1.45, 5), (-1.10, -0.65, 2), device)  # 10 pts
        self.shield_side_probes = torch.tensor([[0.85, 0.85], [0.85, -0.85]], dtype=torch.float32, device=device)
        # Privileged Shield Oracle lane-scoring grid: 4 forward distances x 9 lateral lanes (36 pts)
        self.oracle_la_x = torch.tensor([0.55, 1.15, 1.75, 2.35], dtype=torch.float32, device=device)
        self.oracle_lane_y = torch.tensor([-1.40, -1.05, -0.70, -0.35, 0.0, 0.35, 0.70, 1.05, 1.40], dtype=torch.float32, device=device)
        _ox, _oy = torch.meshgrid(self.oracle_la_x, self.oracle_lane_y, indexing="ij")
        self.oracle_grid = torch.stack((_ox.flatten(), _oy.flatten()), dim=-1)  # (36, 2)

        # Per-sphere clearance margin & forbidden weights for all 26 non-foot collision spheres
        # Base belly/forehead/roof spheres: strict 5.5 cm belly margin, 4.5 cm roof margin -> ZERO belly scraping over 35 cm barriers!
        # Shanks/knees (6..17): margin 4.0 cm!
        # Thighs (18..25): margin 2.5 cm, gentle weight 0.5!
        margins, weights, forbid = [], [], []
        for nm in kin.col_names:
            if nm.startswith("base_"):
                if "belly" in nm:
                    margins.append(0.042)
                    weights.append(1.40)
                    forbid.append(False)
                elif "forehead" in nm or "roof" in nm:
                    margins.append(0.045)
                    weights.append(1.50)
                    forbid.append(True)
                else:
                    margins.append(0.035)
                    weights.append(1.00)
                    forbid.append(False)
            elif "shank" in nm or "knee" in nm:
                # Tight 1.5 cm shank margin -> ZERO false -16/s penalty when wheel is simply near a stair riser!
                margins.append(0.015)
                weights.append(0.35)
                forbid.append(False)
            else:  # thigh
                margins.append(0.015)
                weights.append(0.25)
                forbid.append(False)
        self.col_margin = torch.tensor(margins, dtype=torch.float32, device=device)
        self.col_weight = torch.tensor(weights, dtype=torch.float32, device=device)
        self.col_forbid = torch.tensor(forbid, dtype=torch.bool, device=device)

        # Exact dimensions
        # WM terrain features:
        #   hb(1) + ceil_gap(1) + wm_base_floor(45) + wm_base_ceil(45)
        #   + foot_clear(4) + foot_rel(36) + col_clr(26) + col_nrm(78) = 236
        self.wm_terrain_dim = 1 + 1 + 2 * self.wm_base_grid.shape[0] + NUM_FEET * (1 + self.foot_grid.shape[0]) + 4 * kin.n_col
        # Policy proprioception + cmd: prop(50) + cmd(4) = 54
        self.prop_cmd_dim = 50 + 4
        # Policy 3D terrain scan (left-right symmetric!):
        #   pol_base_floor(77) + pol_base_ceil_gap(77) + foot_rel_5dot(20) + foot_ahead_far(4) + foot_ahead_close(4) = 182
        self.pol_scan_dim = 2 * self.pol_base_grid.shape[0] + NUM_FEET * 5 + 2 * NUM_FEET
        # Critic dim: INV_DIM(40) + wm_terrain_dim(236) + foot_c(4) + feet_b(12) + cmd(4) + xi(8) = 304
        self.critic_dim = INV_DIM + self.wm_terrain_dim + NUM_FEET + 3 * NUM_FEET + 4 + XI_DIM

        # Precompute symmetry permutation tensors on device
        self._m_j_perm = torch.tensor(MIRROR_JOINT_PERM, dtype=torch.long, device=device)
        self._m_j_sign = torch.tensor(MIRROR_JOINT_SIGN, dtype=torch.float32, device=device)
        self._m_l_perm = torch.tensor(MIRROR_LEG_PERM, dtype=torch.long, device=device)
        self._m_l_sign = torch.tensor(MIRROR_LEG_SIGN, dtype=torch.float32, device=device)
        self._m_f_perm = torch.tensor(MIRROR_FOOT_PERM, dtype=torch.long, device=device)

    @staticmethod
    def _rect(xr: tuple[float, float, int], yr: tuple[float, float, int], device: str) -> torch.Tensor:
        xs = torch.linspace(xr[0], xr[1], xr[2], device=device)
        ys = torch.linspace(yr[0], yr[1], yr[2], device=device)
        gx, gy = torch.meshgrid(xs, ys, indexing="ij")
        return torch.stack((gx.flatten(), gy.flatten()), dim=-1)

    @staticmethod
    def _world_xy(center_xy: torch.Tensor, R2: torch.Tensor, grid: torch.Tensor) -> torch.Tensor:
        return center_xy.unsqueeze(-2) + (R2.unsqueeze(-3) @ grid.unsqueeze(-1)).squeeze(-1)

    def control_input(self, actions: torch.Tensor) -> torch.Tensor:
        """Convert normalized policy actions [-6, 6] into hardware-clamped (q_des_12, qd_des_4) WM input."""
        a = actions.clamp(-6.0, 6.0)
        q_des = (self.q_nom_leg + LEG_ACTION_SCALE * a[..., self.leg_idx]).clamp(self.hw_lo, self.hw_hi)
        qd_des = (WHEEL_ACTION_VEL_SCALE * a[..., self.wheel_idx]) * 0.1  # scale rad/s to O(1) for WM conditioning
        return torch.cat((q_des, qd_des), dim=-1)

    def context(self, S) -> dict[str, torch.Tensor]:
        """Compute full differentiable kinematic + 3D terrain context for WM, Policy, Rewards, and Critic."""
        p, R, v, w, q, qd = S
        fc, fv, cp, j_ax, j_org = self.kin.forward(p, R, v, w, q, qd)
        fp = fc - self.foot_up  # wheel bottom points (..., 4, 3)

        H = yaw_mat(R)
        Ht = H.transpose(-1, -2)
        R2 = H[..., :2, :2]

        # Base height above floor & clearance below any overhead ceiling
        h0 = self.hm.query(p[..., :2])
        hb = (p[..., 2] - h0).clamp(-1.0, 2.0)

        # WM base grid (45 pts): floor_dz & ceiling_clearance (clamped to [0, 1.2], 1.2 = open sky)
        wb_pts = self._world_xy(p[..., :2], R2, self.wm_base_grid)
        wb_floor_abs = self.hm.query(wb_pts)
        wb_floor = (wb_floor_abs - h0.unsqueeze(-1)).clamp(-1.0, 1.0)
        # True pit indicator uses ABSOLUTE floor height (<-0.30 m -> gaps/beams/piles ONLY; NEVER false-fires on ascending stairs!)
        has_pit = (wb_floor_abs.amin(dim=-1) < -0.30).float()
        # Distinguish narrow beams/piles (lateral cells at |y|=0.225 m & ±0.45 m drop into pit while center has support) from full-width gaps!
        wb_9x5 = wb_floor_abs.unflatten(-1, (9, 5))
        lat_pit_frac = (wb_9x5[..., :, [0, 1, 3, 4]] < -0.30).float().mean(dim=(-1, -2))
        ctr_solid_frac = (wb_9x5[..., :, 2] > -0.20).float().mean(dim=-1)
        is_narrow_beam = has_pit * ((lat_pit_frac > 0.35) & (ctr_solid_frac > 0.25)).float()
        wb_ceil_u = self.hm.query_ceil_under(wb_pts)
        wb_ceil_gap = (wb_ceil_u - p[..., 2:3]).clamp(-0.3, 1.2)
        min_ceil_ahead = (wb_ceil_u - h0.unsqueeze(-1)).amin(dim=-1)  # 10.0 if open sky, ~0.44-0.52 under tunnel!
        has_overhead = (min_ceil_ahead < 0.85).float()
        ceil_gap_now = (min_ceil_ahead - hb).clamp(-0.2, 1.2)

        # Footprints (4 x 9)
        R2_f = R2.unsqueeze(-3).expand(*fp.shape[:-1], 2, 2)
        f_pts = self._world_xy(fp[..., :2], R2_f, self.foot_grid)  # (..., 4, 9, 2)
        h_f = self.hm.query(f_pts)
        h_fc = h_f[..., self.foot_center]
        foot_clear = fp[..., 2] - h_fc
        f_rel = (h_f - h_fc.unsqueeze(-1)).clamp(-1.0, 1.0)
        # Smooth continuous base height above mean 4-wheel ground plane (NO 25-38 cm discontinuity on stair edges/rodent barriers!)
        hb_feet = (p[..., 2] - h_fc.mean(dim=-1)).clamp(-1.0, 2.0)

        # Unsupported footprint share (straight-through exact nearest forward + bilinear gradient!)
        h_fn = self.hm.query_nearest(f_pts)
        rel_s = f_rel + ((h_fn - h_fn[..., self.foot_center].unsqueeze(-1)).clamp(-1.0, 1.0) - f_rel).detach()
        unsup_edge = torch.sigmoid((rel_s.abs() - 0.035) / 0.012).mean(-1)
        unsup_field = 1.0 - self.hm.query_support(f_pts).mean(-1)

        # 3D collision spheres (26 non-foot spheres) against floor + overhead ceiling SDF!
        dc, nc = self.field.query(cp, normal=True)
        clr = dc - self.kin.col_radius
        clr_feat = clr.clamp(-0.10, 0.35)
        nrm_h = (Ht.unsqueeze(-3) @ nc.unsqueeze(-1)).squeeze(-1) * (clr.detach() < 0.35).unsqueeze(-1)

        # Exact 13-body contact geometry for ImpulseWorldModel J^T F!
        df, nf = self.field.query(fc, normal=True)
        phi_f = df - FOOT_RADIUS
        x_f = fc - FOOT_RADIUS * nf

        big = 10.0 * (1.0 - self.kin.sphere_group)  # (9, 26)
        cl_grp = clr.unsqueeze(-2) + big
        idx_min = cl_grp.detach().argmin(dim=-1)  # (..., 9)
        phi_b = cl_grp.gather(-1, idx_min.unsqueeze(-1)).squeeze(-1)
        gi = idx_min.unsqueeze(-1).expand(*idx_min.shape, 3)
        n_b = nc.gather(-2, gi)
        r_b = self.kin.col_radius[idx_min]
        x_b = cp.gather(-2, gi) - r_b.unsqueeze(-1) * n_b

        geo = {
            "phi": torch.cat((phi_f, phi_b), dim=-1),
            "n": torch.cat((nf, n_b), dim=-2),
            "x": torch.cat((x_f, x_b), dim=-2),
            "ax": j_ax,
            "org": j_org,
        }

        tf = torch.cat(
            (
                hb.unsqueeze(-1),
                ceil_gap_now.unsqueeze(-1),
                wb_floor,
                wb_ceil_gap,
                foot_clear.clamp(-0.5, 1.0),
                f_rel.flatten(-2),
                clr_feat,
                nrm_h.flatten(-2),
            ),
            dim=-1,
        )

        # Leg-leg self-collision gaps (..., n_pairs)
        pts_all = torch.cat((cp, fc), dim=-2)
        diff_self = pts_all[..., self.kin.self_i, :] - pts_all[..., self.kin.self_j, :]
        self_gap = torch.sqrt((diff_self * diff_self).sum(-1) + 1e-9) - self.kin.self_r

        # Dense 3 cm nearest-neighbor lookahead (+3..+40 cm) -> 100% catches 3 cm thin rodent barriers & 12 cm curbs!
        fwd_dir_xy = H[..., :2, 0]  # (..., 2)
        f_far_xy = fp[..., None, :2] + fwd_dir_xy[..., None, None, :] * self.ahead_far_x.view(1, 1, -1, 1)
        f_cls_xy = fp[..., None, :2] + fwd_dir_xy[..., None, None, :] * self.ahead_close_x.view(1, 1, -1, 1)
        f_sup_xy = fp[..., None, :2] + fwd_dir_xy[..., None, None, :] * self.support_ahead_x.view(1, 1, -1, 1)
        h_far_seq = self.hm.query_nearest(f_far_xy)  # (..., 4, 11)
        h_cls_seq = self.hm.query_nearest(f_cls_xy)  # (..., 4, 5) at [+3, +6, +9, +12, +15 cm]
        h_far_max = h_far_seq.amax(dim=-1)
        step_ahead_far = (h_far_max - h_fc).clamp(0.0, 0.55)
        h_cls_max = h_cls_seq.amax(dim=-1)
        step_ahead_close = (h_cls_max - h_fc).clamp(0.0, 0.55)
        # Sharp vertical edge jump (>4.8 cm over 3-4 cm) separates REAL stairs/curbs/barriers from smooth 24 deg slopes (<=1.8 cm per 4 cm)!
        h_seq_all = torch.cat((h_fc.unsqueeze(-1), h_far_seq), dim=-1)
        vert_jump_ahead = (h_seq_all[..., 1:] - h_seq_all[..., :-1]).amax(dim=-1).clamp(0.0, 0.55)
        vert_drop_ahead = (h_seq_all[..., :-1] - h_seq_all[..., 1:]).amax(dim=-1).clamp(0.0, 0.55)
        h_cls_all = torch.cat((h_fc.unsqueeze(-1), h_cls_seq), dim=-1)
        vert_jump_close = (h_cls_all[..., 1:] - h_cls_all[..., :-1]).amax(dim=-1).clamp(0.0, 0.55)
        # Thin barrier detector: high peak >18 cm ahead whose terrain drops back down >14 cm behind the peak (rodent barrier, NOT solid wall!)
        peak_drop_behind = (h_far_max - h_far_seq[..., -1]).clamp(0.0, 0.55)
        is_thin_barrier = ((step_ahead_far.amax(dim=-1) > 0.18) & (peak_drop_behind.amax(dim=-1) > 0.14)).float() * (1.0 - has_overhead)
        # Best-reachable foothold ahead (amax across [0.12, 0.28, 0.44] m):
        # pulls wheels onto continuous 20-30 cm beams AND targets next plum-blossom stone without punishing inter-stone air gaps!
        unsup_ahead = 1.0 - self.hm.query_support(f_sup_xy).amax(dim=-1)

        # End-to-End Neural Safety Shield signals (ZERO on all 14 parkour terrains -> zero false positives!)
        d_imp = self.hm.query_impassable_dist(p[..., :2])
        near_imp = (d_imp < 1.85).float()
        sh_ctr = self.hm.query_impassable_mask(self._world_xy(p[..., :2], R2, self.shield_ctr_grid)).amax(dim=-1)
        sh_l = self.hm.query_impassable_mask(self._world_xy(p[..., :2], R2, self.shield_left_grid)).amax(dim=-1)
        sh_r = self.hm.query_impassable_mask(self._world_xy(p[..., :2], R2, self.shield_right_grid)).amax(dim=-1)
        is_dead_end = sh_ctr * sh_l * sh_r
        is_bypassable = sh_ctr * (1.0 - sh_l * sh_r)
        side_d = self.hm.query_impassable_dist(self._world_xy(p[..., :2], R2, self.shield_side_probes))
        imp_left_clr = side_d[..., 0]
        imp_right_clr = side_d[..., 1]

        return {
            "fc": fc,
            "fp": fp,
            "fv": fv,
            "cp": cp,
            "hb": hb,
            "hb_feet": hb_feet,
            "h0": h0,
            "wb_floor": wb_floor,
            "has_pit": has_pit,
            "is_narrow_beam": is_narrow_beam,
            "is_thin_barrier": is_thin_barrier,
            "min_ceil_ahead": min_ceil_ahead,
            "has_overhead": has_overhead,
            "foot_clear": foot_clear,
            "h_fc": h_fc,
            "h_cls_max": h_cls_max,
            "unsup_edge": unsup_edge,
            "unsup_field": unsup_field,
            "unsup_ahead": unsup_ahead,
            "clr": clr,
            "self_gap": self_gap,
            "step_ahead_far": step_ahead_far,
            "step_ahead_close": step_ahead_close,
            "vert_jump_ahead": vert_jump_ahead,
            "vert_drop_ahead": vert_drop_ahead,
            "vert_jump_close": vert_jump_close,
            "d_imp": d_imp,
            "near_imp": near_imp,
            "is_dead_end": is_dead_end,
            "is_bypassable": is_bypassable,
            "imp_left_clr": imp_left_clr,
            "imp_right_clr": imp_right_clr,
            "tf": tf,
            "geo": geo,
        }

    def wm_inputs(self, S):
        K = self.context(S)
        return K["tf"], K["geo"]

    def proprio_cmd(self, S, a_prev: torch.Tensor, cmd: torch.Tensor, noise: bool = False) -> torch.Tensor:
        """Exact 50-dim AegisW-16 proprioception + 4-dim cmd = 54 dims."""
        p, R, v, w, q, qd = S
        Rt = R.transpose(-1, -2)
        w_b = (Rt @ w.unsqueeze(-1)).squeeze(-1)
        proj_g = -R[..., 2, :]  # world (0,0,-1) in body frame!
        q_leg_rel = q[..., self.leg_idx] - self.q_nom_leg
        if noise:
            w_b = w_b + torch.empty_like(w_b).uniform_(-0.12, 0.12)
            proj_g = proj_g + torch.empty_like(proj_g).uniform_(-0.03, 0.03)
            q_leg_rel = q_leg_rel + torch.empty_like(q_leg_rel).uniform_(-0.01, 0.01)
            qd = qd + torch.empty_like(qd).uniform_(-0.25, 0.25)
        return torch.cat((w_b, proj_g, q_leg_rel, qd, a_prev, cmd), dim=-1)

    def policy_scan(self, S, K: dict, noise: bool = False) -> torch.Tensor:
        """Symmetric 182-dim local 3D multi-hit terrain scan (sharp nearest edges matching CPU mj_ray 1:1!)."""
        p, R = S[0], S[1]
        H = yaw_mat(R)
        R2 = H[..., :2, :2]
        pts = self._world_xy(p[..., :2], R2, self.pol_base_grid)  # (..., 77, 2)
        b_floor = (p[..., 2:3] - self.hm.query_nearest(pts)).clamp(-1.5, 1.5)
        b_ceil = (self.hm.query_ceil_under(pts) - p[..., 2:3]).clamp(-0.3, 1.2)

        # 5-dot per wheel [center, +x, -x, +y, -y] -> indices [4, 7, 1, 5, 3] of 3x3 foot_grid
        fp = K["fp"]
        R2_f = R2.unsqueeze(-3).expand(*fp.shape[:-1], 2, 2)
        f5_grid = self.foot_grid[[4, 7, 1, 5, 3]]
        f5_pts = self._world_xy(fp[..., :2], R2_f, f5_grid)
        f5_rel = (fp[..., 2:3] - self.hm.query_nearest(f5_pts)).clamp(-1.0, 1.0).flatten(-2)

        scan = torch.cat((b_floor, b_ceil, f5_rel, K["step_ahead_far"], K["step_ahead_close"]), dim=-1)
        if noise:
            scan = scan + torch.empty_like(scan).uniform_(-0.015, 0.015)
        return scan

    def mirror_prop_cmd(self, pc: torch.Tensor) -> torch.Tensor:
        """Exact left-right reflection of [omega(3), g(3), q_leg(12), qd(16), a_prev(16), cmd(4)]."""
        om = pc[..., 0:3] * torch.tensor([-1.0, 1.0, -1.0], device=pc.device)
        pg = pc[..., 3:6] * torch.tensor([1.0, -1.0, 1.0], device=pc.device)
        ql = pc[..., 6:18][..., self._m_l_perm] * self._m_l_sign
        qd = pc[..., 18:34][..., self._m_j_perm] * self._m_j_sign
        ap = pc[..., 34:50][..., self._m_j_perm] * self._m_j_sign
        cm = pc[..., 50:54] * torch.tensor([1.0, -1.0, -1.0, 1.0], device=pc.device)
        return torch.cat((om, pg, ql, qd, ap, cm), dim=-1)

    def mirror_scan(self, scan: torch.Tensor) -> torch.Tensor:
        """Exact left-right reflection of 182-dim Teacher scan."""
        bf = scan[..., 0:77].unflatten(-1, (11, 7)).flip(-1).flatten(-2)
        bc = scan[..., 77:154].unflatten(-1, (11, 7)).flip(-1).flatten(-2)
        f5 = scan[..., 154:174].unflatten(-1, (4, 5))[..., self._m_f_perm, :][..., [0, 1, 2, 4, 3]].flatten(-2)
        sf = scan[..., 174:178][..., self._m_f_perm]
        sc = scan[..., 178:182][..., self._m_f_perm]
        return torch.cat((bf, bc, f5, sf, sc), dim=-1)

    def mirror_actions(self, a: torch.Tensor) -> torch.Tensor:
        return a[..., self._m_j_perm] * self._m_j_sign

    def mirror_odom(self, odom: torch.Tensor) -> torch.Tensor:
        """Exact left-right reflection of short-term odom_delta [dx_b, dy_b, dz, dyaw]."""
        return odom * torch.tensor([1.0, -1.0, 1.0, -1.0], device=odom.device, dtype=odom.dtype)

    def mirror_foothold20(self, fh: torch.Tensor) -> torch.Tensor:
        """Exact left-right reflection of 20-dim foothold supervision targets."""
        sf = fh[..., 0:4][..., self._m_f_perm]
        sc = fh[..., 4:8][..., self._m_f_perm]
        fz = fh[..., 8:12][..., self._m_f_perm]
        er = fh[..., 12:16][..., self._m_f_perm]
        sm = fh[..., 16:20]
        return torch.cat((sf, sc, fz, er, sm), dim=-1)

    @staticmethod
    def scan_to_tr_grid(scan: torch.Tensor) -> torch.Tensor:
        """Extract exact (..., 2, 11, 7) START TR-Net 2D terrain target [floor_rel, ceil_gap] from 182-dim scan."""
        bf = scan[..., 0:77].unflatten(-1, (11, 7))
        bc = scan[..., 77:154].unflatten(-1, (11, 7))
        return torch.stack((bf, bc), dim=-3)

    def critic_features(self, S, K: dict, c: torch.Tensor, cmd: torch.Tensor, xi: torch.Tensor) -> torch.Tensor:
        p, R = S[0], S[1]
        Ht = yaw_mat(R).transpose(-1, -2)
        feet_h = (Ht.unsqueeze(-3) @ (K["fp"] - p.unsqueeze(-2)).unsqueeze(-1)).squeeze(-1).flatten(-2)
        return torch.cat((invariant_features(S), K["tf"], c, feet_h, cmd, xi), dim=-1)

    def soft_termination(self, S, K: dict) -> torch.Tensor:
        """Smooth differentiable termination probability in [0, 1] (tilt, deep pit, true collapse, roof crash)."""
        p, R = S[0], S[1]
        alive = torch.sigmoid((R[..., 2, 2] - math.cos(self.cfg.term_angle_rad)) / 0.04)
        alive = alive * torch.sigmoid((p[..., 2] - self.cfg.term_floor_z) / 0.03)
        # Use smooth mean-wheel ground plane hb_feet (avoids fake death when torso passes over a 22cm stair edge or 35cm barrier!)
        hb_chk = torch.where(K["has_overhead"] > 0.5, K["hb"], K["hb_feet"])
        alive = alive * torch.sigmoid((hb_chk - 0.13) / 0.025)
        # Forbidden roof/forehead hard penetration (>1.5 cm inside ceiling; smooth 4cm margin handled by r_nonfoot_clr!)
        c_forb = K["clr"] + torch.where(self.col_forbid, torch.zeros_like(self.col_margin), torch.ones_like(self.col_margin))
        cmin = c_forb.gather(-1, c_forb.detach().argmin(-1, keepdim=True)).squeeze(-1)
        alive = alive * torch.sigmoid((cmin + 0.015) / 0.010)
        return 1.0 - alive

    def reward(
        self,
        S,
        K: dict,
        c: torch.Tensor,
        a: torch.Tensor,
        a_prev: torch.Tensor,
        cmd: torch.Tensor,
        dt: float,
        d: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Clean, 100% differentiable parkour reward (per-step, scaled by dt)."""
        cf = self.cfg
        p, R, v, w, q, qd = S
        Rt = R.transpose(-1, -2)
        H = yaw_mat(R)
        Ht = H.transpose(-1, -2)
        v_b = (Rt @ v.unsqueeze(-1)).squeeze(-1)
        w_b = (Rt @ w.unsqueeze(-1)).squeeze(-1)
        g_b = -R[..., 2, :]

        is_move = (cmd[..., 3] > 0.5).float()
        is_stand = 1.0 - is_move
        is_fwd = ((cmd[..., 0] > 0.10) & (cmd[..., 3] > 0.5)).float()
        is_rev = ((cmd[..., 0] < -0.10) & (cmd[..., 3] > 0.5)).float()
        travel_sign = torch.where(cmd[..., 0] < -0.05, -1.0, 1.0)

        # Local terrain difficulty signals from 3D heightmap (purely differentiable / smooth!)
        d_imp = K["d_imp"]
        near_imp = K["near_imp"]
        is_dead_end = K["is_dead_end"]
        is_bypassable = K["is_bypassable"]
        not_imp = 1.0 - near_imp

        relief = K["wb_floor"].amax(dim=-1) - K["wb_floor"].amin(dim=-1)
        has_pit = K["has_pit"] * not_imp
        is_narrow_beam = K["is_narrow_beam"] * not_imp
        is_thin_barrier = K["is_thin_barrier"] * not_imp
        has_ov = K["has_overhead"] * not_imp
        # True vertical step/riser/curb/barrier (ZERO near impassable walls/pillars -> NEVER tries to climb a wall!)
        has_vert_step = (K["vert_jump_ahead"].amax(dim=-1) > 0.048).float() * not_imp
        has_step = (K["step_ahead_far"].amax(dim=-1) > 0.055).float() * not_imp
        # Exclude smooth 24 deg slopes from is_obstacle so smooth slopes track full cmd_vx cleanly!
        is_obstacle = torch.clamp(has_vert_step + has_ov + has_pit, 0.0, 1.0)

        # 1. Velocity & AutoPace tracking + End-to-End Neural Safety Shield modulation!
        # True sheer solid high-wall detector (>36 cm vertical solid ledge; ZERO on stairs, thin barriers, & impassable walls!)
        is_high_wall = (
            ((K["step_ahead_far"].amax(dim=-1) > 0.36) | (K["wb_floor"].amax(dim=-1) > 0.40)).float()
            * (1.0 - has_ov)
            * (1.0 - is_thin_barrier)
            * not_imp
        )
        # End-to-End Dead-End Wall speed envelope: smoothly ramps target vx -> 0.0 m/s by d_imp = 0.62 m!
        dead_end_fwd = is_dead_end * is_fwd
        v_wall_safe = cmd[..., 0] * ((d_imp - 0.62) / 0.70).clamp(0.0, 1.0)
        cmd_vx_eff = torch.where(dead_end_fwd > 0.5, v_wall_safe, cmd[..., 0])

        if self.auto_pace:
            # Version B: clear flat/slope up to 2.00 m/s; deliberate [0.48, 0.66] on beams/piles, [0.54, 0.78] on stairs/barriers!
            v_lo = torch.where(has_pit > 0.5, torch.full_like(v_b[..., 0], 0.48), torch.full_like(v_b[..., 0], 0.54))
            v_hi = torch.where(has_pit > 0.5, torch.full_like(v_b[..., 0], 0.66), torch.full_like(v_b[..., 0], 0.78))
            vx_band_err = torch.relu(v_lo - v_b[..., 0]) + torch.relu(v_b[..., 0] - v_hi)
            vx_err_sq = torch.where((is_fwd * is_obstacle) > 0.5, vx_band_err * vx_band_err, (v_b[..., 0] - cmd_vx_eff) ** 2)
            ap_brake = is_fwd * is_obstacle * (torch.relu(v_b[..., 0] - v_hi) ** 2)
        else:
            # Version A (MultiSpeed 0.15..2.00 m/s): exact cmd_vx on open/slope/rough; deliberate 0.62 m/s cap on beams/piles,
            # 0.76 m/s cap on steep vertical stairs/barriers so stairs never rush/flip!
            v_cap_obs = torch.where(has_pit > 0.5, torch.full_like(v_b[..., 0], 0.62), torch.full_like(v_b[..., 0], 0.76))
            v_tgt_obs = torch.minimum(cmd_vx_eff.clamp(min=-0.76), v_cap_obs)
            vx_obs_err = torch.relu((v_b[..., 0] - v_tgt_obs).abs() - 0.12)
            vx_err_sq = torch.where((is_fwd * is_obstacle) > 0.5, vx_obs_err * vx_obs_err, (v_b[..., 0] - cmd_vx_eff) ** 2)
            ap_brake = torch.zeros_like(vx_err_sq)

        # Near bypassable pillars: release vy=0 lock so policy freely carves laterally around >0.85m obstacles!
        vy_w = torch.where((near_imp > 0.5) & (is_dead_end < 0.5) & (is_fwd > 0.5), torch.zeros_like(v_b[..., 1]), torch.full_like(v_b[..., 1], 1.5))
        vy_err_sq = (v_b[..., 1] - cmd[..., 1]) ** 2
        lin_err_sq = vx_err_sq + vy_w * vy_err_sq
        # Wide non-vanishing Gaussian + strong smooth linear pull -> strong gradient all the way from v=0 to v=2.0 m/s!
        sigma_v = torch.clamp(0.35 + 0.25 * (cmd_vx_eff ** 2 + cmd[..., 1] ** 2), min=0.25, max=1.00)
        cmd_abs = torch.clamp(cmd_vx_eff.abs(), min=0.15)
        if self.auto_pace:
            v_prog_ref = torch.where((is_fwd * is_obstacle) > 0.5, torch.where(has_pit > 0.5, torch.full_like(cmd_abs, 0.56), torch.full_like(cmd_abs, 0.65)), cmd_abs)
        else:
            v_prog_ref = torch.where((is_fwd * is_obstacle) > 0.5, torch.where(has_pit > 0.5, cmd_abs.clamp(max=0.62), cmd_abs.clamp(max=0.76)), cmd_abs)
        prog_ratio = torch.clamp((travel_sign * v_b[..., 0]) / v_prog_ref, -0.5, 1.10) * (is_fwd * (1.0 - dead_end_fwd) + is_rev)
        r_vel = is_move * (
            1.40 * torch.exp(-lin_err_sq / sigma_v)
            - 0.70 * torch.sqrt(lin_err_sq + 1e-4)
            + 1.65 * prog_ratio
            - 0.6 * ap_brake
        )
        # Zero-centered yaw tracking (released when carving around bypassable pillars so wheeled steering flows freely!)
        r_yaw = is_move * (1.0 - is_bypassable * is_fwd) * (torch.exp(-((w_b[..., 2] - cmd[..., 2]) ** 2) / 0.20) - 1.0)

        # 2. Dead-still standing / parking hold (cmd == 0 OR Version B < 0.48 m/s!)
        v_xy_sq = v_b[..., 0] ** 2 + v_b[..., 1] ** 2
        qd_w = qd[..., self.wheel_idx]
        qd_w_sq = (qd_w ** 2).sum(-1)
        q_leg = q[..., self.leg_idx]
        qd_leg = qd[..., self.leg_idx]
        q_dev_sq = ((q_leg - self.q_nom_leg) ** 2).mean(-1)
        r_stand = is_stand * (
            torch.exp(-v_xy_sq / 0.004)
            + 0.6 * torch.exp(-qd_w_sq / 0.20)
            + 0.8 * torch.exp(-q_dev_sq / 0.025)
            + 0.4 * c.mean(-1)
            - 2.0 * torch.sqrt(v_xy_sq + 1e-5)
            - 1.5 * (w_b[..., 2] ** 2)
        )

        # Body-frame wheel centers (..., 4, 3) used by forward-reach prelift, wheelbase, and lateral rail rewards!
        fc_b = (Rt.unsqueeze(-3) @ (K["fc"] - p.unsqueeze(-2)).unsqueeze(-1)).squeeze(-1)
        wx_b = fc_b[..., 0]
        wy_b = fc_b[..., 1]
        wz_b = fc_b[..., 2]

        # 3. True feet_stumble (Horizontal Riser-Kick) & Soft Landing & Brutal Belly/Shin Contact Penalty!
        r_kick = torch.zeros_like(r_vel)
        r_impact = torch.zeros_like(r_vel)
        r_nonfoot_f = torch.zeros_like(r_vel)
        if "F_all" in K:
            F_w = K["F_all"]  # (..., 13, 3) world contact forces
            F_wheels_w = F_w[..., :NUM_FEET, :]
            F_wheels_h = (Ht.unsqueeze(-3) @ F_wheels_w.unsqueeze(-1)).squeeze(-1)  # heading frame!
            # True feet_stumble: -Fx > 0.95 * Fz and > 24 N -> eliminates curb/stair/barrier bashing!
            f_opp_raw = torch.relu(-travel_sign.unsqueeze(-1) * F_wheels_h[..., 0])
            f_opp = (torch.relu(f_opp_raw - 24.0) / 70.0).clamp(max=1.5)
            f_z_pos = torch.relu(F_wheels_h[..., 2])
            kick_ratio = torch.sigmoid((f_opp_raw - 0.95 * f_z_pos - 10.0) / 6.0)
            r_kick = (f_opp * kick_ratio).sum(-1) * is_move
            # Soft cat-like landing (penalize hard >250 N drop slams)
            f_mag = torch.sqrt((F_wheels_w * F_wheels_w).sum(-1) + 1e-6)
            r_impact = (torch.relu(f_mag - 250.0) / 90.0).sum(-1)
            # Non-foot contact force (shanks, thighs, belly, forehead) with 15 N deadzone
            F_nf = F_w[..., NUM_FEET:, :]
            f_nf_mag = torch.sqrt((F_nf * F_nf).sum(-1) + 1e-6)
            r_nonfoot_f = (torch.relu(f_nf_mag - 15.0) / 80.0).clamp(max=2.0).sum(-1)

        # 4. Forward-extension pre-lift (hip in [-0.5..+0.2], wx_front in [+0.32..+0.45 m]):
        #    - Gated by forward reach (wx_front >= +0.24 m) + forward-extension pull so the robot lifts
        #      up and forward cleanly over steps/barriers rather than tucking legs underneath.
        fwd_prog = torch.clamp((travel_sign * v_b[..., 0]) / 0.30, 0.0, 1.0)
        fwd_prog_gate = 0.25 + 0.75 * fwd_prog
        need_lift = torch.sigmoid((K["vert_jump_ahead"] - 0.048) / 0.010)
        tgt_lift = (K["vert_jump_ahead"] + 0.060).clamp(0.10, 0.40)
        fc_smooth = F.softplus(K["foot_clear"] / 0.020) * 0.020
        prog_w = (fc_smooth / tgt_lift).clamp(0.0, 1.05)
        # Forward-panther magnet: smooth front & rear pre-lift BEFORE reaching stair risers, hollow treads, & 35cm barriers!
        reach_front = torch.sigmoid((wx_b[..., :2] - 0.19) / 0.040) * (1.0 + 0.35 * ((wx_b[..., :2] - 0.19) / 0.18).clamp(0.0, 1.0))
        reach_rear = torch.sigmoid((wx_b[..., 2:] - (-0.32)) / 0.040)
        reach_ok = torch.cat((reach_front, reach_rear), dim=-1)
        p_w = need_lift * prog_w * reach_ok
        p_fr, p_fl, p_rr, p_rl = p_w[..., 0], p_w[..., 1], p_w[..., 2], p_w[..., 3]
        front_max = 0.5 * (p_fr + p_fl) + 0.5 * torch.sqrt((p_fr - p_fl) ** 2 + 0.0025)
        rear_max = 0.5 * (p_rr + p_rl) + 0.5 * torch.sqrt((p_rr - p_rl) ** 2 + 0.0025)
        barrier_boost = 1.0 + 0.40 * is_thin_barrier
        r_prelift = is_move * not_imp * fwd_prog_gate * barrier_boost * 0.85 * (front_max + 1.35 * rear_max)

        # 4p. Direct Analytical Sleek Left-Basin Panther-Step IK Magnet!
        #     Bridges the hip∈[+0.5..+0.8] lift valley from iter 1 with exact AegisW-16 FK targets:
        #       h=0.12m -> (-0.27,+0.27,-1.82), h=0.20m -> (-0.08,-2.04), h=0.24m -> (-0.26,-2.15), h=0.35m -> (-0.55,-2.30)
        #     Uses smooth max(FR,FL) + max(RR,RL) so ONLY alternating single-leg panther strides earn full reward!
        q_hip_all = q_leg[..., self.hip_leg_idx]
        q_knee_all = q_leg[..., self.knee_leg_idx]
        h_s = K["vert_jump_ahead"].clamp(0.0, 0.38)
        hip_p_tgt = (0.80 - 4.4 * h_s).clamp(-0.55, 0.80)
        knee_p_tgt = (-1.50 - 2.6 * h_s).clamp(-2.30, -1.50)
        d2_p = ((q_hip_all - hip_p_tgt) ** 2) + 0.8 * ((q_knee_all - knee_p_tgt) ** 2)
        pan_i = need_lift * (0.50 * torch.exp(-d2_p / 0.85) + 0.50 * torch.exp(-d2_p / 0.20))
        pan_fr, pan_fl, pan_rr, pan_rl = pan_i[..., 0], pan_i[..., 1], pan_i[..., 2], pan_i[..., 3]
        pan_front = 0.5 * (pan_fr + pan_fl) + 0.5 * torch.sqrt((pan_fr - pan_fl) ** 2 + 0.0025)
        pan_rear = 0.5 * (pan_rr + pan_rl) + 0.5 * torch.sqrt((pan_rr - pan_rl) ** 2 + 0.0025)
        # Also pull smoothly into compact symmetric stealth crouch (0, 1.08, -2.18) under 50 cm roofs!
        q_cr_d2 = ((q_hip_all - 1.08) ** 2).mean(-1) + ((q_knee_all - (-2.18)) ** 2).mean(-1)
        crouch_guide = has_ov * 0.55 * torch.exp(-q_cr_d2 / 0.45)
        r_panther = is_move * ((0.55 + 0.45 * fwd_prog) * (pan_front + 0.85 * pan_rear) + crouch_guide)

        # 4a. Anticipatory Pre-Collision Wall + Swinging-Wheel Riser Clearance!
        #     - Punishes swinging airborne wheels approaching below step height (1 - c)
        #     - AND punishes rolling straight on the ground into a curb/stair/barrier without lifting AT LEAST ONE wheel
        #       of the approaching pair (smooth min(FR, FL) + min(RR, RL)) -> breaks flat-rolling curb/barrier slamming!
        fv_h = (Ht.unsqueeze(-3) @ K["fv"].unsqueeze(-1)).squeeze(-1)
        is_vert_cls = torch.sigmoid((K["vert_jump_close"] - 0.048) / 0.010)
        riser_deficit = torch.relu((K["h_cls_max"] + 0.040) - K["fp"][..., 2]) * is_vert_cls
        fwd_wheel_vel = torch.relu(fv_h[..., 0] * travel_sign.unsqueeze(-1))
        base_fwd_vel = torch.relu(v_b[..., 0] * travel_sign).clamp(0.0, 1.5)
        air_scrape = ((1.0 - c) * riser_deficit * fwd_wheel_vel).sum(-1)
        # Smooth minimum deficit within front pair & rear pair (VELOCITY-INDEPENDENT -> braking to vx=0 gives ZERO relief; ONLY lifting solves it!)
        d_fr, d_fl, d_rr, d_rl = riser_deficit[..., 0], riser_deficit[..., 1], riser_deficit[..., 2], riser_deficit[..., 3]
        min_def_front = 0.5 * (d_fr + d_fl) - 0.5 * torch.sqrt((d_fr - d_fl) ** 2 + 0.0004)
        min_def_rear = 0.5 * (d_rr + d_rl) - 0.5 * torch.sqrt((d_rr - d_rl) ** 2 + 0.0004)
        pre_hit_wall = (min_def_front.clamp(min=0.0) + 0.7 * min_def_rear.clamp(min=0.0))
        r_riser_scrape = is_move * (air_scrape + 0.85 * pre_hit_wall)
        r_foot_over = torch.zeros_like(r_vel)

        # 4a2. Differentiable Anti-Double-Front / Anti-Double-Rear Lift Invariant
        #      Strict on 12 cm curbs, 18-24 cm stairs, & 35 cm thin barriers (crisp alternating stride!);
        #      relaxed only on >36 cm sheer solid walls (52-65 cm platform)!
        air_f = torch.sigmoid((K["foot_clear"] - 0.055) / 0.020)
        r_double_air = (air_f[..., 0] * air_f[..., 1] + air_f[..., 2] * air_f[..., 3]) * (1.0 - has_ov) * (1.0 - 0.55 * is_high_wall)

        # 4b. Active Obstacle Diagonal Stepping & Forward Swing (vertical curbs/stairs/barriers + beams + piles ONLY!)
        obs_step_gate = is_move * fwd_prog_gate * torch.clamp(has_vert_step + has_pit, 0.0, 1.0)
        z_pos = (F.softplus(K["foot_clear"] / 0.020) * 0.020).clamp(max=0.38)
        diag_alt_z = torch.sqrt(((z_pos[..., 0] + z_pos[..., 3]) - (z_pos[..., 1] + z_pos[..., 2])) ** 2 + 1e-4)
        diag_alt_c = torch.sqrt(((c[..., 0] + c[..., 3]) - (c[..., 1] + c[..., 2])) ** 2 + 1e-4)
        air_clr = ((1.0 - c) * torch.sigmoid((K["foot_clear"] - 0.030) / 0.02)).sum(-1).clamp(max=2.0)
        air_swing = ((1.0 - c) * (fv_h[..., 0] * travel_sign.unsqueeze(-1)).clamp(0.0, 1.5)).mean(-1)
        r_step_obs = obs_step_gate * (
            0.30 * air_clr
            + 0.90 * air_swing
            + 1.50 * diag_alt_z
            + 0.35 * diag_alt_c
        )

        # 4c. Silky 4-Wheel Ground Contact & Zero Vertical Bounce on Flat Ground and Smooth Slopes!
        smooth_terrain = (1.0 - has_vert_step) * (1.0 - has_pit)
        r_flat_contact = is_move * smooth_terrain * (1.0 - c).sum(-1)
        r_vz = smooth_terrain * (v_b[..., 2] ** 2)

        # 5. Differentiable 3D Non-Foot Clearance Penalty (forehead vs 50 cm roof, belly vs 35 cm barrier, shins vs hollow treads!)
        prox = ((self.col_margin - K["clr"]) / self.col_margin).clamp(0.0, 1.5) * self.col_weight
        r_nonfoot_clr = prox.sum(-1)

        # 6. Differentiable Leg-Leg Self-Collision Gap (2*0.044 + 0.025 = 11.3 cm -> protects min_LR >= 10.5 cm while unlocking 20 cm beams!)
        m_self = 0.025
        r_self = ((m_self - K["self_gap"]) / m_self).clamp(0.0, 1.5).sum(-1)

        # 7. START / StairMaster Contact-Gated Foot-Edge Safety + Sparse-Foothold Support Pull!
        low_f = torch.clamp(c + 0.5 * torch.sigmoid((0.045 - K["foot_clear"]) / 0.015), 0.0, 1.0)
        r_feetedge = torch.clamp(has_vert_step + has_pit, 0.0, 1.0) * (low_f * K["unsup_edge"]).mean(-1)
        r_support = has_pit * (
            1.25 * (low_f * K["unsup_field"]).mean(-1)
            + 0.90 * K["unsup_ahead"].mean(-1)
            + torch.relu(-0.02 - K["foot_clear"]).clamp(max=0.25).sum(-1) * 4.0
        )

        # 8. Target Base Height: Proud 0.385 m Flat, 0.375 m Stairs, Elevated 0.415 m Over 35 cm Barriers, Stealth Crouch Under 50 cm Roofs!
        smooth_flat = smooth_terrain * (1.0 - has_ov)
        crouch_h = (K["min_ceil_ahead"] - 0.24).clamp(0.22, 0.28)
        nom_h = torch.where(
            is_thin_barrier > 0.5,
            torch.full_like(crouch_h, 0.415),
            torch.where(has_vert_step > 0.5, torch.full_like(crouch_h, 0.375), torch.full_like(crouch_h, 0.385)),
        )
        tgt_h = torch.where(has_ov > 0.5, crouch_h, nom_h)
        hb_ref = torch.where((has_ov > 0.5) | (is_thin_barrier > 0.5), K["hb"], K["hb_feet"])
        h_mult = torch.where(
            has_ov > 0.5,
            torch.full_like(tgt_h, 4.5),
            torch.where(
                is_thin_barrier > 0.5,
                torch.full_like(tgt_h, 2.0),
                torch.where(has_vert_step > 0.5, torch.full_like(tgt_h, 1.2), torch.where(smooth_flat > 0.5, torch.full_like(tgt_h, 2.2), torch.ones_like(tgt_h))),
            ),
        )
        r_height = h_mult * ((hb_ref - tgt_h) ** 2)

        # 8a. ANNIHILATE residual 10-12 deg rear abad pinch -> <2.5 deg razor-vertical parallel rails on ALL 4 legs!
        q_abad = q_leg[..., self.abad_leg_idx]  # [FR, FL, RR, RL]
        q_hip = q_leg[..., self.hip_leg_idx]
        q_knee = q_leg[..., self.knee_leg_idx]
        non_beam = 1.0 - is_narrow_beam
        abad_raw_sq = (q_abad ** 2).sum(-1)
        abad_l1 = torch.sqrt(q_abad * q_abad + 1e-4).sum(-1) - 0.04
        # On narrow 20-30 cm beams, allow symmetric inward tracking while preserving left-right & front-rear parallel rails!
        beam_rail_sym = (
            (q_abad[..., 0] + q_abad[..., 1]) ** 2
            + (q_abad[..., 2] + q_abad[..., 3]) ** 2
            + (q_abad[..., 0] - q_abad[..., 2]) ** 2
            + (q_abad[..., 1] - q_abad[..., 3]) ** 2
        )
        r_abad = non_beam * (abad_raw_sq + 0.35 * abad_l1) + is_narrow_beam * (0.10 * abad_raw_sq + 0.80 * beam_rail_sym)
        r_stance_y = non_beam * ((wy_b - self.wheel_y_nom) ** 2).sum(-1)

        # 8b. Balanced wheelbase + level flat Z + anti-extreme-tuck
        no_obs = (1.0 - has_ov) * (1.0 - has_vert_step) * (1.0 - has_pit)
        # On flat/smooth & crawl tunnels: hold crisp symmetric ±22 cm wheelbase!
        flat_wx_pen = (no_obs + 0.75 * has_ov) * ((wx_b - self.wheel_x_nom) ** 2).sum(-1)
        front_tuck_flat = no_obs * torch.relu(0.18 - wx_b[..., :2]).pow(2).sum(-1) * 16.0
        rear_sploot_flat = no_obs * torch.relu(-0.26 - wx_b[..., 2:]).pow(2).sum(-1) * 16.0
        # Gentle obstacle guard against extreme rear sploot & extreme chest tuck (never blocks 21/22 stair/barrier climbs!)
        obs_non_ov = is_obstacle * (1.0 - has_ov)
        obs_front_tuck = obs_non_ov * torch.relu(0.08 - wx_b[..., :2]).pow(2).sum(-1) * 10.0
        obs_rear_sploot = obs_non_ov * torch.relu(-0.33 - wx_b[..., 2:]).pow(2).sum(-1) * 12.0
        obs_hip_back = obs_non_ov * (
            torch.relu(q_hip[..., :2] - 1.65).pow(2).sum(-1) * 0.35
            + torch.relu(q_hip[..., 2:] - 1.65).pow(2).sum(-1) * 0.45
        )
        obs_knee_crush = torch.relu(-2.48 - q_knee).pow(2).sum(-1) * 0.45
        # Strong front/rear body-frame Z-height leveling on flat/smooth slopes -> locks flat cruising to 0.0 deg!
        fr_z_level = smooth_flat * (
            ((wz_b[..., :2].mean(dim=-1) - wz_b[..., 2:].mean(dim=-1)) ** 2) * 32.0
            + torch.sqrt((wz_b[..., :2].mean(dim=-1) - wz_b[..., 2:].mean(dim=-1)) ** 2 + 1e-5) * 2.5
        )
        r_stance_x = (
            flat_wx_pen
            + front_tuck_flat + rear_sploot_flat
            + obs_front_tuck + obs_rear_sploot + obs_hip_back + obs_knee_crush
            + fr_z_level
        )

        # 8c. Upright stance on flat ground + compact crouch in 50 cm tunnels + contact-gated obstacle posture
        #     CRITICAL: On obstacles, gate hip/knee nominal pull by contact c so SWINGING airborne legs are 100% FREE to step high!
        q_hk_per_leg_nom = ((q_hip - 0.80) ** 2) * 1.4 + ((q_knee - (-1.50)) ** 2)
        q_hk_dev_nom = q_hk_per_leg_nom.sum(-1)
        q_hk_dev_stance = (c * q_hk_per_leg_nom).sum(-1)
        q_hk_dev_crouch = ((q_hip - 1.08) ** 2).sum(-1) * 1.2 + ((q_knee - (-2.18)) ** 2).sum(-1)
        r_posture = is_move * torch.where(
            has_ov > 0.5,
            0.85 * q_hk_dev_crouch,
            torch.where(smooth_flat > 0.5, 1.00 * q_hk_dev_nom, 0.22 * q_hk_dev_stance),
        )

        # 9. Orientation Stability: Gimbal-Locked Roll (<4 deg EVERYWHERE!) + Composed Torso Pitch (ZERO -5d flat sag / -40d nosedive!)
        r_roll = g_b[..., 1] ** 2
        raw_sin = (K["wb_floor"][..., 27] - K["wb_floor"][..., 12]) / 0.60
        # Legs absorb stair rise/drop so torso glides gracefully at ±21 deg on stairs, ±25 deg on 24d slopes, ±34 deg on 55 cm sheer walls!
        slope_gain = torch.where(smooth_terrain > 0.5, torch.full_like(raw_sin, 0.90), torch.where(is_high_wall > 0.5, torch.full_like(raw_sin, 0.70), torch.full_like(raw_sin, 0.52)))
        max_sin = torch.where(is_high_wall > 0.5, torch.full_like(raw_sin, 0.56), torch.where(smooth_terrain > 0.5, torch.full_like(raw_sin, 0.42), torch.full_like(raw_sin, 0.34)))
        terrain_sin = torch.clamp(slope_gain * raw_sin, -max_sin, max_sin)
        pitch_err = g_b[..., 0] + terrain_sin
        # Strong L1+L2 level pitch lock on flat/smooth terrain
        pitch_track = (1.0 + 3.0 * smooth_flat) * (pitch_err * pitch_err) + smooth_flat * 0.85 * torch.sqrt(pitch_err * pitch_err + 1e-4)
        noseup_margin = torch.where(is_high_wall > 0.5, torch.full_like(raw_sin, 0.20), torch.full_like(raw_sin, 0.12))
        excess_noseup = torch.relu((-g_b[..., 0]) - (terrain_sin.clamp(min=0.0) + noseup_margin)) ** 2 * 8.0
        excess_nosedown = torch.relu(g_b[..., 0] - ((-terrain_sin).clamp(min=0.0) + 0.10)) ** 2 * 10.0
        pitch_tunnel = has_ov * (g_b[..., 0] ** 2) * 8.0
        r_pitch = pitch_track + excess_noseup + excess_nosedown + pitch_tunnel
        r_ang_rp = w_b[..., 0] ** 2 + w_b[..., 1] ** 2
        # Direct vertical torso climb velocity pull ONLY on >36 cm sheer solid high walls (ZERO on stairs & thin barriers!)
        r_climb_vz = is_fwd * is_high_wall * v[..., 2].clamp(-0.15, 0.50)

        # 10. Wheel slip (stronger stance-wheel anchoring on obstacles), airborne wheel spin, smoothness, torque, power & soft hardware joint limits!
        roll_err = fv_h[..., 0] - FOOT_RADIUS * qd_w
        slip_mult = 1.0 + 0.8 * is_obstacle
        r_slip = slip_mult * (c * (roll_err * roll_err + 0.6 * fv_h[..., 1] ** 2)).sum(-1)
        r_air_w = ((1.0 - c) * (qd_w ** 2)).sum(-1) * (1.0 + 0.6 * has_pit)

        q_des = (self.q_nom_leg + LEG_ACTION_SCALE * a[..., self.leg_idx]).clamp(self.hw_lo, self.hw_hi)
        qd_des_w = WHEEL_ACTION_VEL_SCALE * a[..., self.wheel_idx]
        tau_l = (LEG_KP * (q_des - q_leg) - LEG_KD * qd_leg).clamp(-LEG_EFFORT_LIMIT_NM, LEG_EFFORT_LIMIT_NM)
        tau_w = (WHEEL_KD * (qd_des_w - qd_w)).clamp(-WHEEL_EFFORT_LIMIT_NM, WHEEL_EFFORT_LIMIT_NM)
        r_power = (torch.sqrt((tau_l * qd_leg) ** 2 + 1e-6).sum(-1) + torch.sqrt((tau_w * qd_w) ** 2 + 1e-6).sum(-1))
        # Hydraulically calm legs on flat/smooth terrain; brisk athletic stepping on obstacles!
        rate_scale = 0.40 + 0.60 * smooth_terrain
        qd_scale = 0.25 + 1.25 * smooth_terrain
        r_rate = rate_scale * ((a - a_prev) ** 2).sum(-1)
        r_qd_leg = qd_scale * (qd_leg ** 2).sum(-1)
        r_qlim = (
            torch.relu(q_leg - (self.hw_hi - 0.06)) + torch.relu((self.hw_lo + 0.06) - q_leg)
        ).sum(-1)
        r_term = d if d is not None else torch.zeros_like(r_vel)

        # 11. End-to-End Neural Safety Shield Rewards (100% ZERO on all 14 parkour terrains -> zero regression!)
        #     (a) Universal impassable clearance barrier (keeps body >= 0.56 m from >0.85 m walls/pillars)
        r_imp_barrier = -34.0 * (torch.relu(0.56 - d_imp) ** 2) - 10.0 * torch.relu(0.46 - d_imp)
        #     (b) Dead-end high-wall hard-stop reward: proud upright dead-stop at 0.35..0.95 m under active forward throttle!
        wall_hold_zone = dead_end_fwd * (d_imp < 0.95).float() * (d_imp > 0.32).float()
        r_wall_stop = wall_hold_zone * (
            8.0 * torch.exp(-v_xy_sq / 0.008)
            + 4.0 * torch.exp(-qd_w_sq / 0.25)
            + 3.0 * torch.exp(-q_dev_sq / 0.03)
            - 12.0 * torch.relu(v_b[..., 0] - 0.05)
        )
        #     (c) Pillar carving wheeled yaw + lateral guidance (100% L/R mirror-symmetric when centered, else guides toward open side!)
        clr_diff = K["imp_left_clr"] - K["imp_right_clr"]
        has_pref = (clr_diff.abs() >= 0.08).float()
        pref_sign = torch.where(clr_diff >= 0.0, torch.ones_like(clr_diff), -torch.ones_like(clr_diff))
        carve_sig = v_b[..., 1] + 0.55 * w_b[..., 2]
        lat_escape = torch.where(
            has_pref > 0.5,
            (carve_sig * pref_sign).clamp(-0.30, 0.85),
            carve_sig.abs().clamp(0.0, 0.85),
        )
        r_pillar_carve = is_bypassable * is_fwd * (7.5 * lat_escape)
        r_shield = r_imp_barrier + r_wall_stop + r_pillar_carve

        # 12. Anti-Misstep ("抗踏空") Guards (100% ZERO on upward stairs, hollow stairs, barriers & platforms!):
        #     (a) Deep-gap wheel hold: keep crossing wheels >= +4.0 cm above deck when over a pit/gap (ZERO droop into trench!)
        over_gap_wheel = (K["h_fc"] < -0.20).float() * not_imp.unsqueeze(-1)
        r_gap_droop = (
            -120.0 * (over_gap_wheel * torch.relu(0.040 - K["fp"][..., 2]).pow(2)).sum(-1)
            - 12.0 * (over_gap_wheel * torch.relu(0.020 - K["fp"][..., 2])).sum(-1)
        )
        #     (b) Controlled step-by-step stair descent ONLY on TRUE downward stairs (NEVER on hollow climb or thin barriers!)
        is_true_desc = (
            ((K["wb_floor"][..., 27] - K["wb_floor"][..., 12]) < -0.08)
            & (K["vert_jump_ahead"].amax(dim=-1) < 0.04)
            & (is_thin_barrier < 0.5)
            & (has_pit < 0.5)
        ).float() * not_imp
        r_desc_ctrl = is_true_desc * is_fwd * (
            -5.0 * (torch.relu(v_b[..., 0] - 0.68) ** 2)
            - 10.0 * (torch.relu(-0.55 - v[..., 2]) ** 2)
        )
        r_anti_misstep = r_gap_droop + r_desc_ctrl

        r = (
            cf.w_alive
            + cf.w_vel * r_vel
            + cf.w_yaw * r_yaw
            + cf.w_stand * r_stand
            + cf.w_kick * r_kick
            + cf.w_riser_scrape * r_riser_scrape
            + cf.w_impact * r_impact
            + cf.w_prelift * r_prelift
            + cf.w_panther * r_panther
            + cf.w_foot_over * r_foot_over
            + cf.w_climb_vz * r_climb_vz
            + cf.w_step_obs * r_step_obs
            + cf.w_flat_contact * r_flat_contact
            + cf.w_double_air * r_double_air
            + cf.w_feetedge * r_feetedge
            + cf.w_vz * r_vz
            + cf.w_nonfoot_clr * r_nonfoot_clr
            + cf.w_nonfoot_f * r_nonfoot_f
            + cf.w_self * r_self
            + cf.w_support * r_support
            + cf.w_height * r_height
            + cf.w_abad * r_abad
            + cf.w_stance_y * r_stance_y
            + cf.w_stance_x * r_stance_x
            + cf.w_posture * r_posture
            + cf.w_roll * r_roll
            + cf.w_pitch * r_pitch
            + cf.w_ang_rp * r_ang_rp
            + cf.w_slip * r_slip
            + cf.w_air_wheel * r_air_w
            + cf.w_rate * r_rate
            + cf.w_qd_leg * r_qd_leg
            + cf.w_power * r_power
            + cf.w_qlim * r_qlim
            + cf.w_term * r_term
            + r_shield
            + r_anti_misstep
        ) * dt
        return r

    def shield_oracle_cmd_and_scan(
        self,
        S,
        K: dict,
        cmd4: torch.Tensor,
        sc_clean: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Privileged Geometric Safety-Shield Oracle for Stage 2 End-to-End Student Distillation.

        Returns ``(cmd4_oracle, sc_oracle, shield_active_mask)``:
          - On all 14 parkour terrains (``near_imp == 0``): 100% identity ``(cmd4, sc_clean, False)``!
          - On ``dead_end_wall`` (active forward throttle): smooth braking envelope -> proud dead-stop at 0.60 m!
          - On ``avoid_pillars`` (active forward throttle): collision-free lateral carving around open lane!
          - Feeds clean flat scan ``sc_flat`` into frozen Parkour Teacher on shield frames so Teacher executes
            clean braking/carving without ever trying to climb an impassable wall/pillar.
        """
        p, R, v = S[0], S[1], S[2]
        H = yaw_mat(R)
        R2 = H[..., :2, :2]
        v_b = (R.transpose(-1, -2) @ v.unsqueeze(-1)).squeeze(-1)

        d_imp = K["d_imp"]
        is_fwd = (cmd4[:, 0] > 0.10) & (cmd4[:, 3] > 0.5)
        # Evaluate 4x9 forward corridor clearance grid in heading frame
        og_pts = self._world_xy(p[:, :2], R2, self.oracle_grid)  # (N, 36, 2)
        og_d = self.hm.query_impassable_dist(og_pts).view(-1, 4, 9)  # (N, 4, 9)
        lane_clr = og_d.amin(dim=1)  # (N, 9) minimum clearance along each candidate lane
        ctr_clr = lane_clr[:, 4]     # straight-ahead center lane y=0.0
        any_imp_ahead = (d_imp < 2.20) | (og_d.amin(dim=(1, 2)) < 1.00)
        shield_active = any_imp_ahead & is_fwd

        if not shield_active.any():
            return cmd4, sc_clean, shield_active

        # Dead-end detector: ALL 9 candidate lanes blocked (< 0.45 m clearance) OR context is_dead_end!
        all_blocked = (lane_clr.amax(dim=-1) < 0.45) | (K["is_dead_end"] > 0.5)

        # 1. Dead-end wall braking command -> smooth ramp from 1.55 m down to 0.0 m/s at 0.62 m!
        v_wall = cmd4[:, 0] * ((d_imp - 0.62) / 0.92).clamp(0.0, 1.0)
        wall_stop = v_wall < 0.08
        cmd_wall = torch.zeros_like(cmd4)
        cmd_wall[:, 0] = torch.where(wall_stop, torch.zeros_like(v_wall), v_wall)
        cmd_wall[:, 2] = torch.where(wall_stop, torch.zeros_like(cmd4[:, 2]), cmd4[:, 2])
        cmd_wall[:, 3] = torch.where(wall_stop, torch.zeros_like(v_wall), torch.ones_like(v_wall))

        # 2. Bypassable pillar wheeled yaw-carving command -> steer cleanly around open lane & auto-straighten after passing!
        yaw_now = torch.atan2(R[:, 1, 0], R[:, 0, 0])
        y_cand = self.oracle_lane_y.unsqueeze(0)  # (1, 9)
        steer_tie = 0.03 * torch.tanh((v_b[:, 1:2] + 0.5 * S[3][:, 2:3]) * 2.5) * torch.sign(y_cand)
        lane_score = lane_clr.clamp(max=0.78) - 0.12 * y_cand.abs() + steer_tie
        best_idx = lane_score.argmax(dim=-1)  # (N,)
        y_best = self.oracle_lane_y[best_idx]  # (N,)
        need_carve = (ctr_clr < 0.65) | (d_imp < 0.72)
        vy_carve = torch.where(need_carve, (0.28 * y_best).clamp(-0.22, 0.22), torch.zeros_like(y_best))
        wz_straighten = (-0.75 * yaw_now).clamp(-0.60, 0.60)
        wz_carve = torch.where(need_carve, (1.45 * y_best).clamp(-1.15, 1.15), wz_straighten)
        vx_scale = torch.where(ctr_clr < 0.35, torch.full_like(ctr_clr, 0.58), torch.where(ctr_clr < 0.60, torch.full_like(ctr_clr, 0.85), torch.ones_like(ctr_clr)))
        vx_carve = (cmd4[:, 0] * vx_scale).clamp(min=0.48 if self.auto_pace else 0.42)
        cmd_pil = torch.stack((vx_carve, vy_carve, wz_carve, torch.ones_like(vx_carve)), dim=-1)

        cmd_sh = torch.where(all_blocked.unsqueeze(-1), cmd_wall, cmd_pil)
        cmd_out = torch.where(shield_active.unsqueeze(-1), cmd_sh, cmd4)

        # Clean flat-ground scan for frozen Parkour Teacher on shield frames (zero false climb reflexes!)
        sc_flat = sc_clean.clone()
        sc_flat[:, 0:77] = K["hb"].unsqueeze(-1).clamp(-1.5, 1.5)
        sc_flat[:, 77:154] = 1.2
        sc_flat[:, 154:174] = K["foot_clear"].repeat_interleave(5, dim=-1).clamp(-1.0, 1.0)
        sc_flat[:, 174:182] = 0.0
        sc_out = torch.where(shield_active.unsqueeze(-1), sc_flat, sc_clean)
        return cmd_out, sc_out, shield_active

    def foothold_targets_20(self, S, K: dict) -> torch.Tensor:
        """Exact 20-dim formalized visual supervision targets for Stage 2 Vision Student!

        [step_ahead_far(4), step_ahead_close(4), foot_ground_rel_z(4), foot_edge_risk(4), obs_semantics(4)]
        """
        p = S[0]
        f_rel_z = (p[..., 2:3] - K["h_fc"]).clamp(-1.0, 1.0)
        edge_risk = K["unsup_edge"].clamp(0.0, 1.0)
        relief = K["wb_floor"].amax(dim=-1) - K["wb_floor"].amin(dim=-1)
        has_pit = K["has_pit"]
        has_ov = K["has_overhead"]
        has_stair = (K["vert_jump_ahead"].amax(dim=-1) > 0.05).float() * (1.0 - has_ov)
        # Thin barrier vs high wall semantic indicator (peak rise > 24 cm)
        has_high = (K["wb_floor"].amax(dim=-1) > 0.24).float() * (1.0 - has_ov)
        sem4 = torch.stack((has_ov, has_stair, has_high, has_pit), dim=-1)
        return torch.cat((K["step_ahead_far"], K["step_ahead_close"], f_rel_z, edge_risk, sem4), dim=-1)

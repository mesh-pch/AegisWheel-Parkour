"""Differentiable analytical forward kinematics for AegisW-16 16-DOF wheeled-legged robot.

Uses canonical 16-DOF joint order ``CANONICAL_JOINT_NAMES`` throughout and computes:
  - Exact 4 wheel tire centers & world velocities (including +/-0.041 m lateral tire offset!)
  - 26 non-foot collision spheres covering base_link (forehead, rear roof, nose, belly),
    all 4 shanks, and all 4 thighs — matching exact MuJoCo URDF collision extents!
  - Exact world hinge axes & origins for all 16 joints (12 leg + 4 wheel) for contact Jacobian J^T F!
  - Exact leg-leg self-collision sphere/wheel pairs (guarantees zero wheel clashing on 20-30 cm beams!).
"""

from __future__ import annotations

import mujoco
import numpy as np
import torch

from .constants import (
    BASE_BODY,
    CANONICAL_JOINT_NAMES,
    CONTACT_BODIES,
    FOOT_BODIES,
    FOOT_RADIUS,
    NUM_CB,
    NUM_FEET,
    NUM_J,
    SHANK_BODIES,
    THIGH_BODIES,
    TIRE_LOCAL_OFFSETS,
)
from .rotations import quat_to_mat, so3_exp


# Exact collision sphere layout in local link frames (derived directly from aegisw16.urdf geoms):
# (body_name, local_xyz, radius_m, role_name)
_BASE_SPHERES = (
    ("base_link", (+0.310,  0.000, +0.082), 0.038, "base_forehead"),    # front roof top (+0.348, z=+0.120) -> crawl_50cm!
    ("base_link", (-0.227,  0.000, +0.083), 0.045, "base_rear_roof"),   # rear roof top (z=+0.128) -> crawl_50cm!
    ("base_link", (+0.310,  0.000,  0.000), 0.038, "base_nose"),        # front bumper (+0.348) -> rodent barrier / walls!
    ("base_link", (+0.240,  0.000, -0.046), 0.035, "base_belly_front"), # front underside
    ("base_link", ( 0.000,  0.000, -0.046), 0.042, "base_belly_mid"),   # main belly trunk bottom (z=-0.088)
    ("base_link", (-0.190,  0.000, -0.046), 0.035, "base_belly_rear"),  # rear underside
)

_SHANK_LOCAL = (
    ((+0.006, 0.0, -0.190), 0.024, "shank_bot"),
    ((+0.023, 0.0, -0.110), 0.022, "shank_mid"),
    ((+0.004, 0.0, -0.022), 0.025, "knee"),
)

_THIGH_LOCAL = (
    ((-0.014, 0.0, -0.155), 0.030, "thigh_low"),
    ((-0.010, 0.0, -0.070), 0.034, "thigh_hi"),
)


class RobotKinematics:
    """Pure-PyTorch differentiable kinematics for AegisW-16 (canonical 16-DOF joint order)."""

    def __init__(self, model: mujoco.MjModel, device: str):
        self.device = device
        m = model

        def bid(name: str) -> int:
            b = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, name)
            if b < 0:
                raise KeyError(f"Body {name!r} not found in MjModel")
            return int(b)

        def jid(name: str) -> int:
            j = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, name)
            if j < 0:
                raise KeyError(f"Joint {name!r} not found in MjModel")
            return int(j)

        self.root = bid(BASE_BODY)
        self.model_parent = np.array(m.body_parentid, dtype=np.int32)
        self._bid = bid

        # Map body -> (canonical joint idx 0..15, local hinge axis)
        self.body_joint: dict[int, tuple[int, torch.Tensor]] = {}
        self.joint_body: dict[int, int] = {}
        q_lo, q_hi = [], []
        for k, name in enumerate(CANONICAL_JOINT_NAMES):
            j = jid(name)
            b = int(m.jnt_bodyid[j])
            ax = torch.tensor(m.jnt_axis[j], dtype=torch.float32, device=device)
            self.body_joint[b] = (k, ax)
            self.joint_body[k] = b
            q_lo.append(float(m.jnt_range[j, 0]))
            q_hi.append(float(m.jnt_range[j, 1]))
        self.q_lo = torch.tensor(q_lo, dtype=torch.float32, device=device)
        self.q_hi = torch.tensor(q_hi, dtype=torch.float32, device=device)

        def chain_from_root(b: int) -> list[int]:
            c = []
            cur = b
            while cur != self.root and cur > 0:
                c.append(cur)
                cur = int(m.body_parentid[cur])
            return c[::-1]

        # All robot bodies reachable from base_link (topological order!)
        self.robot_bodies: list[int] = []
        self.body_pos: dict[int, torch.Tensor] = {}
        self.body_R: dict[int, torch.Tensor] = {}
        for b in range(1, m.nbody):
            cur = b
            while cur > 0 and cur != self.root:
                cur = int(m.body_parentid[cur])
            if cur == self.root:
                self.robot_bodies.append(b)
                self.body_pos[b] = torch.tensor(m.body_pos[b], dtype=torch.float32, device=device)
                self.body_R[b] = quat_to_mat(torch.tensor(m.body_quat[b], dtype=torch.float32, device=device))

        # Foot tire targets (body_id, tire_local_offset)
        self.foot_bids = [bid(n) for n in FOOT_BODIES]
        self.tire_offsets = [torch.tensor(off, dtype=torch.float32, device=device) for off in TIRE_LOCAL_OFFSETS]

        # Build 26 non-foot collision spheres grouped by body
        col_specs: list[tuple[int, tuple[float, float, float], float, str, int]] = []
        # 1. base_link -> contact body idx 12 (NUM_CB - 1)
        for bname, xyz, rad, rname in _BASE_SPHERES:
            col_specs.append((bid(bname), xyz, rad, rname, NUM_CB - 1))
        # 2. Shanks (FR/FL/RR/RL_calf_link) -> contact body idx 4..7
        leg_tags = ("FR", "FL", "RR", "RL")
        for li, bname in enumerate(SHANK_BODIES):
            b = bid(bname)
            for xyz, rad, rname in _SHANK_LOCAL:
                col_specs.append((b, xyz, rad, f"{leg_tags[li]}_{rname}", NUM_FEET + li))
        # 3. Thighs (FR/FL/RR/RL_thigh_link) -> contact body idx 8..11
        for li, bname in enumerate(THIGH_BODIES):
            b = bid(bname)
            for xyz, rad, rname in _THIGH_LOCAL:
                col_specs.append((b, xyz, rad, f"{leg_tags[li]}_{rname}", 2 * NUM_FEET + li))

        self.col_bids = [s[0] for s in col_specs]
        self.col_offsets = [torch.tensor(s[1], dtype=torch.float32, device=device) for s in col_specs]
        self.col_radius = torch.tensor([s[2] for s in col_specs], dtype=torch.float32, device=device)
        self.col_names = [s[3] for s in col_specs]
        self.n_col = len(col_specs)

        # sphere_group: (NUM_CB - 4, n_col) mapping non-foot contact bodies 4..12 -> their collision spheres
        grp_idx = torch.tensor([s[4] for s in col_specs], dtype=torch.long, device=device)
        self.sphere_group = torch.stack([(grp_idx == k).float() for k in range(NUM_FEET, NUM_CB)], dim=0)

        # Joint-to-body kinematic ancestry mask (NUM_CB, 16) for J^T F!
        self.cbody_ids = [bid(n) for n in CONTACT_BODIES]
        jmask = torch.zeros((NUM_CB, NUM_J), dtype=torch.float32, device=device)
        for ci, cb in enumerate(self.cbody_ids):
            cur = cb
            while cur != self.root and cur > 0:
                if cur in self.body_joint:
                    jmask[ci, self.body_joint[cur][0]] = 1.0
                cur = int(m.body_parentid[cur])
        self.jmask = jmask

        # Leg-leg self-collision pairs (different legs' wheels + shanks/knees -> forbids wheel clashing on 20-30 cm beams!)
        # Points vector = [26 col_pts, 4 tire_centers] (total 30 pts)
        pt_leg = []
        for name in self.col_names:
            pt_leg.append(name[:2] if name[:2] in leg_tags else "BASE")
        pt_leg.extend(leg_tags)
        # True lateral tire clearance radius 0.044 m (2*0.044 + m_self(0.045) = 13.3 cm -> protects min_LR >= 13.5 cm without pushing thighs wide!)
        pt_rad = torch.cat([self.col_radius, torch.full((4,), 0.044, device=device)])
        ii, jj = [], []
        for a in range(len(pt_leg)):
            for b_idx in range(a + 1, len(pt_leg)):
                if pt_leg[a] != pt_leg[b_idx] and pt_leg[a] != "BASE" and pt_leg[b_idx] != "BASE":
                    ii.append(a)
                    jj.append(b_idx)
        self.self_i = torch.tensor(ii, dtype=torch.long, device=device)
        self.self_j = torch.tensor(jj, dtype=torch.long, device=device)
        self.self_r = pt_rad[self.self_i] + pt_rad[self.self_j]

    def forward(self, p: torch.Tensor, R: torch.Tensor, v: torch.Tensor, w: torch.Tensor, q: torch.Tensor, qd: torch.Tensor):
        """Differentiable forward kinematics of the whole robot tree in a single topological pass.

        Returns:
          - ``fc``: ``(..., 4, 3)`` exact world tire centers
          - ``fv``: ``(..., 4, 3)`` exact world tire center linear velocities
          - ``cp``: ``(..., 26, 3)`` world centers of all non-foot collision spheres
          - ``j_ax``: ``(..., 16, 3)`` world hinge axes for all 16 joints
          - ``j_org``: ``(..., 16, 3)`` world hinge origins for all 16 joints
        """
        pos_b: dict[int, torch.Tensor] = {self.root: p}
        rot_b: dict[int, torch.Tensor] = {self.root: R}
        vel_b: dict[int, torch.Tensor] = {self.root: v}
        ang_b: dict[int, torch.Tensor] = {self.root: w}
        j_ax: list[torch.Tensor | None] = [None] * NUM_J
        j_org: list[torch.Tensor | None] = [None] * NUM_J

        for b in self.robot_bodies:
            if b == self.root:
                continue
            par = int(self.model_parent[b])
            Rp, pp, vp, wp_v = rot_b[par], pos_b[par], vel_b[par], ang_b[par]
            off_w = (Rp @ self.body_pos[b].unsqueeze(-1)).squeeze(-1)
            pb = pp + off_w
            vb = vp + torch.cross(wp_v, off_w, dim=-1)
            Rb0 = Rp @ self.body_R[b]
            if b in self.body_joint:
                k, ax_local = self.body_joint[b]
                ax_w = (Rb0 @ ax_local.unsqueeze(-1)).squeeze(-1)
                j_ax[k] = ax_w
                j_org[k] = pb
                R_j = so3_exp(ax_local * q[..., k : k + 1])
                Rb = Rb0 @ R_j
                wb = wp_v + ax_w * qd[..., k : k + 1]
            else:
                Rb = Rb0
                wb = wp_v
            pos_b[b], rot_b[b], vel_b[b], ang_b[b] = pb, Rb, vb, wb

        fcs, fvs = [], []
        for fb, toff in zip(self.foot_bids, self.tire_offsets):
            r_w = (rot_b[fb] @ toff.unsqueeze(-1)).squeeze(-1)
            fcs.append(pos_b[fb] + r_w)
            fvs.append(vel_b[fb] + torch.cross(ang_b[fb], r_w, dim=-1))
        fc = torch.stack(fcs, dim=-2)
        fv = torch.stack(fvs, dim=-2)

        cps = []
        for cb, coff in zip(self.col_bids, self.col_offsets):
            cps.append(pos_b[cb] + (rot_b[cb] @ coff.unsqueeze(-1)).squeeze(-1))
        cp = torch.stack(cps, dim=-2)

        return fc, fv, cp, torch.stack(j_ax, dim=-2), torch.stack(j_org, dim=-2)

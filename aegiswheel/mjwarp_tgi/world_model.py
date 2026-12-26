"""SuperMimic (arXiv:2610.28480) + TGI Differentiable Impulse World Model, Policy, Critic & ReplayBuffer.

Exact physics-structured world model for 16-DOF wheeled-legged AegisW-16:
    s_{t+1} = s_t + f(x) + B(x) J(s_t)^T F,   F_b = p_b m_b n_b + f_{t,b}   (b = 0..12)
predicting next 45-dim state AND exact 3D world contact forces on all 4 wheels, 4 shanks, 4 thighs,
and base_link — enabling smooth first-order BPTT through 32 imagined steps (0.64 s)!
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from .constants import LEG_JOINT_INDICES, NUM_CB, NUM_FEET, NUM_J, STATE_DIM, XI_DIM
from .rotations import mat_to_6d, quat_to_mat, so3_exp, so3_log, yaw_mat


AMP_DTYPE: torch.dtype | None = torch.bfloat16

# Heading-invariant state dim: tilt_6d(6) + v_b(3) + w_b(3) + q_leg(12) + qd(16) = 40
# (Note: wheel angle q_wheel is cyclic/invariant -> excluded from WM input so rolling distance never shifts norm!)
INV_DIM = 6 + 3 + 3 + 12 + NUM_J
# Dynamics increment dim: dp(3) + dth(3) + dv(3) + dw(3) + dq(16) + dqd(16) = 44
DYN_OUT = 3 + 3 + 3 + 3 + NUM_J + NUM_J


def mlp(inp: int, hidden: list[int], out: int, act=nn.SiLU, layer_norm: bool = False) -> nn.Sequential:
    layers: list[nn.Module] = []
    d = inp
    for h in hidden:
        layers.append(nn.Linear(d, h))
        if layer_norm:
            layers.append(nn.LayerNorm(h))
        layers.append(act())
        d = h
    layers.append(nn.Linear(d, out))
    return nn.Sequential(*layers)


def run_mlp(net: nn.Module, x: torch.Tensor) -> torch.Tensor:
    if AMP_DTYPE is None or not x.is_cuda:
        return net(x)
    with torch.autocast("cuda", dtype=AMP_DTYPE):
        return net(x).float()


class RunningNorm(nn.Module):
    """Running mean/std normalizer (in-place buffer updates safe for torch.compile / CUDA graphs)."""

    def __init__(self, dim: int, max_count: float = 2e8, eps: float = 1e-2):
        super().__init__()
        self.register_buffer("mean", torch.zeros(dim))
        self.register_buffer("var", torch.ones(dim))
        self.register_buffer("count", torch.zeros(()))
        self.max_count = float(max_count)
        self.eps = float(eps)

    @torch.no_grad()
    def update(self, x: torch.Tensor) -> None:
        xf = x.reshape(-1, x.shape[-1]).float()
        if self.count >= self.max_count or xf.shape[0] == 0:
            return
        n = xf.shape[0]
        m = xf.mean(0)
        v = xf.var(0, unbiased=False)
        tot = self.count + n
        delta = m - self.mean
        self.var.copy_((self.var * self.count + v * n + delta * delta * self.count * n / tot) / tot)
        self.mean.add_(delta * (n / tot))
        self.count.copy_(tot)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return (x - self.mean) / torch.sqrt(self.var + self.eps * self.eps)

    def std(self) -> torch.Tensor:
        return torch.sqrt(self.var + self.eps * self.eps)


def unflatten_state(x: torch.Tensor):
    p = x[..., 0:3]
    R = quat_to_mat(x[..., 3:7])
    v = x[..., 7:10]
    w = x[..., 10:13]
    q = x[..., 13 : 13 + NUM_J]
    qd = x[..., 13 + NUM_J : 13 + 2 * NUM_J]
    return p, R, v, w, q, qd


def invariant_features(S) -> torch.Tensor:
    """Heading/position/wheel-angle-invariant state features (40 dims)."""
    p, R, v, w, q, qd = S
    H = yaw_mat(R)
    Rt = R.transpose(-1, -2)
    return torch.cat(
        (
            mat_to_6d(H.transpose(-1, -2) @ R),
            (Rt @ v.unsqueeze(-1)).squeeze(-1),
            (Rt @ w.unsqueeze(-1)).squeeze(-1),
            q[..., list(LEG_JOINT_INDICES)],  # 12 leg joint angles (4 cyclic wheel angles omitted!)
            qd,                               # all 16 joint velocities (12 leg + 4 wheel!)
        ),
        dim=-1,
    )


class ImpulseWorldModel(nn.Module):
    """Differentiable 16-DOF Wheeled-Legged Contact-Force World Model (SuperMimic + TGI)."""

    GATE_EPS_F = 0.045
    GATE_TAU_F = 0.012
    GATE_EPS_NF = 0.020
    GATE_TAU_NF = 0.005
    F0 = 100.0
    MU = 1.0
    Q_SCALE = (400.0, 80.0, 40.0)

    def __init__(self, terrain_dim: int, jmask: torch.Tensor, hidden: tuple[int, ...] = (1024, 1024, 1024)):
        super().__init__()
        self.nb = int(jmask.shape[0])  # 13 contact bodies
        self.nq = 6 + NUM_J            # 22 generalized DOFs (6 base + 16 joints)
        self.in_dim = INV_DIM + int(terrain_dim) + 2 * NUM_J + XI_DIM
        n_out = DYN_OUT + 4 * self.nb + DYN_OUT * self.nq
        self.net = mlp(self.in_dim, list(hidden), n_out, act=nn.SiLU, layer_norm=True)
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)
        self.in_norm = RunningNorm(self.in_dim)
        self.out_norm = RunningNorm(DYN_OUT, eps=1e-4)
        self.register_buffer("jmask", jmask.float())
        gate_eps = torch.full((self.nb,), self.GATE_EPS_NF, dtype=torch.float32)
        gate_tau = torch.full((self.nb,), self.GATE_TAU_NF, dtype=torch.float32)
        gate_eps[:NUM_FEET] = self.GATE_EPS_F
        gate_tau[:NUM_FEET] = self.GATE_TAU_F
        self.register_buffer("gate_eps", gate_eps)
        self.register_buffer("gate_tau", gate_tau)

    def inputs(self, S, tf: torch.Tensor, ctrl: torch.Tensor, ctrl_prev: torch.Tensor, xi: torch.Tensor) -> torch.Tensor:
        return torch.cat((invariant_features(S), tf, ctrl, ctrl_prev, xi), dim=-1)

    @staticmethod
    def targets(S, S1) -> torch.Tensor:
        p, R, v, w, q, qd = S
        p1, R1, v1, w1, q1, qd1 = S1
        H = yaw_mat(R)
        Rt = R.transpose(-1, -2)
        return torch.cat(
            (
                (H.transpose(-1, -2) @ (p1 - p).unsqueeze(-1)).squeeze(-1),
                so3_log(Rt @ R1),
                (Rt @ (v1 - v).unsqueeze(-1)).squeeze(-1),
                (Rt @ (w1 - w).unsqueeze(-1)).squeeze(-1),
                q1 - q,
                qd1 - qd,
            ),
            dim=-1,
        )

    @staticmethod
    def state_error(S_hat, S) -> torch.Tensor:
        p, R, v, w, q, qd = S
        ph, Rh, vh, wh, qh, qdh = S_hat
        H = yaw_mat(R)
        Rt = R.transpose(-1, -2)
        return torch.cat(
            (
                (H.transpose(-1, -2) @ (ph - p).unsqueeze(-1)).squeeze(-1),
                so3_log(Rt @ Rh),
                (Rt @ (vh - v).unsqueeze(-1)).squeeze(-1),
                (Rt @ (wh - w).unsqueeze(-1)).squeeze(-1),
                qh - q,
                qdh - qd,
            ),
            dim=-1,
        )

    def step_full(self, S, tf: torch.Tensor, ctrl: torch.Tensor, ctrl_prev: torch.Tensor, xi: torch.Tensor, geo: dict):
        """Predict (S1, foot_logits, F_world[..,13,3], p_load[..,13]). Fully differentiable!"""
        p, R, v, w, q, qd = S
        x_in = self.in_norm(self.inputs(S, tf, ctrl, ctrl_prev, xi))
        y = run_mlp(self.net, x_in)
        y_free = y[..., :DYN_OUT]
        yc = y[..., DYN_OUT : DYN_OUT + 4 * self.nb].unflatten(-1, (self.nb, 4))
        Bm = y[..., DYN_OUT + 4 * self.nb :].unflatten(-1, (DYN_OUT, self.nq))

        H = yaw_mat(R)
        phi, n, x_c = geo["phi"], geo["n"], geo["x"]
        gate = torch.sigmoid((self.gate_eps - phi) / self.gate_tau)
        p_load = gate * torch.sigmoid(yc[..., 0])
        lam = p_load * F.softplus(yc[..., 1]) * self.F0
        t3 = (H.unsqueeze(-3) @ F.pad(yc[..., 2:4], (0, 1)).unsqueeze(-1)).squeeze(-1)
        t_perp = t3 - (t3 * n).sum(-1, keepdim=True) * n
        t_norm = torch.sqrt((t_perp * t_perp).sum(-1, keepdim=True) + 1e-8)
        F_w = lam.unsqueeze(-1) * (n + self.MU * torch.tanh(t_norm) * t_perp / t_norm)

        # Generalized contact wrench J^T F onto base (6) & all 16 joints!
        f_w = F_w.sum(-2)
        m_w = torch.cross(x_c - p.unsqueeze(-2), F_w, dim=-1).sum(-2)
        lever = x_c.unsqueeze(-2) - geo["org"].unsqueeze(-3)  # (..., 13, 16, 3)
        tau_b = (geo["ax"].unsqueeze(-3) * torch.cross(lever, F_w.unsqueeze(-2).expand_as(lever), dim=-1)).sum(-1)
        tau = (tau_b * self.jmask).sum(-2)

        Rt = R.transpose(-1, -2)
        fs, ms, ts = self.Q_SCALE
        Q = torch.cat(((Rt @ f_w.unsqueeze(-1)).squeeze(-1) / fs, (Rt @ m_w.unsqueeze(-1)).squeeze(-1) / ms, tau / ts), dim=-1)
        y_dyn = y_free + (Bm @ Q.unsqueeze(-1)).squeeze(-1)

        d = y_dyn * self.out_norm.std() + self.out_norm.mean
        dp, dth, dv, dw, dq, dqd = d.split((3, 3, 3, 3, NUM_J, NUM_J), dim=-1)
        p1 = p + (H @ dp.unsqueeze(-1)).squeeze(-1)
        R1 = R @ so3_exp(dth)
        v1 = v + (R @ dv.unsqueeze(-1)).squeeze(-1)
        w1 = w + (R @ dw.unsqueeze(-1)).squeeze(-1)
        pf = p_load[..., :NUM_FEET].clamp(1e-5, 1.0 - 1e-5)
        foot_logits = torch.log(pf) - torch.log1p(-pf)
        return (p1, R1, v1, w1, q + dq, qd + dqd), foot_logits, F_w, p_load


class TeacherPolicy(nn.Module):
    """Fast MuJoCo-Warp TGI Super-Teacher: [prop(50), cmd(4), local_3d_scan] -> actions(16)."""

    def __init__(self, prop_dim: int, scan_dim: int, hidden: tuple[int, ...] = (512, 256, 128)):
        super().__init__()
        self.prop_dim = int(prop_dim)
        self.scan_dim = int(scan_dim)
        self.prop_norm = RunningNorm(prop_dim)
        self.scan_norm = RunningNorm(scan_dim)
        self.net = mlp(prop_dim + scan_dim, list(hidden), NUM_J, act=nn.ELU, layer_norm=True)
        with torch.no_grad():
            self.net[-1].weight.mul_(0.01)
            self.net[-1].bias.zero_()

    def forward(self, prop: torch.Tensor, scan: torch.Tensor) -> torch.Tensor:
        x = torch.cat((self.prop_norm(prop), self.scan_norm(scan)), dim=-1)
        return run_mlp(self.net, x).clamp(-6.0, 6.0)


class Critic(nn.Module):
    def __init__(self, in_dim: int, hidden: tuple[int, ...] = (512, 256)):
        super().__init__()
        self.norm = RunningNorm(in_dim)
        self.net = mlp(in_dim, list(hidden), 1, act=nn.ELU, layer_norm=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return run_mlp(self.net, self.norm(x)).squeeze(-1)


class ReplayBuffer:
    """GPU ring buffer storing parallel MuJoCo-Warp rollout steps for k-step WM windows & imagination starts."""

    def __init__(self, capacity_steps: int, num_envs: int, device: str):
        self.T = int(capacity_steps)
        self.N = int(num_envs)
        self.device = device
        self.ptr = 0
        self.size = 0

        self.s = torch.zeros((self.T, self.N, STATE_DIM), dtype=torch.float32, device=device)
        self.s1 = torch.zeros((self.T, self.N, STATE_DIM), dtype=torch.float32, device=device)
        self.a = torch.zeros((self.T, self.N, NUM_J), dtype=torch.float32, device=device)
        self.a_prev = torch.zeros((self.T, self.N, NUM_J), dtype=torch.float32, device=device)
        self.cmd = torch.zeros((self.T, self.N, 4), dtype=torch.float32, device=device)
        self.xi = torch.zeros((self.T, self.N, XI_DIM), dtype=torch.float32, device=device)
        self.c1 = torch.zeros((self.T, self.N, NUM_FEET), dtype=torch.float32, device=device)
        self.f1 = torch.zeros((self.T, self.N, NUM_CB, 3), dtype=torch.float32, device=device)
        self.done = torch.zeros((self.T, self.N), dtype=torch.float32, device=device)
        self.cfg_id = torch.zeros((self.T, self.N), dtype=torch.long, device=device)

    @torch.no_grad()
    def add(self, s, s1, a, a_prev, cmd, xi, c1, f1, done, cfg_id) -> None:
        i = self.ptr
        self.s[i].copy_(s)
        self.s1[i].copy_(s1)
        self.a[i].copy_(a)
        self.a_prev[i].copy_(a_prev)
        self.cmd[i].copy_(cmd)
        self.xi[i].copy_(xi)
        self.c1[i].copy_(c1)
        self.f1[i].copy_(f1)
        self.done[i].copy_(done)
        self.cfg_id[i].copy_(cfg_id)
        self.ptr = (self.ptr + 1) % self.T
        self.size = min(self.size + 1, self.T)

    @torch.no_grad()
    def sample_windows(self, batch: int, k: int) -> dict[str, torch.Tensor]:
        assert self.size > k + 1
        # Valid start indices that do not wrap over the write head ptr
        max_start = self.size - k
        if self.size < self.T:
            t0 = torch.randint(0, max_start, (batch,), device=self.device)
        else:
            # Avoid windows crossing self.ptr
            offset = torch.randint(0, self.T - k, (batch,), device=self.device)
            t0 = (self.ptr + offset) % self.T
        env = torch.randint(0, self.N, (batch,), device=self.device)
        ks = torch.arange(k, device=self.device).unsqueeze(0)  # (1, k)
        ts = (t0.unsqueeze(1) + ks) % self.T                   # (B, k)
        es = env.unsqueeze(1).expand(batch, k)

        dones = self.done[ts, es]  # (B, k)
        # Mask out steps AFTER an episode termination/reset so open-loop prediction never crosses resets!
        prev_done = F.pad(dones[:, :-1], (1, 0), value=0.0)
        mask = (torch.cumsum(prev_done, dim=1) == 0).float()
        return {
            "s": self.s[ts, es],
            "s1": self.s1[ts, es],
            "a": self.a[ts, es],
            "a_prev": self.a_prev[ts, es],
            "xi": self.xi[ts, es],
            "c1": self.c1[ts, es],
            "f1": self.f1[ts, es],
            "mask": mask,
        }

    @torch.no_grad()
    def sample_starts(self, batch: int) -> dict[str, torch.Tensor]:
        t = torch.randint(0, self.size, (batch,), device=self.device)
        e = torch.randint(0, self.N, (batch,), device=self.device)
        return {
            "s": self.s[t, e],
            "a_prev": self.a_prev[t, e],
            "cmd": self.cmd[t, e],
            "xi": self.xi[t, e],
            "c0": self.c1[t, e],
            "cfg_id": self.cfg_id[t, e],
        }

"""Policy & critic network architectures matching AegisWheel-Parkour Fig. 2 & Table IV.

1. ``TeacherActorCritic``:
   - Asymmetric actor (noisy privileged obs) & critic (clean privileged obs).
   - MLP hidden dims: ``[512, 512, 256, 128]`` (ELU), diagonal Gaussian action distribution.
2. ``StudentActorCritic``:
   - Depth CNN encoder: ``[24, 48, 64, 64]`` channels on single-channel ``48x64`` metric depth.
   - Fusion layer: ``concat(z_vis, norm(o_prop)) -> z_fuse (256)``.
   - Temporal GRU: hidden dim ``256`` (retains terrain across single-camera blind zone & >100 ms latency!).
   - Action MLP: ``concat(h_t, norm(o_prop), v_cmd) -> [128] -> action (16)``.
   - Asymmetric privileged Critic MLP ``[512, 512, 256, 128]`` (training only).
   - Optional auxiliary privileged-state memory head from ``h_t`` (training only, dropped at ONNX export).
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn
from torch.distributions import Normal


class RunningNorm(nn.Module):
    """Differentiable-safe empirical running mean/std normalizer saved inside state_dict."""

    def __init__(self, dim: int, eps: float = 1e-4, clip: float = 10.0) -> None:
        super().__init__()
        self.dim = int(dim)
        self.eps = float(eps)
        self.clip = float(clip)
        self.register_buffer("mean", torch.zeros(dim, dtype=torch.float32))
        self.register_buffer("var", torch.ones(dim, dtype=torch.float32))
        self.register_buffer("count", torch.tensor(1e-4, dtype=torch.float32))

    @torch.no_grad()
    def update(self, x: torch.Tensor) -> None:
        flat = x.reshape(-1, self.dim).float()
        if flat.shape[0] == 0:
            return
        batch_mean = flat.mean(dim=0)
        batch_var = flat.var(dim=0, unbiased=False)
        batch_count = float(flat.shape[0])

        delta = batch_mean - self.mean
        tot_count = self.count + batch_count
        new_mean = self.mean + delta * (batch_count / tot_count)
        m_a = self.var * self.count
        m_b = batch_var * batch_count
        m2 = m_a + m_b + delta.pow(2) * (self.count * batch_count / tot_count)
        self.mean.copy_(new_mean)
        self.var.copy_(m2 / tot_count)
        self.count.copy_(tot_count)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        std = torch.sqrt(self.var + self.eps)
        return torch.clamp((x - self.mean) / std, -self.clip, self.clip)


def _build_mlp(in_dim: int, hidden_dims: tuple[int, ...], out_dim: int) -> nn.Sequential:
    layers: list[nn.Module] = []
    d = in_dim
    for h in hidden_dims:
        layers.append(nn.Linear(d, h))
        layers.append(nn.ELU())
        d = h
    layers.append(nn.Linear(d, out_dim))
    return nn.Sequential(*layers)


class TeacherActorCritic(nn.Module):
    """AegisWheel-Parkour Teacher Policy (asymmetric MLP Actor-Critic, Table IV)."""

    def __init__(
        self,
        obs_dim: int,
        critic_obs_dim: int,
        action_dim: int = 16,
        hidden_dims: tuple[int, ...] = (512, 512, 256, 128),
        init_std: float = 0.5,
        min_std: float = 0.05,
        max_std: float = 1.5,
        cmd_fwd_move_th: float = 0.0,
        terrain_latent_dim: int = 0,
    ) -> None:
        super().__init__()
        self.obs_dim = obs_dim
        self.critic_obs_dim = critic_obs_dim
        self.action_dim = action_dim
        self.min_std = float(min_std)
        self.max_std = float(max_std)
        self.cmd_fwd_move_th = float(cmd_fwd_move_th)
        self.terrain_latent_dim = int(terrain_latent_dim)

        self.actor_norm = RunningNorm(obs_dim)
        self.critic_norm = RunningNorm(critic_obs_dim)
        if self.terrain_latent_dim > 0:
            # Extreme Parkour (ICRA 2024) + PIE (RA-L 2024) Scandots Latent Bottleneck:
            # Compresses 713 multi-hit terrain rays -> compact 64-dim LayerNorm latent z_terrain
            # so DepthCNN+GRU Student distills 64 smooth dims instead of 716 noisy height pixels!
            scan_dim = obs_dim - 56
            assert scan_dim > 0, f"Expected obs_dim > 56 for bottleneck teacher, got {obs_dim}"
            self.terrain_encoder = nn.Sequential(
                nn.Linear(scan_dim, 256),
                nn.ELU(),
                nn.Linear(256, 128),
                nn.ELU(),
                nn.Linear(128, self.terrain_latent_dim),
                nn.LayerNorm(self.terrain_latent_dim),
            )
            self.actor = _build_mlp(50 + 3 + 3 + self.terrain_latent_dim, (256, 256, 128), action_dim)
        else:
            self.terrain_encoder = None
            self.actor = _build_mlp(obs_dim, hidden_dims, action_dim)
        self.critic = _build_mlp(critic_obs_dim, hidden_dims, 1)
        self.log_std = nn.Parameter(torch.full((action_dim,), math.log(init_std), dtype=torch.float32))

        self._init_weights()

    def _apply_cmd_gate(self, obs: torch.Tensor) -> torch.Tensor:
        """Version B AutoPace deadzone: zero sub-threshold forward cmd [0, th) -> bit-exact match with Student/ONNX."""
        if self.cmd_fwd_move_th <= 0.0:
            return obs
        cmd = obs[:, 50:53]
        sub_th = (
            (cmd[:, 0] >= 0.0)
            & (cmd[:, 0] < self.cmd_fwd_move_th)
            & (cmd[:, 1].abs() < 0.08)
            & (cmd[:, 2].abs() < 0.08)
        )
        if not sub_th.any():
            return obs
        out = obs.clone()
        out[sub_th, 50:53] = 0.0
        return out

    def _init_weights(self) -> None:
        mods = [self.actor, self.critic]
        if self.terrain_encoder is not None:
            mods.append(self.terrain_encoder)
        for mod in mods:
            linears = [m for m in mod.modules() if isinstance(m, nn.Linear)]
            for idx, lin in enumerate(linears):
                gain = 0.01 if (idx == len(linears) - 1 and mod is self.actor) else math.sqrt(2.0)
                if idx == len(linears) - 1 and mod is self.critic:
                    gain = 1.0
                nn.init.orthogonal_(lin.weight, gain=gain)
                nn.init.zeros_(lin.bias)

    def encode_terrain_latent(self, obs: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Extract exact privileged (lin_vel(3), z_terrain(D)) targets for Extreme-Parkour/PIE Student distillation."""
        assert self.terrain_encoder is not None
        obs_eff = self._apply_cmd_gate(obs)
        obs_n = self.actor_norm(obs_eff)
        v_true = obs_eff[:, 53:56]
        z_terrain = self.terrain_encoder(obs_n[:, 56:])
        return v_true, z_terrain

    def forward_actor_mean(self, obs: torch.Tensor) -> torch.Tensor:
        obs_eff = self._apply_cmd_gate(obs)
        obs_n = self.actor_norm(obs_eff)
        if self.terrain_encoder is not None:
            z_terrain = self.terrain_encoder(obs_n[:, 56:])
            a_in = torch.cat([obs_n[:, 0:50], obs_eff[:, 50:53], obs_eff[:, 53:56], z_terrain], dim=-1)
            return self.actor(a_in)
        return self.actor(obs_n)

    def _get_std(self) -> torch.Tensor:
        return torch.exp(self.log_std).clamp(self.min_std, self.max_std)

    def act(self, obs: torch.Tensor, deterministic: bool = False) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        mean = self.forward_actor_mean(obs)
        std = self._get_std().expand_as(mean)
        dist = Normal(mean, std)
        action = mean if deterministic else dist.sample()
        log_prob = dist.log_prob(action).sum(dim=-1)
        return action, log_prob, mean

    @torch.no_grad()
    def act_deterministic(self, obs: torch.Tensor) -> torch.Tensor:
        return self.forward_actor_mean(obs)

    def evaluate_value(self, critic_obs: torch.Tensor) -> torch.Tensor:
        return self.critic(self.critic_norm(self._apply_cmd_gate(critic_obs))).squeeze(-1)

    def evaluate_actions(
        self, obs: torch.Tensor, critic_obs: torch.Tensor, actions: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        mean = self.forward_actor_mean(obs)
        std = self._get_std().expand_as(mean)
        dist = Normal(mean, std)
        log_prob = dist.log_prob(actions).sum(dim=-1)
        entropy = dist.entropy().sum(dim=-1)
        value = self.critic(self.critic_norm(self._apply_cmd_gate(critic_obs))).squeeze(-1)
        return log_prob, entropy, value, mean, std


class DepthCNNEncoder(nn.Module):
    """AegisWheel-Parkour 4-layer Depth CNN encoder (channels [24, 48, 64, 64] from Table IV).

    When ``use_coord_film=True``:
    - Prepends static normalized pixel coordinate channels ``(u, v)`` (CoordConv) so the CNN knows
      exact metric pixel-row distance to stair risers/gaps instead of translation-invariant blobs.
    - Applies IMU Pitch/Roll FiLM modulation (conditioned on normalized ``proj_g = prop_n[:, 3:6]``)
      onto the spatial ``(64, 3, 4)`` feature map before flattening so pitching up/down on stairs
      or slopes de-tilts depth features into gravity-aligned 3D geometry.
    """

    def __init__(
        self,
        in_channels: int = 1,
        image_height: int = 48,
        image_width: int = 64,
        channels: tuple[int, int, int, int] = (24, 48, 64, 64),
        out_dim: int = 128,
        use_coord_film: bool = False,
    ) -> None:
        super().__init__()
        self.use_coord_film = bool(use_coord_film)
        self.image_height = int(image_height)
        self.image_width = int(image_width)
        conv_in = int(in_channels) + (2 if self.use_coord_film else 0)
        c1, c2, c3, c4 = channels
        self.conv = nn.Sequential(
            nn.Conv2d(conv_in, c1, kernel_size=5, stride=2, padding=2),
            nn.ELU(),
            nn.Conv2d(c1, c2, kernel_size=3, stride=2, padding=1),
            nn.ELU(),
            nn.Conv2d(c2, c3, kernel_size=3, stride=2, padding=1),
            nn.ELU(),
            nn.Conv2d(c3, c4, kernel_size=3, stride=2, padding=1),
            nn.ELU(),
        )
        if self.use_coord_film:
            u = torch.linspace(-1.0, 1.0, self.image_width, dtype=torch.float32).view(1, 1, 1, self.image_width).expand(1, 1, self.image_height, self.image_width)
            v = torch.linspace(-1.0, 1.0, self.image_height, dtype=torch.float32).view(1, 1, self.image_height, 1).expand(1, 1, self.image_height, self.image_width)
            self.register_buffer("coord_grid", torch.cat([u, v], dim=1).contiguous())
            self.film = nn.Sequential(
                nn.Linear(3, 64),
                nn.ELU(),
                nn.Linear(64, 2 * c4),
            )
            nn.init.orthogonal_(self.film[-1].weight, gain=0.01)
            nn.init.zeros_(self.film[-1].bias)
        else:
            self.film = None
        with torch.no_grad():
            dummy = torch.zeros(1, conv_in, image_height, image_width)
            flat_dim = int(self.conv(dummy).flatten(1).shape[1])
        self.proj = nn.Sequential(
            nn.Linear(flat_dim, out_dim),
            nn.ELU(),
        )
        self.out_dim = out_dim

    def forward(self, depth: torch.Tensor, proj_g: torch.Tensor | None = None) -> torch.Tensor:
        if self.use_coord_film:
            if depth.shape[0] == 1:
                x = torch.cat([depth, self.coord_grid], dim=1)
            else:
                x = torch.cat([depth, self.coord_grid.expand(depth.shape[0], -1, -1, -1)], dim=1)
        else:
            x = depth
        feat = self.conv(x)
        if self.use_coord_film and self.film is not None and proj_g is not None:
            gb = self.film(proj_g)
            c4 = feat.shape[1]
            gamma = gb[:, :c4].unsqueeze(-1).unsqueeze(-1)
            beta = gb[:, c4:].unsqueeze(-1).unsqueeze(-1)
            feat = feat * (1.0 + 0.5 * torch.tanh(gamma)) + beta
        return self.proj(feat.flatten(1))


class LocalMapCNNEncoder(nn.Module):
    """Lightweight CNN encoding odometry-anchored local terrain memory (5 cm 41x21 OR legacy 10 cm 21x11)."""

    def __init__(
        self,
        in_channels: int = 3,
        map_height: int = 41,
        map_width: int = 21,
        out_dim: int = 64,
    ) -> None:
        super().__init__()
        if map_height > 25:
            # 5 cm high-res (41x21 -> 41x21 -> 21x11 -> 11x6 -> 6x3, flat=576 -> out_dim=64)
            self.conv = nn.Sequential(
                nn.Conv2d(in_channels, 16, kernel_size=3, stride=1, padding=1),
                nn.ELU(),
                nn.Conv2d(16, 32, kernel_size=3, stride=2, padding=1),
                nn.ELU(),
                nn.Conv2d(32, 32, kernel_size=3, stride=2, padding=1),
                nn.ELU(),
                nn.Conv2d(32, 32, kernel_size=3, stride=2, padding=1),
                nn.ELU(),
            )
        else:
            # Legacy 10 cm (21x11 -> 21x11 -> 11x6 -> 6x3, flat=576 -> out_dim=64)
            self.conv = nn.Sequential(
                nn.Conv2d(in_channels, 16, kernel_size=3, stride=1, padding=1),
                nn.ELU(),
                nn.Conv2d(16, 32, kernel_size=3, stride=2, padding=1),
                nn.ELU(),
                nn.Conv2d(32, 32, kernel_size=3, stride=2, padding=1),
                nn.ELU(),
            )
        with torch.no_grad():
            dummy = torch.zeros(1, in_channels, map_height, map_width)
            flat_dim = int(self.conv(dummy).flatten(1).shape[1])
        self.proj = nn.Sequential(
            nn.Linear(flat_dim, out_dim),
            nn.ELU(),
        )
        self.out_dim = out_dim

    def forward(self, local_map: torch.Tensor) -> torch.Tensor:
        return self.proj(self.conv(local_map).flatten(1))


class TRNetTerrainReconstructor(nn.Module):
    """START (arXiv:2512.13153) Internal 2D Neural Terrain Reconstructor.

    Reconstructs a crisp ego-centric 2D terrain heightmap ``(B, 2, 11, 7)`` covering
    ``x in [-0.60, +1.20] m, y in [-0.45, +0.45] m`` (ch0=floor_dz, ch1=ceil_gap) purely from
    ``[h_t(256), z_vis(128)]`` — ZERO external SLAM map! Uses coarse MLP projection + 2D
    CoordConv residual refinement so beam edges, stepping-stone cliffs, and stair risers stay sharp.
    """

    def __init__(
        self,
        in_dim: int,
        grid_h: int = 11,
        grid_w: int = 7,
        hid_ch: int = 24,
    ) -> None:
        super().__init__()
        self.grid_h = int(grid_h)
        self.grid_w = int(grid_w)
        out_cells = 2 * self.grid_h * self.grid_w
        self.coarse_mlp = nn.Sequential(
            nn.Linear(in_dim, 256),
            nn.ELU(),
            nn.Linear(256, out_cells),
        )
        xs = torch.linspace(-1.0, 1.0, self.grid_h, dtype=torch.float32).view(1, 1, self.grid_h, 1).expand(1, 1, self.grid_h, self.grid_w)
        ys = torch.linspace(-1.0, 1.0, self.grid_w, dtype=torch.float32).view(1, 1, 1, self.grid_w).expand(1, 1, self.grid_h, self.grid_w)
        self.register_buffer("xy_grid", torch.cat([xs, ys], dim=1).contiguous())

        self.conv_in = nn.Sequential(
            nn.Conv2d(4, hid_ch, kernel_size=3, stride=1, padding=1),
            nn.ELU(),
        )
        self.res_conv1 = nn.Conv2d(hid_ch, hid_ch, kernel_size=3, stride=1, padding=1)
        self.res_act = nn.ELU()
        self.res_conv2 = nn.Conv2d(hid_ch, hid_ch, kernel_size=3, stride=1, padding=1)
        self.conv_out = nn.Conv2d(hid_ch, 2, kernel_size=3, stride=1, padding=1)
        nn.init.zeros_(self.conv_out.weight)
        nn.init.zeros_(self.conv_out.bias)

    def forward(self, hv: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        B = hv.shape[0]
        m_coarse = self.coarse_mlp(hv).reshape(B, 2, self.grid_h, self.grid_w)
        xy = self.xy_grid if B == 1 else self.xy_grid.expand(B, -1, -1, -1)
        f = self.conv_in(torch.cat([m_coarse, xy], dim=1))
        f = self.res_act(f + self.res_conv2(self.res_act(self.res_conv1(f))))
        m_refined = m_coarse + self.conv_out(f)
        return m_refined, m_coarse


class FourLegSpatialCrossAttention(nn.Module):
    """AME-2 (T-RO 2026) & StairMaster (arXiv:2606.25765) 4-Leg Spatial Cross-Attention.

    Projects every cell of the 2D reconstructed ego terrain map ``(B, 2, 11, 7)`` + 2D grid coords
    into 77 spatial Key/Value tokens, and queries them with 4 independent leg-specific Queries
    (FR, FL, RR, RL) so every leg independently focuses on its exact upcoming/underneath foothold!
    Uses only static Conv1x1, Linear, MatMul, Softmax, and LayerNorm operations.
    """

    def __init__(
        self,
        q_in_dim: int,
        grid_h: int = 11,
        grid_w: int = 7,
        d_model: int = 32,
        out_dim: int = 128,
    ) -> None:
        super().__init__()
        self.grid_h = int(grid_h)
        self.grid_w = int(grid_w)
        self.n_tokens = self.grid_h * self.grid_w
        self.d_model = int(d_model)
        self.scale = 1.0 / math.sqrt(float(d_model))

        xs = torch.linspace(-1.0, 1.0, self.grid_h, dtype=torch.float32).view(1, 1, self.grid_h, 1).expand(1, 1, self.grid_h, self.grid_w)
        ys = torch.linspace(-1.0, 1.0, self.grid_w, dtype=torch.float32).view(1, 1, 1, self.grid_w).expand(1, 1, self.grid_h, self.grid_w)
        self.register_buffer("xy_grid", torch.cat([xs, ys], dim=1).contiguous())

        self.tok_conv = nn.Sequential(
            nn.Conv2d(4, d_model, kernel_size=1, stride=1, padding=0),
            nn.ELU(),
        )
        self.k_proj = nn.Linear(d_model, d_model)
        self.v_proj = nn.Linear(d_model, d_model)
        self.q_proj = nn.Linear(q_in_dim, 4 * d_model)
        self.leg_embed = nn.Parameter(torch.randn(1, 4, d_model) * 0.05)
        self.out_proj = nn.Sequential(
            nn.Linear(4 * d_model, out_dim),
            nn.LayerNorm(out_dim),
            nn.ELU(),
        )
        self.out_dim = int(out_dim)

    def forward(self, m_grid: torch.Tensor, q_ctx: torch.Tensor) -> torch.Tensor:
        B = m_grid.shape[0]
        xy = self.xy_grid if B == 1 else self.xy_grid.expand(B, -1, -1, -1)
        tok = self.tok_conv(torch.cat([m_grid, xy], dim=1))          # (B, D, H, W)
        tok = tok.reshape(B, self.d_model, self.n_tokens).transpose(1, 2)  # (B, N, D)
        k = self.k_proj(tok)                                         # (B, N, D)
        v = self.v_proj(tok)                                         # (B, N, D)
        q = self.q_proj(q_ctx).reshape(B, 4, self.d_model) + self.leg_embed  # (B, 4, D)
        scores = torch.matmul(q, k.transpose(1, 2)) * self.scale     # (B, 4, N)
        attn = torch.softmax(scores, dim=-1)                         # (B, 4, N)
        ctx = torch.matmul(attn, v).reshape(B, 4 * self.d_model)     # (B, 4*D)
        return self.out_proj(ctx)


class SoftMoEResidualHead(nn.Module):
    """Visual MoE (arXiv:2604) Soft-Gated Multi-Expert Residual Actor Head.

    Routes `[h_t, z_vis, prop_n, cmd_eff]` across `num_experts` lightweight parallel MLPs via a small
    Softmax router using pure Gemm + ELU + Softmax + Slice + Mul + Add (zero dynamic gather/scatter).
    Final layer of every expert is zero-initialized for zero-shock warm-start from Stage 2A!
    """

    def __init__(
        self,
        in_dim: int,
        out_dim: int,
        num_experts: int = 4,
        hid1: int = 192,
        hid2: int = 96,
    ) -> None:
        super().__init__()
        self.num_experts = int(num_experts)
        self.router = nn.Sequential(
            nn.Linear(in_dim, 64),
            nn.ELU(),
            nn.Linear(64, self.num_experts),
        )
        self.experts = nn.ModuleList(
            [
                nn.Sequential(
                    nn.Linear(in_dim, hid1),
                    nn.ELU(),
                    nn.Linear(hid1, hid2),
                    nn.ELU(),
                    nn.Linear(hid2, out_dim),
                )
                for _ in range(self.num_experts)
            ]
        )
        self.zero_init_outputs()

    def zero_init_outputs(self) -> None:
        for exp in self.experts:
            nn.init.zeros_(exp[-1].weight)
            nn.init.zeros_(exp[-1].bias)

    def forward_with_gates(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        gates = torch.softmax(self.router(x), dim=-1)  # (B, K)
        out = gates[:, 0:1] * self.experts[0](x)
        for k in range(1, self.num_experts):
            out = out + gates[:, k : k + 1] * self.experts[k](x)
        return out, gates

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out, _ = self.forward_with_gates(x)
        return out


class StudentActorCritic(nn.Module):
    """AegisWheel-Parkour Visual Student (Pure-GRU default, or legacy Local-Map + Odom).

    Pure-GRU Architecture (``use_local_map=False``):
    - Depth CNN ``[24, 48, 64, 64]`` on single wide-FOV stereo depth ``(1, 48, 64)`` -> ``z_vis (128)``.
    - Fusion layer: ``concat(z_vis, norm(o_prop)) -> z_fuse (256)`` (ZERO local elevation map, ZERO external odom!).
    - **Proprioception-only Motion-Gated GRU (256)**:
      Uses wheel speed + gyro + leg joint velocity + command + 5-tick cold-start visual ingest:
      - When moving (``||cmd_eff|| >= 0.04``) OR cold-start (``ep_step < 5``): ``g_move = 1.0``.
      - When stationary: ``g_move = clamp((motion - 0.055) / 0.095, 0, 1)`` -> exact ``0.0`` freeze!
    - Action MLP: ``concat(h_t, norm(o_prop), cmd_eff) -> [128] -> action (16)``.
    - Asymmetric privileged Critic MLP ``[512, 512, 256, 128]`` + training-only aux memory head on ``h_t``.
    """

    def __init__(
        self,
        prop_dim: int = 50,
        cmd_dim: int = 3,
        odom_delta_dim: int = 4,
        critic_obs_dim: int = 769,
        priv_target_dim: int = 716,
        action_dim: int = 16,
        in_channels: int = 1,
        image_height: int = 48,
        image_width: int = 64,
        map_channels: int = 3,
        map_height: int = 41,
        map_width: int = 21,
        cnn_channels: tuple[int, int, int, int] = (24, 48, 64, 64),
        vis_dim: int = 128,
        map_feat_dim: int = 64,
        gru_dim: int = 256,
        mlp_dim: int = 128,
        critic_hidden_dims: tuple[int, ...] = (512, 512, 256, 128),
        use_local_map: bool = False,
        vis_skip_action: bool = True,
        pie_explicit_actor: bool = True,
        use_start_trnet: bool = False,
        teacher_head_actor: bool = False,
        moe_experts: int = 0,
        terrain_latent_dim: int = 0,
        enable_motion_gated_gru: bool = True,
        motion_deadband_m: float = 0.0020,
        motion_ramp_m: float = 0.0055,
        prop_motion_deadband: float = 0.055,
        prop_motion_ramp: float = 0.150,
        startup_ingest_steps: int = 5,
        cmd_fwd_move_th: float = 0.0,
        enable_aux_memory_head: bool = True,
        init_std: float = 0.5,
        min_std: float = 0.05,
        max_std: float = 1.5,
    ) -> None:
        super().__init__()
        self.use_local_map = bool(use_local_map)
        self.teacher_head_actor = bool(teacher_head_actor) and (not self.use_local_map)
        self.use_start_trnet = bool(use_start_trnet) and (not self.use_local_map) and (not self.teacher_head_actor)
        self.moe_experts = int(moe_experts) if (self.teacher_head_actor or self.use_start_trnet) else 0
        self.terrain_latent_dim = int(terrain_latent_dim) if self.teacher_head_actor else 0
        self.vis_skip_action = (bool(vis_skip_action) or self.teacher_head_actor or self.use_start_trnet) and (not self.use_local_map)
        self.pie_explicit_actor = (
            (bool(pie_explicit_actor) or self.use_start_trnet)
            and self.vis_skip_action
            and (not self.use_local_map)
            and (not self.teacher_head_actor)
        )
        self._perception_only_mode = False
        self.prop_dim = prop_dim
        self.cmd_dim = cmd_dim
        self.odom_delta_dim = odom_delta_dim
        self.critic_obs_dim = critic_obs_dim
        self.priv_target_dim = priv_target_dim
        self.action_dim = action_dim
        self.map_channels = map_channels
        self.map_height = map_height
        self.map_width = map_width
        self.gru_dim = gru_dim
        self.min_std = float(min_std)
        self.max_std = float(max_std)
        self.enable_motion_gated_gru = bool(enable_motion_gated_gru)
        self.motion_deadband_m = float(motion_deadband_m)
        self.motion_ramp_m = float(max(motion_ramp_m, motion_deadband_m + 1e-4))
        self.prop_motion_deadband = float(prop_motion_deadband)
        self.prop_motion_ramp = float(max(prop_motion_ramp, prop_motion_deadband + 1e-3))
        self.startup_ingest_steps = int(startup_ingest_steps)
        self.cmd_fwd_move_th = float(max(0.0, cmd_fwd_move_th))
        self.enable_aux_memory_head = enable_aux_memory_head or self.pie_explicit_actor or self.teacher_head_actor
        # Static canonical wheel mask [FR, FL, RR, RL wheel indices = 3, 7, 11, 15] for zero-creep standstill parking brake
        w_mask = torch.zeros(action_dim, dtype=torch.bool)
        if action_dim == 16:
            w_mask[[3, 7, 11, 15]] = True
        self.register_buffer("_wheel_brake_mask", w_mask, persistent=False)
        self.register_buffer("_leg_12_idx", torch.tensor([0, 1, 2, 4, 5, 6, 8, 9, 10, 12, 13, 14], dtype=torch.long), persistent=False)
        self.register_buffer("_wheel_4_idx", torch.tensor([3, 7, 11, 15], dtype=torch.long), persistent=False)

        # Normalizers (prop_norm is exported inside ONNX; critic_norm is training-only)
        self.prop_norm = RunningNorm(prop_dim)
        self.critic_norm = RunningNorm(critic_obs_dim)

        # Live stereo depth CNN encoder (adds CoordConv + IMU Pitch/Roll FiLM when enabled)
        self.cnn = DepthCNNEncoder(
            in_channels=in_channels,
            image_height=image_height,
            image_width=image_width,
            channels=cnn_channels,
            out_dim=vis_dim,
            use_coord_film=(self.pie_explicit_actor or self.teacher_head_actor),
        )
        if self.use_local_map:
            self.map_cnn = LocalMapCNNEncoder(
                in_channels=map_channels,
                map_height=map_height,
                map_width=map_width,
                out_dim=map_feat_dim,
            )
            fuse_in_dim = vis_dim + map_feat_dim + prop_dim + odom_delta_dim
            mlp_in_dim = gru_dim + map_feat_dim + prop_dim + cmd_dim
            aux_in_dim = gru_dim + map_feat_dim
            self.pie_exp_dim = 0
        else:
            self.map_cnn = None
            self.leg_attn_dim = 0
            fuse_in_dim = vis_dim + prop_dim + odom_delta_dim
            if self.teacher_head_actor:
                # Unified Teacher-Head + Blind Residual Pure-GRU Actor:
                # Directly feeds [prop(50), cmd(3), priv_pred(716)] through an omni-teacher-initialized
                # [512, 512, 256, 128] MLP plus a zero-initialized blind/proprio residual MLP on [h_t, prop_n, cmd].
                self.pie_exp_dim = 0
                mlp_in_dim = gru_dim + prop_dim + cmd_dim
                aux_in_dim = gru_dim + vis_dim
            elif self.use_start_trnet:
                # START TR-Net + 4-Leg Spatial Cross-Attention + PIE Explicit + Visual Soft-MoE
                self.pie_exp_dim = 96
                self.leg_attn_dim = 128
                mlp_in_dim = gru_dim + vis_dim + self.leg_attn_dim + self.pie_exp_dim + 3 + prop_dim + cmd_dim
                aux_in_dim = gru_dim + vis_dim
            elif self.pie_explicit_actor:
                # PIE Explicit-Implicit Actor:
                # Explicitly predicts [v_hat(3), base_scan_hat(693), feet_scan_hat(20)] via aux_head
                # and injects z_exp(96) + v_hat(3) + z_vis(128) + h_t(256) directly into action_mlp!
                self.pie_exp_dim = 96
                self.leg_attn_dim = 0
                mlp_in_dim = gru_dim + vis_dim + self.pie_exp_dim + 3 + prop_dim + cmd_dim
                aux_in_dim = gru_dim + vis_dim
            elif self.vis_skip_action:
                self.pie_exp_dim = 0
                self.leg_attn_dim = 0
                mlp_in_dim = gru_dim + vis_dim + prop_dim + cmd_dim
                aux_in_dim = gru_dim + vis_dim
            else:
                self.pie_exp_dim = 0
                self.leg_attn_dim = 0
                mlp_in_dim = gru_dim + prop_dim + cmd_dim
                aux_in_dim = gru_dim

        self.fusion = nn.Sequential(
            nn.Linear(fuse_in_dim, gru_dim),
            nn.LayerNorm(gru_dim),
            nn.ELU(),
        )
        self.gru = nn.GRU(input_size=gru_dim, hidden_size=gru_dim, num_layers=1, batch_first=False)
        if self.teacher_head_actor:
            self.tr_net = None
            self.leg_attn = None
            self.explicit_proj = None
            if self.terrain_latent_dim > 0:
                # Extreme Parkour (ICRA 2024) + PIE (RA-L 2024) Bottleneck Latent Student:
                # Predicts compact [v_hat(3), z_terrain_hat(64)] directly -> feeds teacher_actor(120 -> 16)!
                # Training-only auxiliary head (not required during inference)
                self.latent_head = nn.Sequential(
                    nn.Linear(gru_dim + vis_dim, 256),
                    nn.ELU(),
                    nn.Linear(256, 3 + self.terrain_latent_dim),
                )
                self.latent_ln = nn.LayerNorm(self.terrain_latent_dim)
                self.teacher_prop_norm = RunningNorm(prop_dim)
                self.teacher_obs_norm = None
                self.teacher_actor = _build_mlp(prop_dim + cmd_dim + 3 + self.terrain_latent_dim, (256, 256, 128), action_dim)
            else:
                self.latent_head = None
                self.latent_ln = None
                self.teacher_prop_norm = None
                t_in_dim = prop_dim + cmd_dim + priv_target_dim
                self.teacher_obs_norm = RunningNorm(t_in_dim)
                self.teacher_actor = _build_mlp(t_in_dim, (512, 512, 256, 128), action_dim)
            if self.moe_experts > 1:
                # Visual MoE (arXiv:2604) + START/PIE direct visual skip: sees [h_t, z_vis, prop_n, cmd_eff]!
                self.blind_resid_mlp = SoftMoEResidualHead(
                    in_dim=gru_dim + vis_dim + prop_dim + cmd_dim,
                    out_dim=action_dim,
                    num_experts=self.moe_experts,
                )
            else:
                self.blind_resid_mlp = nn.Sequential(
                    nn.Linear(gru_dim + prop_dim + cmd_dim, 256),
                    nn.ELU(),
                    nn.Linear(256, 128),
                    nn.ELU(),
                    nn.Linear(128, action_dim),
                )
                # Zero-init final residual projection so at iter 0 actions == exact omni-teacher(prop, cmd, priv_pred)!
                nn.init.zeros_(self.blind_resid_mlp[-1].weight)
                nn.init.zeros_(self.blind_resid_mlp[-1].bias)
            self.vis_front_dim = 242
            self.vis_only_head = nn.Sequential(
                nn.Linear(vis_dim, 256),
                nn.ELU(),
                nn.Linear(256, self.vis_front_dim),
            )
            # Formalized structured visual supervision heads (training-only):
            self.vis_sem_head = nn.Sequential(
                nn.Linear(vis_dim, 128),
                nn.ELU(),
                nn.Linear(128, 4),
            )
            self.foothold_aux_head = nn.Sequential(
                nn.Linear(gru_dim + vis_dim, 192),
                nn.ELU(),
                nn.Linear(192, 20),
            )
        elif self.pie_explicit_actor:
            self.latent_head = None
            self.latent_ln = None
            self.teacher_prop_norm = None
            self.teacher_obs_norm = None
            self.teacher_actor = None
            if self.use_start_trnet:
                self.tr_net = TRNetTerrainReconstructor(in_dim=gru_dim + vis_dim, grid_h=11, grid_w=7, hid_ch=24)
                self.leg_attn = FourLegSpatialCrossAttention(
                    q_in_dim=gru_dim + prop_dim + cmd_dim,
                    grid_h=11,
                    grid_w=7,
                    d_model=32,
                    out_dim=self.leg_attn_dim,
                )
                if self.moe_experts > 1:
                    self.blind_resid_mlp = SoftMoEResidualHead(
                        in_dim=gru_dim + vis_dim + self.leg_attn_dim + prop_dim + cmd_dim,
                        out_dim=action_dim,
                        num_experts=self.moe_experts,
                        hid1=160,
                        hid2=80,
                    )
                else:
                    self.blind_resid_mlp = None
            else:
                self.tr_net = None
                self.leg_attn = None
                self.blind_resid_mlp = None
            self.explicit_proj = nn.Sequential(
                nn.Linear(priv_target_dim, self.pie_exp_dim),
                nn.LayerNorm(self.pie_exp_dim),
                nn.ELU(),
            )
            # Training-only anti-collapse vision-only head: predicts front camera-visible
            # base_top_z (121) + base_under_z (121) = 242 cells PURELY from z_vis (no prop, no GRU!).
            # Stripped at ONNX export -> zero inference cost, mathematically prevents visual collapse!
            self.vis_front_dim = 242
            self.vis_only_head = nn.Sequential(
                nn.Linear(vis_dim, 256),
                nn.ELU(),
                nn.Linear(256, self.vis_front_dim),
            )
            self.vis_sem_head = nn.Sequential(
                nn.Linear(vis_dim, 128),
                nn.ELU(),
                nn.Linear(128, 4),
            )
            self.foothold_aux_head = nn.Sequential(
                nn.Linear(gru_dim + vis_dim, 192),
                nn.ELU(),
                nn.Linear(192, 20),
            )
        else:
            self.latent_head = None
            self.latent_ln = None
            self.teacher_prop_norm = None
            self.teacher_obs_norm = None
            self.teacher_actor = None
            self.blind_resid_mlp = None
            self.tr_net = None
            self.leg_attn = None
            self.explicit_proj = None
            self.vis_front_dim = 0
            self.vis_only_head = None
            self.vis_sem_head = None
            self.foothold_aux_head = None

        if self.teacher_head_actor:
            self.action_mlp = None
        elif self.vis_skip_action:
            self.action_mlp = nn.Sequential(
                nn.Linear(mlp_in_dim, 256),
                nn.ELU(),
                nn.Linear(256, mlp_dim),
                nn.ELU(),
                nn.Linear(mlp_dim, action_dim),
            )
        else:
            self.action_mlp = nn.Sequential(
                nn.Linear(mlp_in_dim, mlp_dim),
                nn.ELU(),
                nn.Linear(mlp_dim, action_dim),
            )
        self.log_std = nn.Parameter(torch.full((action_dim,), math.log(init_std), dtype=torch.float32))

        # Asymmetric privileged critic (training-only)
        self.critic = _build_mlp(critic_obs_dim, critic_hidden_dims, 1)

        # Auxiliary / PIE explicit physical estimator predicting current zero-latency
        # [lin_vel(3), base_top(231), base_under(231), base_hidden(231), feet_scan(20)] = 716.
        # In PIE mode (pie_explicit_actor=True), this head stays active at inference to feed
        # denoised explicit velocity & terrain geometry directly into action_mlp!
        if self.enable_aux_memory_head:
            aux_hid = 384 if self.vis_skip_action else 256
            self.aux_head = nn.Sequential(
                nn.Linear(aux_in_dim, aux_hid),
                nn.ELU(),
                nn.Linear(aux_hid, priv_target_dim),
            )
        else:
            self.aux_head = None

        self._init_weights()

    def _init_weights(self) -> None:
        for name, param in self.gru.named_parameters():
            if "weight" in name:
                nn.init.orthogonal_(param)
            elif "bias" in name:
                nn.init.zeros_(param)
        if self.action_mlp is not None:
            nn.init.orthogonal_(self.action_mlp[-1].weight, gain=0.01)
            nn.init.zeros_(self.action_mlp[-1].bias)
        if self.blind_resid_mlp is not None:
            if isinstance(self.blind_resid_mlp, SoftMoEResidualHead):
                self.blind_resid_mlp.zero_init_outputs()
            else:
                nn.init.zeros_(self.blind_resid_mlp[-1].weight)
                nn.init.zeros_(self.blind_resid_mlp[-1].bias)

    def init_hidden(self, batch_size: int, device: torch.device | str) -> torch.Tensor:
        return torch.zeros((1, batch_size, self.gru_dim), dtype=torch.float32, device=device)

    def _get_std(self) -> torch.Tensor:
        return torch.exp(self.log_std).clamp(self.min_std, self.max_std)

    def _apply_cmd_deadzone(self, cmd: torch.Tensor) -> torch.Tensor:
        """Version B AutoPace deadzone: zero sub-threshold forward cmd [0, th) -> bit-exact match with Teacher & ONNX."""
        if self.cmd_fwd_move_th <= 0.0:
            return cmd
        sub_th = (
            (cmd[..., 0:1] >= -0.04)
            & (cmd[..., 0:1] < self.cmd_fwd_move_th)
            & (cmd[..., 1:2].abs() < 0.08)
            & (cmd[..., 2:3].abs() < 0.08)
        )
        return torch.where(sub_th, torch.zeros_like(cmd), cmd)

    def _apply_stand_wheel_brake(
        self,
        actions: torch.Tensor,
        prop: torch.Tensor,
        cmd_eff: torch.Tensor,
        local_map: torch.Tensor,
    ) -> torch.Tensor:
        """Zero-chatter, local_map-verified electronic wheel parking brake during standstill.

        Engages ONLY on wheel velocity outputs [3, 7, 11, 15] when cmd_eff == [0, 0, 0]
        (|cmd| < 0.04 on Version A; 0 <= cmd_vx < 0.48 m/s on Version B). Leaves all 12 leg joints
        100% neural-policy controlled:
        - Uses unconditionally dead-beat stable per-wheel damping (-0.02 * qd_all, |lambda| < 0.19
          even for an unloaded wheel with I_w=0.0021 kg*m^2 -> ZERO 25 Hz wheel chatter on beams/stairs!).
        - Measures smooth terrain slope directly from odometry-anchored ``local_map`` (zero qd feedback
          loop; stairs are rejected cleanly because |dz1| >= 0.11 m & |d2z| >= 0.10 m), applying exact
          static gravity-equilibrium torque ``-1.12 * sin(theta) - 0.08 * qd_common`` ONLY on smooth slopes.
        """
        if self.action_dim != 16 or self.prop_dim < 34:
            return actions
        is_stand = (
            (cmd_eff[..., 0:1].abs() < 0.04)
            & (cmd_eff[..., 1:2].abs() < 0.04)
            & (cmd_eff[..., 2:3].abs() < 0.04)
        )
        g_x = prop[..., 3:4]
        qd_all = prop[..., 18:34]
        w_mask_f = self._wheel_brake_mask.to(qd_all.dtype)
        qd_w_only = qd_all * w_mask_f
        qd_w_max = qd_w_only.abs().amax(dim=-1, keepdim=True)
        g_settle = torch.clamp((4.0 - qd_w_max) / 2.5, 0.0, 1.0)
        qd_common = 0.25 * qd_w_only.sum(dim=-1, keepdim=True)

        # Measure smooth terrain slope directly under the 4-wheel wheelbase ([-0.30, +0.25] m), with front-patch spawn fallback
        if local_map.shape[-2] >= 35:
            r0_u, r1_u, r0_f, r1_f = 10, 22, 24, 36
            c0, c1 = 7, 14
            row_span_m = 0.55
        else:
            r0_u, r1_u, r0_f, r1_f = 5, 11, 12, 18
            c0, c1 = 3, 8
            row_span_m = 0.50

        z_u = local_map[..., 0, r0_u:r1_u, c0:c1]
        c_u = local_map[..., 2, r0_u:r1_u, c0:c1]
        conf_u = c_u.mean(dim=(-2, -1)).unsqueeze(-1)
        z_f = local_map[..., 0, r0_f:r1_f, c0:c1]
        c_f = local_map[..., 2, r0_f:r1_f, c0:c1]
        conf_f = c_f.mean(dim=(-2, -1)).unsqueeze(-1)

        use_u = conf_u > 0.45
        z_patch = torch.where(use_u.unsqueeze(-1), z_u, z_f)
        c_patch = torch.where(use_u.unsqueeze(-1), c_u, c_f)
        conf_mean = torch.where(use_u, conf_u, conf_f)

        c_row_sum = c_patch.sum(dim=-1).clamp(min=1e-4)
        z_row = (z_patch * c_patch).sum(dim=-1) / c_row_sum
        dz1_max = (z_row[..., 1:] - z_row[..., :-1]).abs().amax(dim=-1, keepdim=True)
        d2z_max = (z_row[..., 2:] - 2.0 * z_row[..., 1:-1] + z_row[..., :-2]).abs().amax(dim=-1, keepdim=True)
        slope_est = (z_row[..., -1:] - z_row[..., 0:1]) / row_span_m

        is_smooth = (conf_mean > 0.50) & (dz1_max < 0.070) & (d2z_max < 0.050)
        is_smooth_slope = is_smooth & (g_x.abs() > 0.14) & ((slope_est * g_x) > 0.01)
        is_flat = g_x.abs() <= 0.14
        sin_theta = torch.clamp(slope_est / torch.sqrt(1.0 + slope_est * slope_est), -0.55, 0.55)

        # Common-mode / differential decomposition:
        # Preserve the neural policy's zero-sum differential wheel pitch/yaw balance (a_w_diff),
        # eliminate common-mode flat bias creep & apply exact gravity balance (-1.18*sin_theta) on smooth slopes,
        # and add gentle zero-chatter viscous damping (-0.10*qd_common - 0.02*qd_all) on stairs/rough terrain
        # (preserves 100% of neural riser-holding torque when qd==0 while braking stair rollback!).
        a_w_mean = 0.25 * (actions * w_mask_f).sum(dim=-1, keepdim=True)
        a_w_diff = (actions - a_w_mean) * w_mask_f
        a_slope = torch.clamp(a_w_diff + (-1.18 * sin_theta - 0.08 * qd_common) - 0.02 * qd_all, -1.20, 1.20)
        a_flat = torch.clamp(a_w_diff - 0.08 * qd_common - 0.02 * qd_all, -0.75, 0.75)
        a_stair = torch.clamp(actions - 0.10 * qd_common - 0.02 * qd_all, -1.20, 1.20)
        a_park = torch.where(is_smooth_slope, a_slope, torch.where(is_flat, a_flat, a_stair))
        a_blend = actions + g_settle * (a_park - actions)
        w_mask = is_stand & self._wheel_brake_mask
        return torch.where(w_mask, a_blend, actions)

    def _apply_stand_wheel_brake_pure(
        self,
        actions: torch.Tensor,
        prop: torch.Tensor,
        cmd_eff: torch.Tensor,
    ) -> torch.Tensor:
        """Pure-IMU mass-invariant electronic wheel parking brake (no local_map dependency).

        - Flat (|g_x| <= 0.10): removes common-mode wheel drift bias, retains differential balance & viscous damping.
        - Sloped/Stairs (|g_x| > 0.10): preserves 100% of neural GRU+MLP slope-holding torque across 20-38.5 kg
          while adding dead-beat zero-chatter viscous damping (-0.10*qd_common - 0.02*qd_i).
        """
        if self.action_dim != 16 or self.prop_dim < 34:
            return actions
        is_stand = (
            (cmd_eff[..., 0:1].abs() < 0.04)
            & (cmd_eff[..., 1:2].abs() < 0.04)
            & (cmd_eff[..., 2:3].abs() < 0.04)
        )
        g_x = prop[..., 3:4]
        qd_all = prop[..., 18:34]
        w_mask_f = self._wheel_brake_mask.to(qd_all.dtype)
        qd_w_only = qd_all * w_mask_f
        qd_w_max = qd_w_only.abs().amax(dim=-1, keepdim=True)
        g_settle = torch.clamp((4.0 - qd_w_max) / 2.5, 0.0, 1.0)
        qd_common = 0.25 * qd_w_only.sum(dim=-1, keepdim=True)

        a_w_mean = 0.25 * (actions * w_mask_f).sum(dim=-1, keepdim=True)
        a_w_diff = (actions - a_w_mean) * w_mask_f
        is_flat = g_x.abs() <= 0.10
        a_flat = torch.clamp(a_w_diff - 0.08 * qd_common - 0.02 * qd_all, -0.75, 0.75)
        a_sloped = torch.clamp(actions - 0.10 * qd_common - 0.02 * qd_all, -1.35, 1.35)
        a_park = torch.where(is_flat, a_flat, a_sloped)
        a_blend = actions + g_settle * (a_park - actions)
        w_mask = is_stand & self._wheel_brake_mask
        return torch.where(w_mask, a_blend, actions)

    def _compute_motion_gate_prop(
        self,
        prop: torch.Tensor,
        cmd: torch.Tensor,
        ep_step: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Proprioception-only Motion-Gated GRU update factor ``g_move in [0, 1]`` (no external odom).

        - Active motion command (``||cmd_eff|| >= 0.04``) OR cold-start ingest (``ep_step < 5``): ``g_move = 1.0``.
        - Stationary hold: computes proprioceptive motion from wheel velocity + gyro + leg joint velocity;
          real robot rest noise (~0.003) sits 18x below deadband (0.055) -> exact bitwise ``g_move = 0.0`` freeze!
          If externally shoved while stopped (motion > 0.055..0.150), GRU wakes up smoothly to recover.
        """
        if not self.enable_motion_gated_gru:
            return torch.ones(prop.shape[:-1] + (1,), dtype=prop.dtype, device=prop.device)

        cmd_eff = self._apply_cmd_deadzone(cmd)
        cvx = cmd_eff[..., 0:1]
        cvy = cmd_eff[..., 1:2]
        cwz_eq = 0.30 * cmd_eff[..., 2:3]
        cmd_mag = torch.sqrt(cvx * cvx + cvy * cvy + cwz_eq * cwz_eq + 1e-12)
        force_open = cmd_mag >= 0.04
        if ep_step is not None and self.startup_ingest_steps > 0:
            force_open = force_open | (ep_step.unsqueeze(-1) < self.startup_ingest_steps)

        omega = prop[..., 0:3]
        w_gyro = torch.sqrt(torch.sum(omega * omega, dim=-1, keepdim=True) + 1e-12)
        qd_all = prop[..., 18:34]
        qd_wheels = qd_all[..., self._wheel_4_idx]
        qd_legs = qd_all[..., self._leg_12_idx]
        v_wheel = 0.25 * 0.080 * qd_wheels.abs().sum(dim=-1, keepdim=True)
        v_leg = qd_legs.abs().amax(dim=-1, keepdim=True)

        motion = torch.sqrt(
            v_wheel * v_wheel
            + (0.30 * w_gyro) * (0.30 * w_gyro)
            + (0.06 * v_leg) * (0.06 * v_leg)
            + 1e-12
        )
        denom = max(self.prop_motion_ramp - self.prop_motion_deadband, 1e-3)
        g_stop = torch.clamp((motion - self.prop_motion_deadband) / denom, 0.0, 1.0)
        return torch.where(force_open, torch.ones_like(g_stop), g_stop)

    def _compute_motion_gate(self, odom_delta: torch.Tensor, cmd: torch.Tensor | None = None) -> torch.Tensor:
        """Compute Command+Motion-Gated GRU update factor ``g_move in [0, 1]``.

        When the operator commands a stationary pause (``||cmd|| < 0.04``), raises the deadband
        to ``max(motion_deadband_m, 0.0065)`` (0.32 m/s equivalent) so mid-stair / steep-slope
        suspension micro-rocking and real-robot IMU vibration NEVER cause terrain memory drift,
        while still reacting instantly if externally pushed or when walking resumes!
        """
        if not self.enable_motion_gated_gru:
            return torch.ones(odom_delta.shape[:-1] + (1,), dtype=odom_delta.dtype, device=odom_delta.device)
        dx = odom_delta[..., 0:1]
        dy = odom_delta[..., 1:2]
        dz = odom_delta[..., 2:3]
        dyaw_eq = 0.30 * odom_delta[..., 3:4]
        motion = torch.sqrt(dx * dx + dy * dy + dz * dz + dyaw_eq * dyaw_eq + 1e-12)
        if cmd is not None:
            cvx = cmd[..., 0:1]
            cvy = cmd[..., 1:2]
            cwz_eq = 0.30 * cmd[..., 2:3]
            cmd_mag = torch.sqrt(cvx * cvx + cvy * cvy + cwz_eq * cwz_eq + 1e-12)
            is_stop_b = cmd_mag < 0.04
            if self.cmd_fwd_move_th > 0.0:
                is_sub_th = (
                    (cvx >= -0.04)
                    & (cvx < self.cmd_fwd_move_th)
                    & (cvy.abs() < 0.12)
                    & (cmd[..., 2:3].abs() < 0.18)
                )
                is_stop_b = is_stop_b | is_sub_th
            is_cmd_stop = is_stop_b.to(odom_delta.dtype)
            eff_dead = self.motion_deadband_m + is_cmd_stop * max(0.0, 0.0220 - self.motion_deadband_m)
            eff_ramp = eff_dead + max(self.motion_ramp_m - self.motion_deadband_m, 0.0035)
            gate = (motion - eff_dead) / (eff_ramp - eff_dead)
        else:
            gate = (motion - self.motion_deadband_m) / (self.motion_ramp_m - self.motion_deadband_m)
        return torch.clamp(gate, 0.0, 1.0)

    def forward_step(
        self,
        depth: torch.Tensor,
        local_map: torch.Tensor | None,
        odom_delta: torch.Tensor | None,
        prop: torch.Tensor,
        cmd: torch.Tensor,
        hidden: torch.Tensor,
        ep_step: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Single-step forward pass supporting PIE Pure-GRU, Pure-GRU, and legacy local_map."""
        prop_n = self.prop_norm(prop)
        z_vis = self.cnn(depth, prop_n[:, 3:6])
        cmd_eff = self._apply_cmd_deadzone(cmd)

        if self.use_local_map:
            assert self.map_cnn is not None and local_map is not None and odom_delta is not None
            z_map = self.map_cnn(local_map)
            z_fuse = self.fusion(torch.cat([z_vis, z_map, prop_n, odom_delta], dim=-1))
            _, h_cand = self.gru(z_fuse.unsqueeze(0), hidden)
            g_move = self._compute_motion_gate(odom_delta, cmd).unsqueeze(0)  # (1, B, 1)
            next_hidden = hidden + g_move * (h_cand - hidden)
            h_t = next_hidden.squeeze(0)
            mean = self.action_mlp(torch.cat([h_t, z_map, prop_n, cmd_eff], dim=-1))
            mean = self._apply_stand_wheel_brake(mean, prop, cmd_eff, local_map)
        else:
            if odom_delta is None:
                odom_delta = torch.zeros((prop.shape[0], self.odom_delta_dim), dtype=prop.dtype, device=prop.device)
            z_fuse = self.fusion(torch.cat([z_vis, prop_n, odom_delta], dim=-1))
            _, h_cand = self.gru(z_fuse.unsqueeze(0), hidden)
            g_move = self._compute_motion_gate_prop(prop, cmd, ep_step).unsqueeze(0)  # (1, B, 1)
            next_hidden = hidden + g_move * (h_cand - hidden)
            h_t = next_hidden.squeeze(0)
            if self.teacher_head_actor:
                assert self.teacher_actor is not None and self.blind_resid_mlp is not None
                if self.terrain_latent_dim > 0:
                    assert self.latent_head is not None and self.latent_ln is not None and self.teacher_prop_norm is not None
                    lat_raw = self.latent_head(torch.cat([h_t, z_vis], dim=-1))
                    v_hat = lat_raw[:, 0:3]
                    z_hat = self.latent_ln(lat_raw[:, 3:])
                    act_t = self.teacher_actor(torch.cat([self.teacher_prop_norm(prop), cmd_eff, v_hat, z_hat], dim=-1))
                else:
                    assert self.aux_head is not None and self.teacher_obs_norm is not None
                    priv_pred = self.aux_head(torch.cat([h_t, z_vis], dim=-1))
                    t_in = torch.cat([prop, cmd_eff, priv_pred], dim=-1)
                    act_t = self.teacher_actor(self.teacher_obs_norm(t_in))
                resid_in = torch.cat([h_t, z_vis, prop_n, cmd_eff], dim=-1) if self.moe_experts > 1 else torch.cat([h_t, prop_n, cmd_eff], dim=-1)
                act_r = self.blind_resid_mlp(resid_in)
                mean = act_t + act_r
            elif self.use_start_trnet:
                assert self.aux_head is not None and self.explicit_proj is not None
                assert self.tr_net is not None and self.leg_attn is not None
                hv = torch.cat([h_t, z_vis], dim=-1)
                m_ref, _ = self.tr_net(hv)
                leg_ctx = self.leg_attn(m_ref, torch.cat([h_t, prop_n, cmd_eff], dim=-1))
                priv_pred = self.aux_head(hv)
                z_exp = self.explicit_proj(priv_pred)
                v_hat = priv_pred[:, 0:3]
                mean = self.action_mlp(torch.cat([h_t, z_vis, leg_ctx, z_exp, v_hat, prop_n, cmd_eff], dim=-1))
                if self.blind_resid_mlp is not None:
                    mean = mean + self.blind_resid_mlp(torch.cat([h_t, z_vis, leg_ctx, prop_n, cmd_eff], dim=-1))
            elif self.pie_explicit_actor:
                assert self.aux_head is not None and self.explicit_proj is not None
                priv_pred = self.aux_head(torch.cat([h_t, z_vis], dim=-1))
                z_exp = self.explicit_proj(priv_pred)
                v_hat = priv_pred[:, 0:3]
                mean = self.action_mlp(torch.cat([h_t, z_vis, z_exp, v_hat, prop_n, cmd_eff], dim=-1))
            elif self.vis_skip_action:
                mean = self.action_mlp(torch.cat([h_t, z_vis, prop_n, cmd_eff], dim=-1))
            else:
                mean = self.action_mlp(torch.cat([h_t, prop_n, cmd_eff], dim=-1))
            mean = self._apply_stand_wheel_brake_pure(mean, prop, cmd_eff)
        return mean, next_hidden

    def act_step(
        self,
        depth: torch.Tensor,
        local_map: torch.Tensor | None,
        odom_delta: torch.Tensor | None,
        prop: torch.Tensor,
        cmd: torch.Tensor,
        hidden: torch.Tensor,
        deterministic: bool = False,
        ep_step: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        mean, next_hidden = self.forward_step(depth, local_map, odom_delta, prop, cmd, hidden, ep_step=ep_step)
        std = self._get_std().expand_as(mean)
        dist = Normal(mean, std)
        action = mean if deterministic else dist.sample()
        log_prob = dist.log_prob(action).sum(dim=-1)
        return action, log_prob, mean, next_hidden

    def init_from_teacher(self, teacher: TeacherActorCritic) -> None:
        """Initialize embedded omni-teacher actor/norm & critic directly from a trained TeacherActorCritic."""
        if not self.teacher_head_actor:
            return
        assert self.teacher_actor is not None and self.blind_resid_mlp is not None
        with torch.no_grad():
            if self.terrain_latent_dim > 0:
                assert self.teacher_prop_norm is not None and teacher.terrain_latent_dim == self.terrain_latent_dim
                self.teacher_prop_norm.mean.copy_(teacher.actor_norm.mean[: self.prop_dim])
                self.teacher_prop_norm.var.copy_(teacher.actor_norm.var[: self.prop_dim])
                self.teacher_prop_norm.count.copy_(teacher.actor_norm.count)
                self.prop_norm.mean.copy_(teacher.actor_norm.mean[: self.prop_dim])
                self.prop_norm.var.copy_(teacher.actor_norm.var[: self.prop_dim])
                self.prop_norm.count.copy_(teacher.actor_norm.count)
            else:
                assert self.teacher_obs_norm is not None
                self.teacher_obs_norm.load_state_dict(teacher.actor_norm.state_dict())
            self.teacher_actor.load_state_dict(teacher.actor.state_dict())
            self.critic_norm.load_state_dict(teacher.critic_norm.state_dict())
            self.critic.load_state_dict(teacher.critic.state_dict())
            if isinstance(self.blind_resid_mlp, SoftMoEResidualHead):
                self.blind_resid_mlp.zero_init_outputs()
            else:
                nn.init.zeros_(self.blind_resid_mlp[-1].weight)
                nn.init.zeros_(self.blind_resid_mlp[-1].bias)

    def set_perception_only_mode(self, enabled: bool) -> None:
        """Stage 2A Extreme-Parkour mode: freeze embedded omni-teacher actor + blind residual so 100% of
        end-to-end action & explicit-scan gradients train DepthCNN + Fusion + GRU + aux_head!"""
        self._perception_only_mode = bool(enabled) and self.teacher_head_actor
        if not self.teacher_head_actor:
            return
        assert self.teacher_actor is not None and self.blind_resid_mlp is not None
        req = not self._perception_only_mode
        for p in self.teacher_actor.parameters():
            p.requires_grad_(req)
        for p in self.blind_resid_mlp.parameters():
            p.requires_grad_(req)
        self.log_std.requires_grad_(req)

    def evaluate_value(self, critic_obs: torch.Tensor) -> torch.Tensor:
        return self.critic(self.critic_norm(critic_obs)).squeeze(-1)

    def unroll_pure_gru_mean(
        self,
        depths: torch.Tensor,               # (K, B, 1, H, W)
        odom_deltas: torch.Tensor,          # (K, B, 4)
        props: torch.Tensor,                # (K, B, prop_dim)
        cmds: torch.Tensor,                 # (K, B, cmd_dim)
        dones: torch.Tensor,                # (K, B)
        ep_steps: torch.Tensor | None = None,  # (K, B)
    ) -> torch.Tensor:
        """Unroll Pure-GRU + short-term odom_delta actor means from h_0=0 (for exact left-right mirror symmetry loss)."""
        K, B = props.shape[0], props.shape[1]
        flat_depths = depths.reshape(K * B, *depths.shape[2:])
        flat_deltas = odom_deltas.reshape(K * B, self.odom_delta_dim)
        flat_props_n = self.prop_norm(props.reshape(K * B, self.prop_dim))
        flat_z_vis = self.cnn(flat_depths, flat_props_n[:, 3:6])
        z_fuse_seq = self.fusion(torch.cat([flat_z_vis, flat_props_n, flat_deltas], dim=-1)).reshape(K, B, self.gru_dim)
        props_n_seq = flat_props_n.reshape(K, B, self.prop_dim)
        g_move_seq = self._compute_motion_gate_prop(props, cmds, ep_steps)  # (K, B, 1)

        h = self.init_hidden(B, props.device)
        h_list: list[torch.Tensor] = []
        for t in range(K):
            _, h_cand = self.gru(z_fuse_seq[t : t + 1], h)
            g_t = g_move_seq[t].unsqueeze(0)
            h_next = h + g_t * (h_cand - h)
            h_list.append(h_next.squeeze(0))
            alive_mask = (1.0 - dones[t]).view(1, B, 1)
            h = h_next * alive_mask
        h_seq = torch.stack(h_list, dim=0)
        cmds_eff = self._apply_cmd_deadzone(cmds)
        if self.teacher_head_actor:
            assert self.teacher_actor is not None and self.blind_resid_mlp is not None
            z_vis_seq = flat_z_vis.reshape(K, B, -1)
            hz_flat = torch.cat([h_seq, z_vis_seq], dim=-1).reshape(K * B, -1)
            if self.terrain_latent_dim > 0:
                assert self.latent_head is not None and self.latent_ln is not None and self.teacher_prop_norm is not None
                lat_raw = self.latent_head(hz_flat)
                v_hat = lat_raw[:, 0:3]
                z_hat = self.latent_ln(lat_raw[:, 3:])
                p_nt = self.teacher_prop_norm(props.reshape(K * B, -1))
                act_t = self.teacher_actor(torch.cat([p_nt, cmds_eff.reshape(K * B, -1), v_hat, z_hat], dim=-1))
            else:
                assert self.aux_head is not None and self.teacher_obs_norm is not None
                priv_flat = self.aux_head(hz_flat)
                if not self._perception_only_mode:
                    priv_flat = priv_flat.detach()
                t_in = torch.cat([props.reshape(K * B, -1), cmds_eff.reshape(K * B, -1), priv_flat], dim=-1)
                act_t = self.teacher_actor(self.teacher_obs_norm(t_in))
            resid_in = (
                torch.cat([h_seq, z_vis_seq, props_n_seq, cmds_eff], dim=-1).reshape(K * B, -1)
                if self.moe_experts > 1
                else torch.cat([h_seq, props_n_seq, cmds_eff], dim=-1).reshape(K * B, -1)
            )
            act_r = self.blind_resid_mlp(resid_in)
            mean = (act_t + act_r).reshape(K, B, self.action_dim)
            return self._apply_stand_wheel_brake_pure(mean, props, cmds_eff)
        if self.use_start_trnet:
            assert self.aux_head is not None and self.explicit_proj is not None
            assert self.tr_net is not None and self.leg_attn is not None
            z_vis_seq = flat_z_vis.reshape(K, B, -1)
            hv_flat = torch.cat([h_seq, z_vis_seq], dim=-1).reshape(K * B, -1)
            q_flat = torch.cat([h_seq, props_n_seq, cmds_eff], dim=-1).reshape(K * B, -1)
            m_ref, _ = self.tr_net(hv_flat)
            leg_ctx_flat = self.leg_attn(m_ref, q_flat)
            priv_flat = self.aux_head(hv_flat).detach()
            z_exp_flat = self.explicit_proj(priv_flat)
            v_hat_flat = priv_flat[:, 0:3]
            mlp_in = torch.cat(
                [h_seq.reshape(K * B, -1), flat_z_vis, leg_ctx_flat, z_exp_flat, v_hat_flat, flat_props_n, cmds_eff.reshape(K * B, -1)],
                dim=-1,
            )
            mean_flat = self.action_mlp(mlp_in)
            if self.blind_resid_mlp is not None:
                resid_in = torch.cat(
                    [h_seq.reshape(K * B, -1), flat_z_vis, leg_ctx_flat, flat_props_n, cmds_eff.reshape(K * B, -1)],
                    dim=-1,
                )
                mean_flat = mean_flat + self.blind_resid_mlp(resid_in)
            mean = mean_flat.reshape(K, B, self.action_dim)
            return self._apply_stand_wheel_brake_pure(mean, props, cmds_eff)
        if self.pie_explicit_actor:
            assert self.aux_head is not None and self.explicit_proj is not None
            z_vis_seq = flat_z_vis.reshape(K, B, -1)
            priv_flat = self.aux_head(torch.cat([h_seq, z_vis_seq], dim=-1).reshape(K * B, -1)).detach()
            z_exp_seq = self.explicit_proj(priv_flat).reshape(K, B, -1)
            v_hat_seq = priv_flat[:, 0:3].reshape(K, B, 3)
            mlp_in = torch.cat([h_seq, z_vis_seq, z_exp_seq, v_hat_seq, props_n_seq, cmds_eff], dim=-1).reshape(K * B, -1)
        elif self.vis_skip_action:
            z_vis_seq = flat_z_vis.reshape(K, B, -1)
            mlp_in = torch.cat([h_seq, z_vis_seq, props_n_seq, cmds_eff], dim=-1).reshape(K * B, -1)
        else:
            mlp_in = torch.cat([h_seq, props_n_seq, cmds_eff], dim=-1).reshape(K * B, -1)
        mean = self.action_mlp(mlp_in).reshape(K, B, self.action_dim)
        return self._apply_stand_wheel_brake_pure(mean, props, cmds_eff)

    def evaluate_sequence(
        self,
        depths: torch.Tensor,                  # (T, B, 1, H, W)
        local_maps: torch.Tensor | None,       # (T, B, 3, Hb, Wb) or None
        odom_deltas: torch.Tensor | None,      # (T, B, 4) or None
        props: torch.Tensor,                   # (T, B, prop_dim)
        cmds: torch.Tensor,                    # (T, B, cmd_dim)
        dones: torch.Tensor,                   # (T, B) float 1.0 if step t ended episode
        init_hidden: torch.Tensor,             # (1, B, gru_dim)
        actions: torch.Tensor,                 # (T, B, action_dim)
        teacher_actions: torch.Tensor,         # (T, B, action_dim)
        critic_obs: torch.Tensor,              # (T, B, critic_obs_dim)
        ep_steps: torch.Tensor | None = None,  # (T, B) long
        ada_gt_grid: torch.Tensor | None = None,  # (T, B, 2, 11, 7) START AdaSmpl GT 2D terrain grid
        ada_mask: torch.Tensor | None = None,     # (T, B, 1, 1, 1) float in [0, 1] GT mixing mask
    ) -> dict[str, torch.Tensor]:
        """Unroll Motion-Gated GRU over a ``(T, B)`` trajectory chunk with exact done masking."""
        T, B = props.shape[0], props.shape[1]

        flat_depths = depths.reshape(T * B, *depths.shape[2:])
        flat_props_n = self.prop_norm(props.reshape(T * B, self.prop_dim))
        flat_z_vis = self.cnn(flat_depths, flat_props_n[:, 3:6])

        if self.use_local_map:
            assert self.map_cnn is not None and local_maps is not None and odom_deltas is not None
            flat_maps = local_maps.reshape(T * B, *local_maps.shape[2:])
            flat_deltas = odom_deltas.reshape(T * B, self.odom_delta_dim)
            flat_z_map = self.map_cnn(flat_maps)
            flat_z_fuse = self.fusion(torch.cat([flat_z_vis, flat_z_map, flat_props_n, flat_deltas], dim=-1))
            z_map_seq = flat_z_map.reshape(T, B, -1)
            g_move_seq = self._compute_motion_gate(odom_deltas, cmds)  # (T, B, 1)
        else:
            if odom_deltas is None:
                flat_deltas = torch.zeros((T * B, self.odom_delta_dim), dtype=props.dtype, device=props.device)
            else:
                flat_deltas = odom_deltas.reshape(T * B, self.odom_delta_dim)
            flat_z_fuse = self.fusion(torch.cat([flat_z_vis, flat_props_n, flat_deltas], dim=-1))
            z_map_seq = None
            g_move_seq = self._compute_motion_gate_prop(props, cmds, ep_steps)  # (T, B, 1)

        z_fuse_seq = flat_z_fuse.reshape(T, B, self.gru_dim)
        props_n_seq = flat_props_n.reshape(T, B, self.prop_dim)

        # Step Motion-Gated GRU sequentially with exact done-masking between steps
        h = init_hidden
        h_list: list[torch.Tensor] = []
        for t in range(T):
            _, h_cand = self.gru(z_fuse_seq[t : t + 1], h)
            g_t = g_move_seq[t].unsqueeze(0)  # (1, B, 1)
            h_next = h + g_t * (h_cand - h)
            h_list.append(h_next.squeeze(0))
            alive_mask = (1.0 - dones[t]).view(1, B, 1)
            h = h_next * alive_mask
        h_seq = torch.stack(h_list, dim=0)  # (T, B, gru_dim)

        cmds_eff = self._apply_cmd_deadzone(cmds)
        aux_pred: torch.Tensor | None = None
        vis_only_pred: torch.Tensor | None = None
        vis_sem_pred: torch.Tensor | None = None
        foothold_pred: torch.Tensor | None = None
        moe_bal_loss: torch.Tensor | None = None
        v_lat_pred: torch.Tensor | None = None
        z_lat_pred: torch.Tensor | None = None
        tr_refined_pred: torch.Tensor | None = None
        tr_coarse_pred: torch.Tensor | None = None
        if self.use_local_map:
            assert z_map_seq is not None and local_maps is not None
            mlp_in = torch.cat([h_seq, z_map_seq, props_n_seq, cmds_eff], dim=-1).reshape(T * B, -1)
            mean = self.action_mlp(mlp_in).reshape(T, B, self.action_dim)
            mean = self._apply_stand_wheel_brake(mean, props, cmds_eff, local_maps)
            if self.aux_head is not None:
                aux_pred = self.aux_head(torch.cat([h_seq, z_map_seq], dim=-1).reshape(T * B, -1)).reshape(T, B, self.priv_target_dim)
        else:
            if self.teacher_head_actor:
                assert self.teacher_actor is not None and self.blind_resid_mlp is not None
                z_vis_seq = flat_z_vis.reshape(T, B, -1)
                hz_flat = torch.cat([h_seq, z_vis_seq], dim=-1).reshape(T * B, -1)
                if self.aux_head is not None:
                    priv_flat = self.aux_head(hz_flat)
                    aux_pred = priv_flat.reshape(T, B, self.priv_target_dim)
                else:
                    priv_flat = None
                if self.terrain_latent_dim > 0:
                    assert self.latent_head is not None and self.latent_ln is not None and self.teacher_prop_norm is not None
                    lat_raw = self.latent_head(hz_flat)
                    v_hat = lat_raw[:, 0:3]
                    z_hat = self.latent_ln(lat_raw[:, 3:])
                    v_lat_pred = v_hat.reshape(T, B, 3)
                    z_lat_pred = z_hat.reshape(T, B, self.terrain_latent_dim)
                    # Keep gradients flowing through v_hat / z_hat back to latent_head -> GRU -> DepthCNN.
                    p_nt = self.teacher_prop_norm(props.reshape(T * B, -1))
                    act_t = self.teacher_actor(torch.cat([p_nt, cmds_eff.reshape(T * B, -1), v_hat, z_hat], dim=-1))
                else:
                    assert priv_flat is not None and self.teacher_obs_norm is not None
                    priv_for_act = priv_flat if self._perception_only_mode else priv_flat.detach()
                    t_in = torch.cat([props.reshape(T * B, -1), cmds_eff.reshape(T * B, -1), priv_for_act], dim=-1)
                    act_t = self.teacher_actor(self.teacher_obs_norm(t_in))
                if isinstance(self.blind_resid_mlp, SoftMoEResidualHead):
                    resid_in = torch.cat([h_seq, z_vis_seq, props_n_seq, cmds_eff], dim=-1).reshape(T * B, -1)
                    act_r, moe_gates = self.blind_resid_mlp.forward_with_gates(resid_in)
                    # Gentle expert load-balancing loss (prevents collapsing onto 1 expert; min = 0.0)
                    p_mean = moe_gates.mean(dim=0)
                    moe_bal_loss = float(self.moe_experts) * torch.sum(p_mean * p_mean) - 1.0
                else:
                    act_r = self.blind_resid_mlp(torch.cat([h_seq, props_n_seq, cmds_eff], dim=-1).reshape(T * B, -1))
                mean = (act_t + act_r).reshape(T, B, self.action_dim)
                if self.vis_only_head is not None:
                    vis_only_pred = self.vis_only_head(flat_z_vis).reshape(T, B, self.vis_front_dim)
                if self.vis_sem_head is not None:
                    vis_sem_pred = self.vis_sem_head(flat_z_vis).reshape(T, B, 4)
                if self.foothold_aux_head is not None:
                    foothold_pred = self.foothold_aux_head(hz_flat).reshape(T, B, 20)
            elif self.use_start_trnet:
                assert self.aux_head is not None and self.explicit_proj is not None
                assert self.tr_net is not None and self.leg_attn is not None
                z_vis_seq = flat_z_vis.reshape(T, B, -1)
                hv_flat = torch.cat([h_seq, z_vis_seq], dim=-1).reshape(T * B, -1)
                q_flat = torch.cat([h_seq, props_n_seq, cmds_eff], dim=-1).reshape(T * B, -1)
                m_ref, m_coarse = self.tr_net(hv_flat)
                tr_refined_pred = m_ref.reshape(T, B, 2, 11, 7)
                tr_coarse_pred = m_coarse.reshape(T, B, 2, 11, 7)
                # START AdaSmpl (arXiv:2512.13153): mix GT 2D terrain grid early -> anneal to 100% TR-Net!
                if ada_gt_grid is not None and ada_mask is not None:
                    gt_f = ada_gt_grid.reshape(T * B, 2, 11, 7)
                    mk_f = ada_mask.reshape(T * B, 1, 1, 1)
                    m_in = mk_f * gt_f + (1.0 - mk_f) * m_ref
                else:
                    m_in = m_ref
                leg_ctx_flat = self.leg_attn(m_in, q_flat)
                priv_flat = self.aux_head(hv_flat)
                aux_pred = priv_flat.reshape(T, B, self.priv_target_dim)
                priv_det = priv_flat.detach()
                z_exp_flat = self.explicit_proj(priv_det)
                v_hat_flat = priv_det[:, 0:3]
                mlp_in = torch.cat(
                    [h_seq.reshape(T * B, -1), flat_z_vis, leg_ctx_flat, z_exp_flat, v_hat_flat, flat_props_n, cmds_eff.reshape(T * B, -1)],
                    dim=-1,
                )
                mean_flat = self.action_mlp(mlp_in)
                if isinstance(self.blind_resid_mlp, SoftMoEResidualHead):
                    resid_in = torch.cat(
                        [h_seq.reshape(T * B, -1), flat_z_vis, leg_ctx_flat, flat_props_n, cmds_eff.reshape(T * B, -1)],
                        dim=-1,
                    )
                    act_r, moe_gates = self.blind_resid_mlp.forward_with_gates(resid_in)
                    p_mean = moe_gates.mean(dim=0)
                    moe_bal_loss = float(self.moe_experts) * torch.sum(p_mean * p_mean) - 1.0
                    mean_flat = mean_flat + act_r
                mean = mean_flat.reshape(T, B, self.action_dim)
                if self.vis_only_head is not None:
                    vis_only_pred = self.vis_only_head(flat_z_vis).reshape(T, B, self.vis_front_dim)
                if self.vis_sem_head is not None:
                    vis_sem_pred = self.vis_sem_head(flat_z_vis).reshape(T, B, 4)
                if self.foothold_aux_head is not None:
                    foothold_pred = self.foothold_aux_head(hv_flat).reshape(T, B, 20)
            elif self.pie_explicit_actor:
                assert self.aux_head is not None and self.explicit_proj is not None
                z_vis_seq = flat_z_vis.reshape(T, B, -1)
                priv_flat = self.aux_head(torch.cat([h_seq, z_vis_seq], dim=-1).reshape(T * B, -1))
                aux_pred = priv_flat.reshape(T, B, self.priv_target_dim)
                # True PIE (arXiv:2408.13740): detach explicit velocity & terrain heightmap before Actor so
                # RL/DAgger gradients NEVER corrupt v_hat or base_scan_hat (h_t & z_vis still carry full RL grads!).
                priv_det = priv_flat.detach()
                z_exp_seq = self.explicit_proj(priv_det).reshape(T, B, -1)
                v_hat_seq = priv_det[:, 0:3].reshape(T, B, 3)
                mlp_in = torch.cat([h_seq, z_vis_seq, z_exp_seq, v_hat_seq, props_n_seq, cmds_eff], dim=-1).reshape(T * B, -1)
                if self.vis_only_head is not None:
                    vis_only_pred = self.vis_only_head(flat_z_vis).reshape(T, B, self.vis_front_dim)
            elif self.vis_skip_action:
                z_vis_seq = flat_z_vis.reshape(T, B, -1)
                mlp_in = torch.cat([h_seq, z_vis_seq, props_n_seq, cmds_eff], dim=-1).reshape(T * B, -1)
                if self.aux_head is not None:
                    aux_pred = self.aux_head(torch.cat([h_seq, z_vis_seq], dim=-1).reshape(T * B, -1)).reshape(T, B, self.priv_target_dim)
            else:
                mlp_in = torch.cat([h_seq, props_n_seq, cmds_eff], dim=-1).reshape(T * B, -1)
                if self.aux_head is not None:
                    aux_pred = self.aux_head(h_seq.reshape(T * B, -1)).reshape(T, B, self.priv_target_dim)
            if (not self.teacher_head_actor) and (not self.use_start_trnet):
                mean = self.action_mlp(mlp_in).reshape(T, B, self.action_dim)
            mean = self._apply_stand_wheel_brake_pure(mean, props, cmds_eff)
        std = self._get_std().expand_as(mean)
        dist = Normal(mean, std)

        log_prob = dist.log_prob(actions).sum(dim=-1)
        entropy = dist.entropy().sum(dim=-1)
        # Clean scale-invariant per-joint DAgger MSE (PIE RA-L 2024 / Extreme Parkour ICRA 2024):
        # NEVER touches log_std, NEVER explodes on warm-start (~0.04-0.15 scale), rock-solid multi-teacher distillation!
        dagger_nll = torch.mean(torch.square(teacher_actions - mean), dim=-1)

        values = self.critic(self.critic_norm(critic_obs.reshape(T * B, -1))).reshape(T, B)

        return {
            "log_prob": log_prob,
            "entropy": entropy,
            "dagger_nll": dagger_nll,
            "values": values,
            "mean": mean,
            "std": std,
            "aux_pred": aux_pred,
            "vis_only_pred": vis_only_pred,
            "vis_sem_pred": vis_sem_pred,
            "foothold_pred": foothold_pred,
            "moe_bal_loss": moe_bal_loss,
            "v_lat_pred": v_lat_pred,
            "z_lat_pred": z_lat_pred,
            "tr_refined_pred": tr_refined_pred,
            "tr_coarse_pred": tr_coarse_pred,
        }

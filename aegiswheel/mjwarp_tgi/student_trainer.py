"""Stage 2 Native MuJoCo-Warp GPU Depth Visual Student Trainer (Pure-GRU + Formalized Supervision + WM-BPTT).

Trains ``StudentActorCritic`` (``use_local_map=False, pie_explicit_actor=True,
vis_skip_action=True, enable_motion_gated_gru=True``) directly inside MuJoCo-Warp.

Two-stage curriculum:
  - **Stage 2A (Pure-Vision DAgger + Formalized Structured Visual Supervision, dropout=0.0)**:
    Distills Stage 1 MuJoCo-Warp SuperMimic/TGI Teacher (``pi_ema``) under real 25 Hz + 100-200 ms
    async FIFO stereo depth + 3x3 despeckle + short-term drifted ``odom_delta``, jointly training:
      1. Obstacle-boosted action DAgger MSE (``3.5x`` on stairs/crawl/barriers/beams/piles/platforms)
      2. Explicit physical state estimator ``aux_head([h_t, z_vis] -> 185)`` (``v_b + 3D scan``)
      3. Training-only ``foothold_aux_head([h_t, z_vis] -> 20)`` (proactive step-ahead + edge risk!)
      4. Training-only ``vis_sem_head(z_vis -> 4)`` (pure-vision obstacle semantics, zero prop/GRU!)
      5. Training-only ``vis_only_head(z_vis -> front 98)`` (pure-vision front 3D geometry anti-collapse!)
      6. Exact left-right mirror symmetry (flipped depth, odom_delta, prop, cmd, actions!)
  - **Stage 2B (Blind/No-Odom/8.5s-Pause Resilience + Differentiable World-Model BPTT)**:
    Warm-starts from Stage 2A, enables realistic sensor dropouts (10% both_blind, 8% depth_blind,
    10% no_odom + mid-episode blackouts) & 8.5s mid-obstacle stationary pause, and adds 16-step
    differentiable World-Model BPTT through the frozen Stage 1 ``ImpulseWorldModel`` + 3D SDF!
"""

from __future__ import annotations

import json
import math
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

from torch.distributions import Normal

from aegiswheel.rl.networks import SoftMoEResidualHead, StudentActorCritic
from aegiswheel.sensors.depth_artifacts import despeckle_depth_torch

from .constants import (
    LEG_JOINT_INDICES,
    MIRROR_JOINT_PERM,
    MIRROR_JOINT_SIGN,
    MIRROR_LEG_PERM,
    MIRROR_LEG_SIGN,
    NUM_J,
    WHEEL_JOINT_INDICES,
)
from .mdp import ParkourMDP
from .optim import cosine_lr
from .rotations import base_yaw, wrap_angle, yaw_mat
from .sim_mjwarp import MjWarpParkourSim
from .world_model import Critic, ImpulseWorldModel, TeacherPolicy, unflatten_state


@dataclass
class MjWarpStudentCfg:
    iterations: int = 800
    num_envs: int = 1024
    chunk_steps: int = 32          # recurrent unroll length T = 32 (0.64 s)
    epochs: int = 3
    minibatches: int = 4
    lr: float = 4.0e-4
    min_lr: float = 3.0e-5
    weight_decay: float = 1e-4
    # Student architecture flags (START TR-Net + 4-Leg Cross-Attention + 4-Expert Visual Soft-MoE)
    use_start_trnet: bool = True
    moe_experts: int = 4
    # START AdaSmpl (arXiv:2512.13153): mix GT 2D terrain grid into 4-Leg Cross-Attention early -> anneal to 0.0!
    ada_gt_start: float = 0.70
    ada_gt_end: float = 0.0
    ada_gt_decay_iters: int = 320
    # DAgger mixing beta: probability of stepping with Teacher vs Student
    beta_start: float = 0.70
    beta_end: float = 0.05
    beta_decay_iters: int = 450
    # Loss weights
    w_dagger: float = 1.0
    w_tr: float = 2.0              # START TR-Net dual loss: MSE(coarse) + 1.5*L1(refined)
    w_aux: float = 1.4             # PIE explicit [v_b(3), scan(182)] estimator (stays in ONNX!)
    w_foothold: float = 2.2        # Training-only foothold_aux_head(20)
    w_vis_sem: float = 1.5         # Training-only pure-CNN vis_sem_head(4)
    w_vis_front: float = 1.2       # Training-only pure-CNN front 3D geometry (98 cells)
    w_moe_bal: float = 0.05        # Soft-MoE expert load balancing
    w_sym: float = 0.20            # Exact left-right mirror augmentation / standing-flat symmetry!
    use_sym_aug: bool = True       # Duplicate sub-batch with exact left-right mirrored depth+state+target!
    # Stage 2B End-to-End Visual Recurrent PPO Finetuning (PIE / StairMaster Stage 3!)
    use_ppo_finetune: bool = False
    ppo_gamma: float = 0.99
    ppo_lam: float = 0.95
    ppo_clip: float = 0.20
    ppo_value_coef: float = 0.5
    ppo_entropy_coef: float = 0.0003
    ppo_init_std: float = 0.16
    ppo_min_std: float = 0.06
    ppo_max_std: float = 0.18
    ppo_final_max_std: float = 0.08
    ppo_desired_kl: float = 0.012
    ppo_term_extra_pen: float = 10.0
    # Stage 2B Differentiable World-Model BPTT weight (0.0 when using direct MuJoCo-Warp Visual PPO!)
    wm_bptt_weight: float = 0.0
    wm_bptt_horizon: int = 16
    wm_bptt_batch: int = 256
    # Modality dropouts (0.0 in Stage 2A pure vision; non-zero in Stage 2B)
    both_blind_prob: float = 0.0
    depth_only_blind_prob: float = 0.0
    odom_only_drop_prob: float = 0.0
    mid_blackout_prob: float = 0.0
    # Depth pipeline realism (25 Hz + 100..180 ms FIFO + 20% frame drops)
    depth_min_m: float = 0.15
    depth_max_m: float = 3.00
    depth_drop_frame_prob: float = 0.20
    # Logging & Checkpoints
    log_every: int = 20
    ckpt_every: int = 200


class AsyncGpuSensorPipeline:
    """Real-robot-faithful 25 Hz delayed stereo depth + 3x3 despeckle + drifted short-term odom_delta."""

    def __init__(self, sim: MjWarpParkourSim, cfg: MjWarpStudentCfg, device: str):
        self.sim = sim
        self.cfg = cfg
        self.dev = device
        self.N = sim.N
        self.max_lag = 6  # up to 120 ms FIFO + 20-60 ms 25 Hz/drop hold -> 80..200 ms!

        self.depth_fifo = torch.ones((self.max_lag, self.N, 1, 48, 64), dtype=torch.float32, device=device)
        self.last_fresh_depth = torch.ones((self.N, 1, 48, 64), dtype=torch.float32, device=device)
        self.env_lag = torch.randint(2, 5, (self.N,), dtype=torch.long, device=device)
        self.tick = 0

        self.prev_p = torch.zeros((self.N, 3), dtype=torch.float32, device=device)
        self.prev_yaw = torch.zeros((self.N,), dtype=torch.float32, device=device)
        self.odom_scale_xy = torch.ones((self.N,), dtype=torch.float32, device=device)
        self.odom_scale_yaw = torch.ones((self.N,), dtype=torch.float32, device=device)

        self.depth_blind = torch.zeros((self.N,), dtype=torch.bool, device=device)
        self.odom_drop = torch.zeros((self.N,), dtype=torch.bool, device=device)
        self.blackout_rem = torch.zeros((self.N,), dtype=torch.long, device=device)
        self.just_reset = torch.ones((self.N,), dtype=torch.bool, device=device)

    @torch.no_grad()
    def _render_norm_depth(self) -> torch.Tensor:
        dep_m = self.sim.render_depth_m(add_noise=True)  # (N, 48, 64)
        dep_clean = despeckle_depth_torch(
            dep_m,
            jump_thresh_m=0.18,
            depth_min_m=self.cfg.depth_min_m,
            depth_max_m=self.cfg.depth_max_m,
        )
        norm = ((dep_clean - self.cfg.depth_min_m) / (self.cfg.depth_max_m - self.cfg.depth_min_m)).clamp(0.0, 1.0)
        return norm.unsqueeze(1)  # (N, 1, 48, 64)

    @torch.no_grad()
    def reset_envs(self, ids: torch.Tensor) -> None:
        if ids.numel() == 0:
            return
        n = ids.numel()
        self.env_lag[ids] = torch.randint(2, 5, (n,), device=self.dev)
        self.odom_scale_xy[ids] = torch.empty(n, device=self.dev).uniform_(0.88, 1.06)
        self.odom_scale_yaw[ids] = torch.empty(n, device=self.dev).uniform_(0.95, 1.12)

        # Sample episode-level modality dropout (all False in Stage 2A!)
        u = torch.rand(n, device=self.dev)
        p_both = self.cfg.both_blind_prob
        p_dep = p_both + self.cfg.depth_only_blind_prob
        p_od = p_dep + self.cfg.odom_only_drop_prob
        self.depth_blind[ids] = u < p_dep
        self.odom_drop[ids] = (u < p_both) | ((u >= p_dep) & (u < p_od))
        self.blackout_rem[ids] = 0
        self.just_reset[ids] = True

        # Sync pose history immediately
        S = self.sim.state_tuple()
        self.prev_p[ids] = S[0][ids]
        self.prev_yaw[ids] = base_yaw(S[1][ids])

    @torch.no_grad()
    def reset_all(self) -> None:
        self.reset_envs(torch.arange(self.N, device=self.dev))
        fresh = self._render_norm_depth()
        self.last_fresh_depth.copy_(fresh)
        for k in range(self.max_lag):
            self.depth_fifo[k].copy_(fresh)

    @torch.no_grad()
    def read_obs(self) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return ``(depth[N,1,48,64], odom_delta[N,4], is_depth_blind[N])`` for current step."""
        # 1. Depth camera @ 25 Hz (even ticks) + 20% random frame drops + async FIFO lag
        if self.tick % 2 == 0 or self.just_reset.any():
            fresh = self._render_norm_depth()
            drop = (torch.rand(self.N, device=self.dev) < self.cfg.depth_drop_frame_prob) & (~self.just_reset)
            self.last_fresh_depth = torch.where(drop.view(-1, 1, 1, 1), self.last_fresh_depth, fresh)
        # Shift FIFO (slot 0 = newest, slot k = k steps old)
        self.depth_fifo[1:] = self.depth_fifo[:-1].clone()
        self.depth_fifo[0].copy_(self.last_fresh_depth)
        # On freshly reset envs, fill all FIFO slots with fresh post-reset view (matches real boot!)
        if self.just_reset.any():
            r_ids = torch.nonzero(self.just_reset, as_tuple=False).squeeze(-1)
            for k in range(self.max_lag):
                self.depth_fifo[k, r_ids] = self.last_fresh_depth[r_ids]

        idx_n = torch.arange(self.N, device=self.dev)
        dep_delayed = self.depth_fifo[self.env_lag, idx_n]  # (N, 1, 48, 64)

        # Mid-episode sudden depth blackout events (Stage 2B)
        if self.cfg.mid_blackout_prob > 0.0:
            self.blackout_rem = (self.blackout_rem - 1).clamp(min=0)
            start_blk = (self.blackout_rem == 0) & (~self.depth_blind) & (torch.rand(self.N, device=self.dev) < self.cfg.mid_blackout_prob)
            if start_blk.any():
                self.blackout_rem[start_blk] = torch.randint(40, 150, (int(start_blk.sum().item()),), device=self.dev)

        is_dep_blind = self.depth_blind | (self.blackout_rem > 0)
        depth_out = torch.where(is_dep_blind.view(-1, 1, 1, 1), torch.ones_like(dep_delayed), dep_delayed)

        # 2. Short-term drifted body-frame odom_delta [dx_b, dy_b, dz, dyaw]
        S = self.sim.state_tuple()
        cur_p = S[0]
        cur_yaw = base_yaw(S[1])
        dp = cur_p - self.prev_p
        cy, sy = torch.cos(self.prev_yaw), torch.sin(self.prev_yaw)
        dx_b = (cy * dp[:, 0] + sy * dp[:, 1]) * self.odom_scale_xy + torch.randn(self.N, device=self.dev) * 0.0015
        dy_b = (-sy * dp[:, 0] + cy * dp[:, 1]) * self.odom_scale_xy + torch.randn(self.N, device=self.dev) * 0.0015
        dz = dp[:, 2] + torch.randn(self.N, device=self.dev) * 0.0015
        dyaw = wrap_angle(cur_yaw - self.prev_yaw) * self.odom_scale_yaw + torch.randn(self.N, device=self.dev) * 0.002
        odom_delta = torch.stack((dx_b, dy_b, dz, dyaw), dim=-1)
        odom_delta[:, 0].clamp_(-0.10, 0.10)
        odom_delta[:, 1].clamp_(-0.10, 0.10)
        odom_delta[:, 2].clamp_(-0.06, 0.06)
        odom_delta[:, 3].clamp_(-0.15, 0.15)

        zero_od = self.odom_drop | self.just_reset
        odom_delta = torch.where(zero_od.unsqueeze(-1), torch.zeros_like(odom_delta), odom_delta)

        self.prev_p.copy_(cur_p)
        self.prev_yaw.copy_(cur_yaw)
        self.just_reset.zero_()
        self.tick += 1
        return depth_out, odom_delta, is_dep_blind


class MjWarpStudentTrainer:
    """Native MuJoCo-Warp GPU Depth Visual Student Trainer (DAgger + Formalized Supervision + WM-BPTT)."""

    def __init__(
        self,
        sim: MjWarpParkourSim,
        mdp: ParkourMDP,
        teacher: TeacherPolicy,
        wm: ImpulseWorldModel | None,
        cfg: MjWarpStudentCfg,
        log_dir: Path,
        *,
        warm_start_ckpt: Path | None = None,
        teacher_critic_state: dict | None = None,
        device: str = "cuda:0",
    ):
        self.sim = sim
        self.mdp = mdp
        self.teacher = teacher.to(device).eval()
        for p in self.teacher.parameters():
            p.requires_grad_(False)
        self.wm = wm.to(device).eval() if wm is not None else None
        if self.wm is not None:
            for p in self.wm.parameters():
                p.requires_grad_(False)
        self.cfg = cfg
        self.dev = device
        self.log_dir = Path(log_dir)
        self.log_dir.mkdir(parents=True, exist_ok=True)
        (self.log_dir / "student_cfg.json").write_text(json.dumps(asdict(cfg), indent=2))

        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

        # StudentActorCritic (START TR-Net + 4-Leg Cross-Attention + PIE + Soft-MoE)
        self.priv_target_dim = 3 + mdp.pol_scan_dim  # 3 + 182 = 185
        self.student = StudentActorCritic(
            prop_dim=50,
            cmd_dim=3,
            odom_delta_dim=4,
            critic_obs_dim=mdp.critic_dim,
            priv_target_dim=self.priv_target_dim,
            action_dim=NUM_J,
            in_channels=1,
            image_height=48,
            image_width=64,
            gru_dim=256,
            use_local_map=False,
            vis_skip_action=True,
            pie_explicit_actor=True,
            use_start_trnet=cfg.use_start_trnet,
            teacher_head_actor=False,
            moe_experts=cfg.moe_experts if cfg.use_start_trnet else 0,
            enable_motion_gated_gru=True,
            prop_motion_deadband=0.055,
            prop_motion_ramp=0.150,
            startup_ingest_steps=5,
            cmd_fwd_move_th=sim.move_v_th if sim.auto_pace else 0.0,
            enable_aux_memory_head=True,
            init_std=cfg.ppo_init_std,
            min_std=cfg.ppo_min_std,
            max_std=cfg.ppo_max_std,
        ).to(device)

        # Asymmetric Privileged Critic (304-dim) for Stage 2B End-to-End Visual Recurrent PPO!
        self.rl_critic = Critic(mdp.critic_dim).to(device) if cfg.use_ppo_finetune else None
        if self.rl_critic is not None and teacher_critic_state is not None:
            self.rl_critic.load_state_dict(teacher_critic_state)
            print("[Student] Warm-started Asymmetric Privileged Critic(304) from Stage 1 Teacher!", flush=True)

        if warm_start_ckpt is not None:
            ck = torch.load(warm_start_ckpt, map_location=device, weights_only=False)
            sd = ck["model_state_dict"]
            missing, unexpected = self.student.load_state_dict(sd, strict=False)
            if cfg.use_ppo_finetune:
                with torch.no_grad():
                    self.student.log_std.fill_(math.log(cfg.ppo_init_std))
            if self.rl_critic is not None and "rl_critic_state_dict" in ck:
                self.rl_critic.load_state_dict(ck["rl_critic_state_dict"])
            print(f"[Student] Warm-started from {warm_start_ckpt} (missing={len(missing)}, unexpected={len(unexpected)})", flush=True)
        else:
            # Copy exact Teacher proprioception running norm (first 50 dims) for instant scale alignment!
            with torch.no_grad():
                self.student.prop_norm.mean.copy_(self.teacher.prop_norm.mean[:50])
                self.student.prop_norm.var.copy_(self.teacher.prop_norm.var[:50])
                self.student.prop_norm.count.copy_(self.teacher.prop_norm.count.clamp(max=1e6))

        opt_params = list(self.student.parameters()) + (list(self.rl_critic.parameters()) if self.rl_critic is not None else [])
        self.lr_now = cfg.lr
        self.opt = torch.optim.AdamW(opt_params, lr=cfg.lr, weight_decay=cfg.weight_decay, betas=(0.9, 0.98))
        self.sensors = AsyncGpuSensorPipeline(sim, cfg, device)
        self.hidden = self.student.init_hidden(sim.N, device)
        self.c_prev_rl = torch.ones((sim.N, 4), dtype=torch.float32, device=device)

        # Precompute action joint weights (1.35x leg joints for razor-sharp stair/beam pre-lift, 1.0x wheels)
        aw = torch.ones(NUM_J, dtype=torch.float32, device=device)
        aw[list(LEG_JOINT_INDICES)] = 1.35
        self.act_joint_w = aw

        # Precompute aux target weights (boost v_b(3), ceil_gap(77), f5_rel(20), step_ahead_far/close(8)!)
        # Layout of priv_target(185): v_b[0:3], b_floor[3:80], b_ceil[80:157], f5_rel[157:177], step_far[177:181], step_close[181:185]
        aux_w = torch.ones(self.priv_target_dim, dtype=torch.float32, device=device)
        aux_w[0:3] = 2.0      # body velocity
        aux_w[80:157] = 1.6   # overhead crawl ceiling clearance
        aux_w[157:177] = 2.0  # per-wheel 5-dot ground clearance
        aux_w[177:185] = 4.0  # proactive step_ahead_far & step_ahead_close!
        self.aux_dim_w = aux_w

        # Precompute front camera-visible cell indices (x >= +0.12 m -> rows 4..10 of 11x7 grid = 49 cells!)
        front_idx_f = torch.arange(28, 77, dtype=torch.long, device=device)          # 49 b_floor cells
        front_idx_c = torch.arange(77 + 28, 154, dtype=torch.long, device=device)    # 49 b_ceil cells
        self.front_scan_idx = torch.cat((front_idx_f, front_idx_c), dim=0)           # 98 front cells!

        # Exact left-right mirror tensors
        self._m_j_perm = torch.tensor(MIRROR_JOINT_PERM, dtype=torch.long, device=device)
        self._m_j_sign = torch.tensor(MIRROR_JOINT_SIGN, dtype=torch.float32, device=device)
        self._m_l_perm = torch.tensor(MIRROR_LEG_PERM, dtype=torch.long, device=device)
        self._m_l_sign = torch.tensor(MIRROR_LEG_SIGN, dtype=torch.float32, device=device)
        self._m_prop_om = torch.tensor([-1.0, 1.0, -1.0], device=device)
        self._m_prop_pg = torch.tensor([1.0, -1.0, 1.0], device=device)
        self._m_odom = torch.tensor([1.0, -1.0, 1.0, -1.0], device=device)
        self._m_cmd = torch.tensor([1.0, -1.0, -1.0], device=device)

        self.metrics_path = self.log_dir / "metrics_student.jsonl"
        self.total_steps = 0

    def _mirror_prop(self, prop: torch.Tensor) -> torch.Tensor:
        om = prop[..., 0:3] * self._m_prop_om
        pg = prop[..., 3:6] * self._m_prop_pg
        ql = prop[..., 6:18][..., self._m_l_perm] * self._m_l_sign
        qd = prop[..., 18:34][..., self._m_j_perm] * self._m_j_sign
        ap = prop[..., 34:50][..., self._m_j_perm] * self._m_j_sign
        return torch.cat((om, pg, ql, qd, ap), dim=-1)

    def _mirror_actions(self, a: torch.Tensor) -> torch.Tensor:
        return a[..., self._m_j_perm] * self._m_j_sign

    def _unroll_student(
        self,
        depths: torch.Tensor,      # (T, B, 1, 48, 64)
        odom_deltas: torch.Tensor, # (T, B, 4)
        props: torch.Tensor,       # (T, B, 50)
        cmds: torch.Tensor,        # (T, B, 3)
        dones: torch.Tensor,       # (T, B)
        ep_steps: torch.Tensor,    # (T, B)
        init_h: torch.Tensor,      # (1, B, 256)
        *,
        detach_priv: bool = True,
        ada_gt_grid: torch.Tensor | None = None,
        ada_mask: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        """Differentiable recurrent unroll matching StudentActorCritic.forward_step 1:1."""
        T, B = props.shape[0], props.shape[1]
        st = self.student
        flat_d = depths.reshape(T * B, 1, 48, 64)
        flat_o = odom_deltas.reshape(T * B, 4)
        flat_pn = st.prop_norm(props.reshape(T * B, 50))
        flat_zv = st.cnn(flat_d, flat_pn[:, 3:6])
        zf_seq = st.fusion(torch.cat((flat_zv, flat_pn, flat_o), dim=-1)).reshape(T, B, st.gru_dim)
        pn_seq = flat_pn.reshape(T, B, 50)
        g_seq = st._compute_motion_gate_prop(props, cmds, ep_steps)  # (T, B, 1)

        h = init_h
        hs = []
        for t in range(T):
            _, h_cand = st.gru(zf_seq[t : t + 1], h)
            g_t = g_seq[t].unsqueeze(0)
            h_next = h + g_t * (h_cand - h)
            hs.append(h_next.squeeze(0))
            h = h_next * (1.0 - dones[t]).view(1, B, 1)
        h_seq = torch.stack(hs, dim=0)  # (T, B, 256)
        zv_seq = flat_zv.reshape(T, B, -1)
        hz_flat = torch.cat((h_seq, zv_seq), dim=-1).reshape(T * B, -1)

        cmds_eff = st._apply_cmd_deadzone(cmds)
        priv_flat = st.aux_head(hz_flat)
        priv_for_act = priv_flat.detach() if detach_priv else priv_flat
        z_exp = st.explicit_proj(priv_for_act).reshape(T, B, -1)
        v_hat = priv_for_act[:, 0:3].reshape(T, B, 3)

        tr_ref = None
        tr_coarse = None
        moe_bal = None
        if st.use_start_trnet:
            assert st.tr_net is not None and st.leg_attn is not None
            m_ref, m_coarse = st.tr_net(hz_flat)
            tr_ref = m_ref.reshape(T, B, 2, 11, 7)
            tr_coarse = m_coarse.reshape(T, B, 2, 11, 7)
            if ada_gt_grid is not None and ada_mask is not None:
                m_in = ada_mask.reshape(T * B, 1, 1, 1) * ada_gt_grid.reshape(T * B, 2, 11, 7) + (1.0 - ada_mask.reshape(T * B, 1, 1, 1)) * m_ref
            else:
                m_in = m_ref
            q_flat = torch.cat((h_seq, pn_seq, cmds_eff), dim=-1).reshape(T * B, -1)
            leg_ctx_flat = st.leg_attn(m_in, q_flat)
            leg_ctx_seq = leg_ctx_flat.reshape(T, B, -1)
            mlp_in = torch.cat((h_seq, zv_seq, leg_ctx_seq, z_exp, v_hat, pn_seq, cmds_eff), dim=-1).reshape(T * B, -1)
            mean_flat = st.action_mlp(mlp_in)
            if isinstance(st.blind_resid_mlp, SoftMoEResidualHead):
                resid_in = torch.cat((h_seq, zv_seq, leg_ctx_seq, pn_seq, cmds_eff), dim=-1).reshape(T * B, -1)
                act_r, moe_gates = st.blind_resid_mlp.forward_with_gates(resid_in)
                p_mean = moe_gates.mean(dim=0)
                moe_bal = float(st.moe_experts) * torch.sum(p_mean * p_mean) - 1.0
                mean_flat = mean_flat + act_r
            mean = mean_flat.reshape(T, B, NUM_J)
        else:
            mlp_in = torch.cat((h_seq, zv_seq, z_exp, v_hat, pn_seq, cmds_eff), dim=-1).reshape(T * B, -1)
            mean = st.action_mlp(mlp_in).reshape(T, B, NUM_J)
        mean = st._apply_stand_wheel_brake_pure(mean, props, cmds_eff)

        return {
            "mean": mean,
            "aux_pred": priv_flat.reshape(T, B, self.priv_target_dim),
            "foothold_pred": st.foothold_aux_head(hz_flat).reshape(T, B, 20),
            "vis_sem_pred": st.vis_sem_head(flat_zv).reshape(T, B, 4),
            "vis_front_pred": st.vis_only_head(flat_zv)[:, :98].reshape(T, B, 98),
            "tr_ref": tr_ref,
            "tr_coarse": tr_coarse,
            "moe_bal": moe_bal,
        }

    @torch.no_grad()
    def collect_chunk(self, beta: float) -> dict[str, torch.Tensor | float]:
        self.student.eval()
        if self.rl_critic is not None:
            self.rl_critic.eval()
        T, N = self.cfg.chunk_steps, self.sim.N
        dt = self.sim.dt
        init_h = self.hidden.clone()
        is_ppo = self.cfg.use_ppo_finetune and (self.rl_critic is not None)

        depths = torch.empty((T, N, 1, 48, 64), dtype=torch.float32, device=self.dev)
        odoms = torch.empty((T, N, 4), dtype=torch.float32, device=self.dev)
        props = torch.empty((T, N, 50), dtype=torch.float32, device=self.dev)
        cmds = torch.empty((T, N, 3), dtype=torch.float32, device=self.dev)
        cmds4 = torch.empty((T, N, 4), dtype=torch.float32, device=self.dev)
        dones = torch.empty((T, N), dtype=torch.float32, device=self.dev)
        ep_steps = torch.empty((T, N), dtype=torch.long, device=self.dev)
        t_acts = torch.empty((T, N, NUM_J), dtype=torch.float32, device=self.dev)
        priv_tgts = torch.empty((T, N, self.priv_target_dim), dtype=torch.float32, device=self.dev)
        fh_tgts = torch.empty((T, N, 20), dtype=torch.float32, device=self.dev)
        obs_w = torch.empty((T, N), dtype=torch.float32, device=self.dev)
        is_blind = torch.empty((T, N), dtype=torch.bool, device=self.dev)

        # Stage 2B End-to-End Visual Recurrent PPO rollout buffers
        if is_ppo:
            cxs = torch.empty((T, N, self.mdp.critic_dim), dtype=torch.float32, device=self.dev)
            acts_rl = torch.empty((T, N, NUM_J), dtype=torch.float32, device=self.dev)
            old_lp = torch.empty((T, N), dtype=torch.float32, device=self.dev)
            old_mu = torch.empty((T, N, NUM_J), dtype=torch.float32, device=self.dev)
            old_sd = torch.empty((T, N, NUM_J), dtype=torch.float32, device=self.dev)
            vals = torch.empty((T, N), dtype=torch.float32, device=self.dev)
            rews = torch.empty((T, N), dtype=torch.float32, device=self.dev)
        else:
            cxs = acts_rl = old_lp = old_mu = old_sd = vals = rews = None

        # Snapshot initial simulator states for optional WM-BPTT starts
        snap_s = self.sim.flat_state().clone()
        snap_ap = self.sim.a_prev.clone()
        snap_xi = self.sim.xi_buf.clone()
        snap_cmd4 = self.sim.cmd.clone()
        snap_ep = self.sim.ep_step.clone()

        use_teacher = (torch.rand(N, device=self.dev) < beta).unsqueeze(-1)
        # In Stage 2C PPO, allow shield-only oracle rollouts (beta_sh) strictly on impassable wall/pillar envs
        # so the student sees collision-free S-curve yaw-carving trajectories WITHOUT ever touching parkour rollouts!
        beta_sh = max(0.0, 0.35 * (1.0 - float(getattr(self, "_cur_iter", 0)) / max(1.0, 0.65 * float(self.cfg.iterations)))) if is_ppo else 0.0
        use_sh_oracle_env = torch.rand(N, device=self.dev) < beta_sh
        sh_guided = torch.zeros((T, N), dtype=torch.bool, device=self.dev)
        vx_sum = 0.0
        for t in range(T):
            S = self.sim.state_tuple()
            K = self.mdp.context(S)
            pc_clean = self.mdp.proprio_cmd(S, self.sim.a_prev, self.sim.cmd, noise=False)
            pc_noisy = self.mdp.proprio_cmd(S, self.sim.a_prev, self.sim.cmd, noise=True)
            sc_clean = self.mdp.policy_scan(S, K, noise=False)
            fh20 = self.mdp.foothold_targets_20(S, K)

            # Teacher optimal action (Privileged Shield Oracle on impassable walls/pillars -> clean brake/carve;
            # 100% untouched Parkour Teacher on all 14 parkour terrains!)
            cmd_oracle, sc_oracle, sh_act = self.mdp.shield_oracle_cmd_and_scan(S, K, self.sim.cmd, sc_clean)
            pc_oracle = self.mdp.proprio_cmd(S, self.sim.a_prev, cmd_oracle, noise=False)
            a_t = self.teacher(pc_oracle, sc_oracle)

            # Real-robot sensor observations
            dep, odom_d, dep_b = self.sensors.read_obs()
            prop_n = pc_noisy[:, :50]
            cmd3 = self.sim.cmd[:, :3].clone()
            cmd4_snap = self.sim.cmd.clone()
            a_prev_snap = self.sim.a_prev.clone()
            ep_s = self.sim.ep_step.clone()

            # Student forward step (keep prop_norm frozen during rollout so is_ppo has exact ratio==1.0, kl==0.0!)
            a_s_mean, h_next = self.student.forward_step(dep, None, odom_d, prop_n, cmd3, self.hidden, ep_step=ep_s)

            if is_ppo:
                assert self.rl_critic is not None
                cx = self.mdp.critic_features(S, K, self.c_prev_rl, cmd4_snap, self.sim.xi_buf)
                v = self.rl_critic(cx)
                sd = self.student._get_std().expand_as(a_s_mean)
                dist = Normal(a_s_mean, sd)
                a_raw = dist.sample()
                lp = dist.log_prob(a_raw).sum(dim=-1)
                a_exec = a_raw.clamp(-6.0, 6.0)
                if beta_sh > 0.0:
                    g_mask = sh_act & use_sh_oracle_env
                    if g_mask.any():
                        a_exec = torch.where(g_mask.unsqueeze(-1), a_t.clamp(-6.0, 6.0), a_exec)
                        sh_guided[t] = g_mask
            else:
                a_s = a_s_mean.clamp(-6.0, 6.0)
                a_exec = torch.where(use_teacher, a_t, a_s)

            out = self.sim.step(a_exec)
            done_f = out["done"]

            if is_ppo:
                assert self.rl_critic is not None
                s1_safe = torch.nan_to_num(out["s1"], nan=0.0, posinf=0.0, neginf=0.0)
                f1_safe = torch.nan_to_num(out["f1"], nan=0.0, posinf=0.0, neginf=0.0)
                S1 = unflatten_state(s1_safe)
                K1 = self.mdp.context(S1)
                K1["F_all"] = f1_safe
                c1 = out["c1"]
                r = self.mdp.reward(S1, K1, c1, a_exec, a_prev_snap, cmd4_snap, dt, d=None)
                r = torch.nan_to_num(r, nan=-10.0, posinf=10.0, neginf=-10.0)
                r = r - self.cfg.ppo_term_extra_pen * out["term"] + 8.0 * out["reached"]
                non_term_done = (done_f > 0.5) & (out["term"] < 0.5)
                if non_term_done.any():
                    cx1 = self.mdp.critic_features(S1, K1, c1, cmd4_snap, self.sim.xi_buf)
                    v1 = self.rl_critic(cx1)
                    r = torch.where(non_term_done, r + self.cfg.ppo_gamma * v1, r)
                cxs[t] = cx
                acts_rl[t] = a_raw
                old_lp[t] = lp
                old_mu[t] = a_s_mean
                old_sd[t] = sd
                vals[t] = v
                rews[t] = r
                self.c_prev_rl = torch.where(done_f.unsqueeze(-1) > 0.5, torch.ones_like(c1), c1)

            # Store chunk step
            depths[t] = dep
            odoms[t] = odom_d
            props[t] = prop_n
            cmds[t] = cmd3
            cmds4[t] = cmd4_snap
            dones[t] = done_f
            ep_steps[t] = ep_s
            t_acts[t] = a_t

            # Body-frame linear velocity + exact 182-dim scan -> 185-dim explicit target
            v_b = (S[1].transpose(-1, -2) @ S[2].unsqueeze(-1)).squeeze(-1)
            priv_tgts[t] = torch.cat((v_b, sc_clean), dim=-1)
            fh_tgts[t] = fh20
            is_blind[t] = dep_b

            # Obstacle & Safety-Shield weight boost (6.0x on impassable shield frames, 4.0x on parkour, 1.5x on stand/reverse)
            is_obs = (fh20[:, 16:20].amax(dim=-1) > 0.5) | (fh20[:, 0:4].amax(dim=-1) > 0.055)
            is_rev_or_st = (cmd3[:, 0] < -0.05) | (cmd4_snap[:, 3] < 0.5)
            obs_w[t] = torch.where(
                sh_act,
                torch.full((N,), 6.0, device=self.dev),
                torch.where(is_obs, torch.full((N,), 4.0, device=self.dev), torch.where(is_rev_or_st, torch.full((N,), 1.5, device=self.dev), torch.ones(N, device=self.dev))),
            )

            # Reset GRU hidden & sensor history on done envs
            self.hidden = h_next * (1.0 - done_f).view(1, N, 1)
            if done_f.any():
                d_ids = torch.nonzero(done_f > 0.5, as_tuple=False).squeeze(-1)
                self.sensors.reset_envs(d_ids)

            vx_sum += float(out.get("mean_fwd_vx", 0.0))
            self.total_steps += N

        # Update prop_norm symmetrically ONCE per chunk during Stage 2A (freeze in Stage 2B PPO for exact KL!)
        if not is_ppo:
            p_flat = props.reshape(-1, 50)
            self.student.prop_norm.update(torch.cat((p_flat, self._mirror_prop(p_flat)), dim=0))

        ret_rl = adv_rl = None
        rew_s = 0.0
        if is_ppo:
            assert self.rl_critic is not None and vals is not None and rews is not None
            S_last = self.sim.state_tuple()
            K_last = self.mdp.context(S_last)
            cx_last = self.mdp.critic_features(S_last, K_last, self.c_prev_rl, self.sim.cmd, self.sim.xi_buf)
            last_val = self.rl_critic(cx_last)
            adv_rl = torch.zeros((T, N), dtype=torch.float32, device=self.dev)
            gae = torch.zeros(N, dtype=torch.float32, device=self.dev)
            for t in range(T - 1, -1, -1):
                next_v = last_val if t == T - 1 else vals[t + 1]
                not_done = 1.0 - dones[t]
                delta = rews[t] + self.cfg.ppo_gamma * next_v * not_done - vals[t]
                gae = delta + self.cfg.ppo_gamma * self.cfg.ppo_lam * not_done * gae
                adv_rl[t] = gae
            ret_rl = adv_rl + vals
            if sh_guided.any():
                # Mask PPO policy gradient strictly on oracle-executed shield steps (pure DAgger loss trains them cleanly!)
                adv_rl = torch.where(sh_guided, torch.zeros_like(adv_rl), adv_rl)
            adv_rl = (adv_rl - adv_rl.mean()) / (adv_rl.std() + 1e-8)
            rew_s = float(rews.mean().item() / dt)
            self.rl_critic.train()

        self.student.train()
        return {
            "init_h": init_h,
            "depths": depths,
            "odoms": odoms,
            "props": props,
            "cmds": cmds,
            "cmds4": cmds4,
            "dones": dones,
            "ep_steps": ep_steps,
            "t_acts": t_acts,
            "priv_tgts": priv_tgts,
            "fh_tgts": fh_tgts,
            "obs_w": obs_w,
            "is_blind": is_blind,
            "cxs": cxs,
            "acts_rl": acts_rl,
            "old_lp": old_lp,
            "old_mu": old_mu,
            "old_sd": old_sd,
            "vals": vals,
            "ret_rl": ret_rl,
            "adv_rl": adv_rl,
            "rew_s": rew_s,
            "snap_s": snap_s,
            "snap_ap": snap_ap,
            "snap_xi": snap_xi,
            "snap_cmd4": snap_cmd4,
            "snap_ep": snap_ep,
            "snap_depth": depths[0],
            "snap_odom": odoms[0],
            "fwd_vx": vx_sum / float(T),
        }

    def _wm_bptt_loss(self, chunk: dict) -> tuple[torch.Tensor, float]:
        """Stage 2B 16-step Differentiable World-Model BPTT through frozen ImpulseWorldModel + 3D SDF!"""
        assert self.wm is not None
        B = min(self.cfg.wm_bptt_batch, self.sim.N)
        H = self.cfg.wm_bptt_horizon
        idx = torch.randint(0, self.sim.N, (B,), device=self.dev)

        S = unflatten_state(chunk["snap_s"][idx])
        K = self.mdp.context(S)
        a_prev = chunk["snap_ap"][idx]
        xi = chunk["snap_xi"][idx]
        cmd4 = chunk["snap_cmd4"][idx]
        cmd3 = cmd4[:, :3]
        h = chunk["init_h"][:, idx, :].detach()
        ep_s = chunk["snap_ep"][idx].clone()
        dep = chunk["snap_depth"][idx]  # held delayed stereo depth frame (tests blind-zone memory!)

        prev_p = S[0].detach()
        prev_yaw = base_yaw(S[1].detach())
        total_r = torch.zeros(B, device=self.dev)
        alive = torch.ones(B, device=self.dev)
        dt = self.sim.dt

        for step in range(H):
            pc = self.mdp.proprio_cmd(S, a_prev, cmd4, noise=False)
            prop = pc[:, :50]
            if step == 0:
                odom_d = chunk["snap_odom"][idx]
            else:
                dp = S[0] - prev_p
                cy, sy = torch.cos(prev_yaw), torch.sin(prev_yaw)
                cur_yaw = base_yaw(S[1])
                odom_d = torch.stack(
                    (
                        (cy * dp[:, 0] + sy * dp[:, 1]).clamp(-0.10, 0.10),
                        (-sy * dp[:, 0] + cy * dp[:, 1]).clamp(-0.10, 0.10),
                        dp[:, 2].clamp(-0.06, 0.06),
                        wrap_angle(cur_yaw - prev_yaw).clamp(-0.15, 0.15),
                    ),
                    dim=-1,
                )
            prev_p = S[0].detach()
            prev_yaw = base_yaw(S[1].detach())

            a_stu, h = self.student.forward_step(dep, None, odom_d, prop, cmd3, h, ep_step=ep_s + step)
            a_stu = a_stu.clamp(-6.0, 6.0)
            ctrl = self.mdp.control_input(a_stu)
            ctrl_p = self.mdp.control_input(a_prev)
            S, lg, F_w, _ = self.wm.step_full(S, K["tf"], ctrl, ctrl_p, xi, K["geo"])
            K = self.mdp.context(S)
            K["F_all"] = F_w
            c = torch.sigmoid(lg)
            d = self.mdp.soft_termination(S, K)
            r = self.mdp.reward(S, K, c, a_stu, a_prev, cmd4, dt, d=d)
            total_r = total_r + alive * r
            alive = alive * (1.0 - d).clamp(min=0.0)
            a_prev = a_stu

        loss_bptt = -total_r.mean()
        return loss_bptt, float(total_r.mean().item() / (H * dt))

    @torch.no_grad()
    def measure_vis_act_diff(self, chunk: dict) -> tuple[float, float]:
        """Causal Vision Diagnostic: |a(live_depth) - a(blind=1.0)| on live obstacle frames!"""
        self.student.eval()
        # Pick up to 256 envs that are NOT blind and have an obstacle ahead
        live_obs = (~chunk["is_blind"]) & (chunk["obs_w"] > 2.0)
        any_live = live_obs.any(dim=0)
        if any_live.sum() < 8:
            any_live = (~chunk["is_blind"]).any(dim=0)
        ids = torch.nonzero(any_live, as_tuple=False).squeeze(-1)[:256]
        if ids.numel() == 0:
            self.student.train()
            return 0.0, 0.0
        out_vis = self._unroll_student(
            chunk["depths"][:, ids],
            chunk["odoms"][:, ids],
            chunk["props"][:, ids],
            chunk["cmds"][:, ids],
            chunk["dones"][:, ids],
            chunk["ep_steps"][:, ids],
            chunk["init_h"][:, ids],
        )["mean"]
        out_blk = self._unroll_student(
            torch.ones_like(chunk["depths"][:, ids]),
            chunk["odoms"][:, ids],
            chunk["props"][:, ids],
            chunk["cmds"][:, ids],
            chunk["dones"][:, ids],
            chunk["ep_steps"][:, ids],
            chunk["init_h"][:, ids],
        )["mean"]
        # Measure on leg joints (proactive pre-lift!)
        diff = (out_vis[..., list(LEG_JOINT_INDICES)] - out_blk[..., list(LEG_JOINT_INDICES)]).abs()
        self.student.train()
        return float(diff.mean().item()), float(diff.amax(dim=-1).mean().item())

    def update(self, chunk: dict, ada_gt_prob: float = 0.0, cur_max_std: float | None = None) -> dict[str, float]:
        cfg = self.cfg
        N = self.sim.N
        mb = max(1, N // cfg.minibatches)
        is_ppo = cfg.use_ppo_finetune and (self.rl_critic is not None)
        st_l = {
            "dag": 0.0, "tr": 0.0, "aux": 0.0, "fh": 0.0, "sem": 0.0, "vfr": 0.0,
            "sym": 0.0, "ppo": 0.0, "val": 0.0, "kl": 0.0, "bptt_r": 0.0,
        }
        cnt = 0

        for _ in range(cfg.epochs):
            perm = torch.randperm(N, device=self.dev)
            for bi in range(cfg.minibatches):
                ids = perm[bi * mb : (bi + 1) * mb]
                d_b = chunk["depths"][:, ids]
                o_b = chunk["odoms"][:, ids]
                p_b = chunk["props"][:, ids]
                c_b = chunk["cmds"][:, ids]
                c4_b = chunk["cmds4"][:, ids]
                dn_b = chunk["dones"][:, ids]
                ep_b = chunk["ep_steps"][:, ids]
                h0_b = chunk["init_h"][:, ids]
                ta_b = chunk["t_acts"][:, ids]
                pt_b = chunk["priv_tgts"][:, ids]
                fh_b = chunk["fh_tgts"][:, ids]
                ow_b = chunk["obs_w"][:, ids]
                live_f = (~chunk["is_blind"][:, ids]).float()

                # Ground-truth 2D ego terrain grid (T, B, 2, 11, 7) for START TR-Net & AdaSmpl!
                tr_gt = self.mdp.scan_to_tr_grid(pt_b[..., 3:])
                if cfg.use_start_trnet and ada_gt_prob > 0.0 and (not is_ppo):
                    T_len, B_len = p_b.shape[0], p_b.shape[1]
                    ada_mk = (torch.rand((1, B_len, 1, 1, 1), device=self.dev) < ada_gt_prob).float().expand(T_len, B_len, 1, 1, 1)
                else:
                    ada_mk = None

                out = self._unroll_student(
                    d_b, o_b, p_b, c_b, dn_b, ep_b, h0_b,
                    detach_priv=True,
                    ada_gt_grid=tr_gt if ada_mk is not None else None,
                    ada_mask=ada_mk,
                )

                # 1. Obstacle-boosted DAgger action MSE (legs 1.35x, wheels 1.0x)
                dag_per = (((out["mean"] - ta_b) ** 2) * self.act_joint_w).mean(dim=-1)
                l_dag = (dag_per * ow_b).mean()

                # 2. START TR-Net Dual Loss: MSE(coarse) + 1.5 * L1(refined) -> razor-sharp beam/pile/stair edges!
                if out["tr_ref"] is not None and out["tr_coarse"] is not None:
                    tr_c_mse = ((out["tr_coarse"] - tr_gt) ** 2).mean(dim=(-3, -2, -1))
                    tr_r_l1 = (out["tr_ref"] - tr_gt).abs().mean(dim=(-3, -2, -1))
                    l_tr = ((tr_c_mse + 1.5 * tr_r_l1) * (0.5 + 0.5 * ow_b)).mean()
                else:
                    l_tr = l_dag.new_zeros(())

                # 3. Explicit 3D physical geometry + velocity estimator (PIE aux_head -> 185)
                aux_per = (((out["aux_pred"] - pt_b) ** 2) * self.aux_dim_w).mean(dim=-1)
                l_aux = (aux_per * (0.5 + 0.5 * ow_b)).mean()

                # 4. Formalized Foothold Pre-Lift & Edge Risk Head (training-only -> 20)
                fh_per = ((out["foothold_pred"] - fh_b) ** 2).mean(dim=-1)
                l_fh = (fh_per * ow_b).mean()

                # 5. Pure-DepthCNN Obstacle Semantics (training-only -> 4, live depth ONLY!)
                live_den = live_f.sum().clamp(min=1.0)
                sem_bce = F.binary_cross_entropy_with_logits(out["vis_sem_pred"], fh_b[..., 16:20], reduction="none").mean(dim=-1)
                l_sem = (sem_bce * live_f * (0.5 + 0.5 * ow_b)).sum() / live_den

                # 6. Pure-DepthCNN Front 3D Geometry Anti-Collapse (training-only -> 98 cells, live depth ONLY!)
                front_gt = pt_b[..., 3:][..., self.front_scan_idx]
                vfr_mse = ((out["vis_front_pred"] - front_gt) ** 2).mean(dim=-1)
                l_vfr = (vfr_mse * live_f * (0.5 + 0.5 * ow_b)).sum() / live_den

                # 7. Visual Soft-MoE Load-Balancing Loss
                l_moe = out["moe_bal"] if out["moe_bal"] is not None else l_dag.new_zeros(())

                # 8. Exact Left-Right Symmetry Data Augmentation (ETH-RSL ICRA 2024!) on sub-batch!
                #    Mirrors depth image horizontally + odom + prop + cmd + teacher action + TR-Net grid + foothold20
                #    so standing/cruising are 100% left-right balanced WITHOUT suppressing alternating stairs!
                l_sym = l_dag.new_zeros(())
                if cfg.use_sym_aug and cfg.w_sym > 0.0:
                    sym_b = min(96, ids.numel())
                    d_m = d_b[:, :sym_b].flip(-1)
                    o_m = o_b[:, :sym_b] * self._m_odom
                    p_m = self._mirror_prop(p_b[:, :sym_b])
                    c_m = c_b[:, :sym_b] * self._m_cmd
                    ta_m = self._mirror_actions(ta_b[:, :sym_b])
                    tr_gt_m = tr_gt[:, :sym_b].flip(-1)
                    out_m = self._unroll_student(
                        d_m, o_m, p_m, c_m, dn_b[:, :sym_b], ep_b[:, :sym_b],
                        torch.zeros_like(h0_b[:, :sym_b]),
                        detach_priv=True,
                    )
                    # Supervise mirrored trajectory on exact mirrored teacher actions + mirrored TR-Net grid!
                    # (Use tail half t>=8 so zero-init h0 has warmed up cleanly!)
                    sl = slice(8, None) if p_b.shape[0] > 12 else slice(None)
                    dag_m = (((out_m["mean"][sl] - ta_m[sl]) ** 2) * self.act_joint_w).mean()
                    tr_m = (out_m["tr_ref"][sl] - tr_gt_m[sl]).abs().mean() if out_m["tr_ref"] is not None else 0.0
                    # Plus direct standing/flat mirror consistency (tight standing L/R symmetry on real robot & .npz!)
                    is_st_fl = ((c4_b[sl, :sym_b, 3] < 0.5) | (ow_b[sl, :sym_b] < 1.2)).float()
                    cons_m = (((out_m["mean"][sl] - self._mirror_actions(out["mean"][sl, :sym_b].detach())) ** 2).mean(dim=-1) * is_st_fl).mean()
                    l_sym = dag_m + 1.5 * tr_m + 2.5 * cons_m

                # 9. Stage 2B End-to-End Visual Recurrent PPO Loss (PIE / StairMaster Stage 3!)
                l_ppo = l_dag.new_zeros(())
                l_val = l_dag.new_zeros(())
                kl_v = 0.0
                if is_ppo:
                    assert self.rl_critic is not None
                    a_rl_b = chunk["acts_rl"][:, ids]
                    olp_b = chunk["old_lp"][:, ids]
                    omu_b = chunk["old_mu"][:, ids]
                    osd_b = chunk["old_sd"][:, ids]
                    oval_b = chunk["vals"][:, ids]
                    ret_b = chunk["ret_rl"][:, ids]
                    adv_b = chunk["adv_rl"][:, ids]
                    cx_b = chunk["cxs"][:, ids]

                    mu_rl = out["mean"]
                    sd_rl = self.student._get_std().expand_as(mu_rl)
                    dist_rl = Normal(mu_rl, sd_rl)
                    lp_rl = dist_rl.log_prob(a_rl_b).sum(dim=-1)
                    ent_rl = dist_rl.entropy().sum(dim=-1).mean()
                    v_rl = self.rl_critic(cx_b.reshape(-1, self.mdp.critic_dim)).reshape_as(oval_b)

                    with torch.no_grad():
                        kl = (torch.log(sd_rl / osd_b + 1e-8) + (osd_b ** 2 + (omu_b - mu_rl) ** 2) / (2.0 * sd_rl ** 2 + 1e-8) - 0.5).sum(dim=-1).mean()
                        kl_v = float(kl.item())
                        if cfg.ppo_desired_kl > 0.0:
                            if kl_v > cfg.ppo_desired_kl * 2.0:
                                self.lr_now = max(cfg.min_lr, self.lr_now / 1.5)
                            elif kl_v < cfg.ppo_desired_kl * 0.5 and kl_v > 0.0:
                                self.lr_now = min(cfg.lr * 2.0, self.lr_now * 1.5)
                            for g in self.opt.param_groups:
                                g["lr"] = self.lr_now

                    ratio = torch.exp((lp_rl - olp_b).clamp(-10.0, 10.0))
                    l_ppo = torch.maximum(-adv_b * ratio, -adv_b * ratio.clamp(1.0 - cfg.ppo_clip, 1.0 + cfg.ppo_clip)).mean()
                    v_clip = oval_b + (v_rl - oval_b).clamp(-cfg.ppo_clip, cfg.ppo_clip)
                    l_val = 0.5 * torch.maximum((v_rl - ret_b) ** 2, (v_clip - ret_b) ** 2).mean()
                    l_ppo_tot = l_ppo + cfg.ppo_value_coef * l_val - cfg.ppo_entropy_coef * ent_rl
                else:
                    l_ppo_tot = l_dag.new_zeros(())

                loss = (
                    l_ppo_tot
                    + cfg.w_dagger * l_dag
                    + cfg.w_tr * l_tr
                    + cfg.w_aux * l_aux
                    + cfg.w_foothold * l_fh
                    + cfg.w_vis_sem * l_sem
                    + cfg.w_vis_front * l_vfr
                    + cfg.w_moe_bal * l_moe
                    + cfg.w_sym * l_sym
                )

                # Optional Differentiable World-Model BPTT
                bptt_r = 0.0
                if cfg.wm_bptt_weight > 0.0 and self.wm is not None and bi == 0:
                    l_bptt, bptt_r = self._wm_bptt_loss(chunk)
                    loss = loss + cfg.wm_bptt_weight * l_bptt

                self.opt.zero_grad(set_to_none=True)
                loss.backward()
                params_all = list(self.student.parameters()) + (list(self.rl_critic.parameters()) if self.rl_critic is not None else [])
                gn = nn.utils.clip_grad_norm_(params_all, 1.0 if is_ppo else 1.5)
                if torch.isfinite(gn):
                    self.opt.step()
                    if is_ppo:
                        with torch.no_grad():
                            ls = self.student.log_std
                            hi_sd = cfg.ppo_max_std if cur_max_std is None else cur_max_std
                            ls.copy_(0.5 * (ls + ls[self._m_j_perm]).clamp(math.log(cfg.ppo_min_std), math.log(hi_sd)))

                st_l["dag"] += float(l_dag.item())
                st_l["tr"] += float(l_tr.item())
                st_l["aux"] += float(l_aux.item())
                st_l["fh"] += float(l_fh.item())
                st_l["sem"] += float(l_sem.item())
                st_l["vfr"] += float(l_vfr.item())
                st_l["sym"] += float(l_sym.item())
                st_l["ppo"] += float(l_ppo.item())
                st_l["val"] += float(l_val.item())
                st_l["kl"] += kl_v
                st_l["bptt_r"] += bptt_r
                cnt += 1

        for k in st_l:
            st_l[k] /= max(1, cnt)
        return st_l

    def save(self, it: int, tag: str | None = None) -> Path:
        """Save Stage 2 student checkpoint."""
        ck = {
            "iteration": it,
            "sim_steps": self.total_steps,
            "model_state_dict": self.student.state_dict(),
            "prop_dim": 50,
            "cmd_dim": 3,
            "odom_delta_dim": 4,
            "critic_obs_dim": self.mdp.critic_dim,
            "priv_target_dim": self.priv_target_dim,
            "action_dim": NUM_J,
            "image_height": 48,
            "image_width": 64,
            "gru_dim": 256,
            "use_local_map": False,
            "vis_skip_action": True,
            "pie_explicit_actor": True,
            "use_start_trnet": self.student.use_start_trnet,
            "moe_experts": self.student.moe_experts,
            "teacher_head_actor": False,
            "enable_motion_gated_gru": True,
            "prop_motion_deadband": 0.055,
            "prop_motion_ramp": 0.150,
            "startup_ingest_steps": 5,
            "cmd_fwd_move_th": self.sim.move_v_th if self.sim.auto_pace else 0.0,
            "auto_pace": self.sim.auto_pace,
            "cfg": asdict(self.cfg),
        }
        if self.rl_critic is not None:
            ck["rl_critic_state_dict"] = self.rl_critic.state_dict()
        name = f"student_{tag}.pt" if tag else f"student_iter_{it:05d}.pt"
        path = self.log_dir / name
        torch.save(ck, str(path) + ".tmp")
        (Path(str(path) + ".tmp")).replace(path)
        latest = self.log_dir / "latest.pt"
        torch.save(ck, str(latest) + ".tmp")
        (Path(str(latest) + ".tmp")).replace(latest)
        return path

    def train(self) -> Path:
        cfg = self.cfg
        t0 = time.perf_counter()
        self.sensors.reset_all()
        print(
            f"[MJWarp-Student] Starting {cfg.iterations} iters x {cfg.chunk_steps}x{self.sim.N} | "
            f"auto_pace={self.sim.auto_pace} | trnet={cfg.use_start_trnet} moe={cfg.moe_experts} | "
            f"ppo={cfg.use_ppo_finetune} | blind={cfg.both_blind_prob}/{cfg.depth_only_blind_prob}/{cfg.odom_only_drop_prob}",
            flush=True,
        )

        best_score = -1e9
        for it in range(1, cfg.iterations + 1):
            self._cur_iter = it - 1
            if not cfg.use_ppo_finetune:
                lr_now = max(cfg.min_lr, cosine_lr(cfg.lr, it, cfg.iterations))
                for g in self.opt.param_groups:
                    g["lr"] = lr_now
            u_b = min(1.0, (it - 1) / float(max(1, cfg.beta_decay_iters)))
            beta = 0.0 if cfg.use_ppo_finetune else (cfg.beta_start + (cfg.beta_end - cfg.beta_start) * u_b)
            u_a = min(1.0, (it - 1) / float(max(1, cfg.ada_gt_decay_iters)))
            ada_p = 0.0 if cfg.use_ppo_finetune else (cfg.ada_gt_start + (cfg.ada_gt_end - cfg.ada_gt_start) * u_a)

            frac_it = (it - 1) / float(max(1, cfg.iterations - 1))
            cur_max_std = cfg.ppo_max_std + frac_it * (cfg.ppo_final_max_std - cfg.ppo_max_std)
            chunk = self.collect_chunk(beta)
            losses = self.update(chunk, ada_gt_prob=ada_p, cur_max_std=cur_max_std)

            if it % cfg.log_every == 0 or it == 1:
                dt_m = (time.perf_counter() - t0) / 60.0
                fps = self.total_steps / max(1e-3, time.perf_counter() - t0)
                vis_mean, vis_max = self.measure_vis_act_diff(chunk)
                sr_all = self.sim.sgs.success_rate()
                mean_sr = float(sr_all.mean().item())
                fam_sr = {
                    fn: round(float(sr_all[self.sim.arena.tile_type == fi].mean().item()), 3)
                    for fi, fn in enumerate(self.sim.arena.family_names)
                }
                rec = {
                    "iter": it,
                    "min": round(dt_m, 2),
                    "fps": round(fps, 1),
                    "beta": round(beta, 3),
                    "ada_p": round(ada_p, 3),
                    "fwd_vx": round(float(chunk["fwd_vx"]), 3),
                    "rew_s": round(float(chunk["rew_s"]), 3),
                    "mean_sr": round(mean_sr, 4),
                    "vis_diff_mean": round(vis_mean, 4),
                    "vis_diff_max": round(vis_max, 4),
                    **{k: round(v, 4) for k, v in losses.items()},
                    "fam_sr": fam_sr,
                }
                with self.metrics_path.open("a") as f:
                    f.write(json.dumps(rec) + "\n")
                print(
                    f"[MJWarp-Stu {it:4d}/{cfg.iterations}] {dt_m:5.1f}m | fps={fps:6.0f} | b={beta:.2f} ada={ada_p:.2f} vx={chunk['fwd_vx']:+.2f} | "
                    f"SR={mean_sr:.3f} (st={fam_sr['solid_stairs']:.2f} hol={fam_sr['hollow_stairs']:.2f} "
                    f"cr={fam_sr['crawl_tunnel']:.2f} rod={fam_sr['rodent_barrier']:.2f} "
                    f"hp={fam_sr['high_platform']:.2f} wl={fam_sr.get('dead_end_wall', 0.0):.2f} pil={fam_sr.get('avoid_pillars', 0.0):.2f}) | "
                    f"dag={losses['dag']:.4f} tr={losses['tr']:.4f} aux={losses['aux']:.4f} sym={losses['sym']:.3f} | "
                    f"r={chunk['rew_s']:+.2f} kl={losses['kl']:.4f} | visDiff={vis_mean:.3f}/{vis_max:.3f}",
                    flush=True,
                )
                score = mean_sr if cfg.use_ppo_finetune else (mean_sr - 0.5 * losses["dag"])
                if score > best_score and it >= 60:
                    best_score = score
                    self.save(it, tag="best")

            if it % cfg.ckpt_every == 0:
                self.save(it)

        return self.save(cfg.iterations, tag="final")

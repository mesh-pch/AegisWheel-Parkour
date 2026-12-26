"""High-Throughput Native MuJoCo-Warp On-Policy PPO Trainer for AegisW-16.

Runs 100% natively on Google DeepMind's ``mujoco_warp`` (>30,000 FPS in <1 GB VRAM, ZERO PhysX
sim-to-sim gap!) using the EXACT ``TeacherPolicy(54, 182)``, ``Critic(304)``, 3D multi-layer
``HeightMap3D`` / ``GeometryField3D``, and 13-body 3D ``mjw.contact_force`` signals shared with
``MjWarpTGITrainer`` (SuperMimic/TGI).

Checkpoints are 100% format-identical to ``MjWarpTGITrainer`` so they plug directly into:
  - ``eval_parkour.py --mjwarp-teacher``
  - Stage 1B ``SuperMimic/TGI`` Differentiable World-Model BPTT fine-tuning
  - Stage 2 ``MjWarpStudentTrainer`` GPU-Depth Pure-GRU Vision Student distillation!
"""

from __future__ import annotations

import copy
import json
import math
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import torch
import torch.nn as nn
from torch.distributions import Normal

from .constants import NUM_J
from .mdp import ParkourMDP
from .sim_mjwarp import MjWarpParkourSim
from .world_model import Critic, TeacherPolicy, unflatten_state


@dataclass
class MjWarpPPOCfg:
    iterations: int = 1200
    num_envs: int = 2048
    horizon: int = 24            # 24 * 2048 = 49,152 real MuJoCo-Warp transitions per iter!
    epochs: int = 5
    minibatches: int = 4
    gamma: float = 0.99
    lam: float = 0.95
    clip_param: float = 0.20
    value_loss_coef: float = 1.0
    entropy_coef: float = 0.0004 # gentle entropy so std anneals cleanly to 0.13 for 20 cm beam & pile precision!
    use_sym_aug: bool = True     # Symmetric RunningNorm + exact equivariance mirror loss (zero off-policy ratio blowup!)
    sym_coef: float = 0.60       # exact left-right equivariance (1.5x on stand/flat; preserves alternating stair phases!)
    max_grad_norm: float = 1.0
    init_std: float = 0.16
    min_std: float = 0.10
    max_std: float = 0.18
    final_max_std: float = 0.14
    lr: float = 1.5e-4
    min_lr: float = 3.0e-5
    max_lr: float = 5.0e-4
    desired_kl: float = 0.008
    term_extra_pen: float = 10.0 # crisp real-MuJoCo hard-termination penalty (no double-counted soft_term!)
    pi_ema: float = 0.985
    log_every: int = 25
    ckpt_every: int = 100


class MjWarpPPOTrainer:
    """Fast GPU-native MuJoCo-Warp Asymmetric Actor-Critic PPO (RSL-RL adaptive KL + mirror symmetry)."""

    def __init__(
        self,
        sim: MjWarpParkourSim,
        mdp: ParkourMDP,
        cfg: MjWarpPPOCfg,
        log_dir: Path,
        *,
        warm_start_ckpt: Path | None = None,
        device: str = "cuda:0",
    ):
        self.sim = sim
        self.mdp = mdp
        self.cfg = cfg
        self.dev = device
        self.log_dir = Path(log_dir)
        self.log_dir.mkdir(parents=True, exist_ok=True)
        (self.log_dir / "ppo_cfg.json").write_text(json.dumps(asdict(cfg), indent=2))

        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

        self.pi = TeacherPolicy(mdp.prop_cmd_dim, mdp.pol_scan_dim).to(device)
        self.log_std = nn.Parameter(torch.full((NUM_J,), math.log(cfg.init_std), dtype=torch.float32, device=device))
        self.critic = Critic(mdp.critic_dim).to(device)
        self.pi_ema = copy.deepcopy(self.pi).requires_grad_(False)

        if warm_start_ckpt is not None:
            ck = torch.load(warm_start_ckpt, map_location=device, weights_only=False)
            self.pi.load_state_dict(ck.get("pi_ema", ck["pi"]))
            self.pi_ema.load_state_dict(self.pi.state_dict())
            if "critic" in ck:
                self.critic.load_state_dict(ck["critic"])
            # Initialize exploration std to cfg.init_std so PPO explores new rewards and terrains.
            with torch.no_grad():
                self.log_std.fill_(math.log(cfg.init_std))
            print(f"[MJWarp-PPO] Warm-started from {warm_start_ckpt} (std={cfg.init_std:.2f})", flush=True)

        self.lr = cfg.lr
        self.opt = torch.optim.Adam(
            list(self.pi.parameters()) + [self.log_std] + list(self.critic.parameters()),
            lr=self.lr,
        )
        self.metrics_path = self.log_dir / "metrics_mjwarp_ppo.jsonl"
        self.total_sim_steps = 0

    def _std(self) -> torch.Tensor:
        return torch.exp(self.log_std).clamp(self.cfg.min_std, self.cfg.max_std)

    @torch.no_grad()
    def collect(self) -> dict[str, torch.Tensor | float]:
        self.pi.eval()
        self.critic.eval()
        T, N = self.cfg.horizon, self.sim.N
        dt = self.sim.dt

        pcs = torch.empty((T, N, self.mdp.prop_cmd_dim), dtype=torch.float32, device=self.dev)
        scs = torch.empty((T, N, self.mdp.pol_scan_dim), dtype=torch.float32, device=self.dev)
        cxs = torch.empty((T, N, self.mdp.critic_dim), dtype=torch.float32, device=self.dev)
        acts = torch.empty((T, N, NUM_J), dtype=torch.float32, device=self.dev)
        old_lp = torch.empty((T, N), dtype=torch.float32, device=self.dev)
        old_mu = torch.empty((T, N, NUM_J), dtype=torch.float32, device=self.dev)
        old_sd = torch.empty((T, N, NUM_J), dtype=torch.float32, device=self.dev)
        vals = torch.empty((T, N), dtype=torch.float32, device=self.dev)
        rews = torch.empty((T, N), dtype=torch.float32, device=self.dev)
        dones = torch.empty((T, N), dtype=torch.float32, device=self.dev)
        terms = torch.empty((T, N), dtype=torch.float32, device=self.dev)

        vx_sum = 0.0
        max_fc_sum = 0.0
        reach_cnt = 0.0
        term_cnt = 0.0
        c_prev = torch.ones((N, 4), dtype=torch.float32, device=self.dev)

        for t in range(T):
            S = self.sim.state_tuple()
            K = self.mdp.context(S)
            pc = self.mdp.proprio_cmd(S, self.sim.a_prev, self.sim.cmd, noise=True)
            sc = self.mdp.policy_scan(S, K, noise=True)
            cx = self.mdp.critic_features(S, K, c_prev, self.sim.cmd, self.sim.xi_buf)

            mu = self.pi(pc, sc)
            sd = self._std().expand_as(mu)
            dist = Normal(mu, sd)
            a_raw = dist.sample()
            lp = dist.log_prob(a_raw).sum(dim=-1)
            a = a_raw.clamp(-6.0, 6.0)
            v = self.critic(cx)

            a_prev_snap = self.sim.a_prev.clone()
            cmd_snap = self.sim.cmd.clone()
            out = self.sim.step(a)

            # Evaluate EXACT physical reward on pre-reset state S1 with real 13-body MuJoCo contact forces!
            s1_safe = torch.nan_to_num(out["s1"], nan=0.0, posinf=0.0, neginf=0.0)
            f1_safe = torch.nan_to_num(out["f1"], nan=0.0, posinf=0.0, neginf=0.0).clamp(-5000.0, 5000.0)
            S1 = unflatten_state(s1_safe)
            K1 = self.mdp.context(S1)
            K1["F_all"] = f1_safe
            c1 = out["c1"]
            r = self.mdp.reward(S1, K1, c1, a, a_prev_snap, cmd_snap, dt, d=None)
            r = torch.nan_to_num(r, nan=-10.0, posinf=0.0, neginf=-10.0)
            # Crisp real-physics termination penalty & goal completion bonus!
            r = r - self.cfg.term_extra_pen * out["term"] + 8.0 * out["reached"]
            # Time-limit / goal-reached bootstrap: add gamma * V(S1) on non-terminal resets!
            non_term_done = (out["done"] > 0.5) & (out["term"] < 0.5)
            if non_term_done.any():
                cx1 = self.mdp.critic_features(S1, K1, c1, cmd_snap, self.sim.xi_buf)
                v1 = self.critic(cx1)
                r = torch.where(non_term_done, r + self.cfg.gamma * v1, r)

            pcs[t] = pc
            scs[t] = sc
            cxs[t] = cx
            acts[t] = a_raw
            old_lp[t] = lp
            old_mu[t] = mu
            old_sd[t] = sd
            vals[t] = v
            rews[t] = r
            dones[t] = out["done"]
            terms[t] = out["term"]

            c_prev = torch.where(out["done"].unsqueeze(-1) > 0.5, torch.ones_like(c1), c1)
            vx_sum += float(out.get("mean_fwd_vx", 0.0))
            max_fc_sum += float(K1["foot_clear"].amax(dim=-1).mean().item())
            reach_cnt += float(out["reached"].sum().item())
            term_cnt += float(out["term"].sum().item())
            self.total_sim_steps += N

        # Bootstrap value at T
        S_last = self.sim.state_tuple()
        K_last = self.mdp.context(S_last)
        cx_last = self.mdp.critic_features(S_last, K_last, c_prev, self.sim.cmd, self.sim.xi_buf)
        last_val = self.critic(cx_last)

        # Compute GAE advantages & returns
        adv = torch.zeros((T, N), dtype=torch.float32, device=self.dev)
        gae = torch.zeros(N, dtype=torch.float32, device=self.dev)
        for t in range(T - 1, -1, -1):
            next_v = last_val if t == T - 1 else vals[t + 1]
            not_done = 1.0 - dones[t]
            delta = rews[t] + self.cfg.gamma * next_v * not_done - vals[t]
            gae = delta + self.cfg.gamma * self.cfg.lam * not_done * gae
            adv[t] = gae
        ret = adv + vals
        adv = (adv - adv.mean()) / (adv.std() + 1e-8)

        # Update RunningNorms ONCE symmetrically after rollout, then compute exact frozen old_mu / old_lp
        # so on-policy PPO ratio == 1.0000 and KL == 0.0000 at epoch 0!
        pc_f = pcs.flatten(0, 1)
        sc_f = scs.flatten(0, 1)
        cx_f = cxs.flatten(0, 1)
        a_f = acts.flatten(0, 1)
        osd_f = self._std().expand_as(a_f)
        if self.cfg.use_sym_aug:
            pc_m = self.mdp.mirror_prop_cmd(pc_f)
            sc_m = self.mdp.mirror_scan(sc_f)
            self.pi.prop_norm.update(torch.cat((pc_f, pc_m), dim=0))
            self.pi.scan_norm.update(torch.cat((sc_f, sc_m), dim=0))
        else:
            pc_m = sc_m = None
            self.pi.prop_norm.update(pc_f)
            self.pi.scan_norm.update(sc_f)
        self.critic.norm.update(cx_f)
        omu_f = self.pi(pc_f, sc_f)
        olp_f = Normal(omu_f, osd_f).log_prob(a_f).sum(dim=-1)

        self.pi.train()
        self.critic.train()
        return {
            "pc": pc_f,
            "sc": sc_f,
            "cx": cx_f,
            "a": a_f,
            "old_lp": olp_f,
            "old_mu": omu_f,
            "old_sd": osd_f,
            "pc_m": pc_m,
            "sc_m": sc_m,
            "val": vals.flatten(0, 1),
            "ret": ret.flatten(0, 1),
            "adv": adv.flatten(0, 1),
            "rew_s": float(rews.mean().item() / dt),
            "fwd_vx": vx_sum / float(T),
            "foot_clr_cm": 100.0 * max_fc_sum / float(T),
            "reached": reach_cnt,
            "terminated": term_cnt,
        }

    def update(self, buf: dict, cur_max_std: float | None = None) -> dict[str, float]:
        cfg = self.cfg
        M = buf["pc"].shape[0]
        mb = max(1, M // cfg.minibatches)

        pi_l_sum = 0.0
        v_l_sum = 0.0
        sym_l_sum = 0.0
        kl_sum = 0.0
        cnt = 0

        for _ in range(cfg.epochs):
            perm = torch.randperm(M, device=self.dev)
            for bi in range(cfg.minibatches):
                ii = perm[bi * mb : (bi + 1) * mb]
                pc_b = buf["pc"][ii]
                sc_b = buf["sc"][ii]
                cx_b = buf["cx"][ii]
                a_b = buf["a"][ii]
                olp_b = buf["old_lp"][ii]
                omu_b = buf["old_mu"][ii]
                osd_b = buf["old_sd"][ii]
                oval_b = buf["val"][ii]
                ret_b = buf["ret"][ii]
                adv_b = buf["adv"][ii]

                mu = self.pi(pc_b, sc_b)
                sd = self._std().expand_as(mu)
                dist = Normal(mu, sd)
                lp = dist.log_prob(a_b).sum(dim=-1)
                ent = dist.entropy().sum(dim=-1).mean()
                v = self.critic(cx_b)

                # Exact KL adaptive LR (RSL-RL) on pure on-policy PPO!
                with torch.no_grad():
                    kl = (torch.log(sd / osd_b + 1e-8) + (osd_b ** 2 + (omu_b - mu) ** 2) / (2.0 * sd ** 2 + 1e-8) - 0.5).sum(dim=-1).mean()
                    kl_v = float(kl.item())
                    if cfg.desired_kl > 0.0:
                        if kl_v > cfg.desired_kl * 2.0:
                            self.lr = max(cfg.min_lr, self.lr / 1.5)
                        elif kl_v < cfg.desired_kl * 0.5 and kl_v > 0.0:
                            self.lr = min(cfg.max_lr, self.lr * 1.5)
                        for g in self.opt.param_groups:
                            g["lr"] = self.lr

                ratio = torch.exp((lp - olp_b).clamp(-5.0, 5.0))
                surr1 = -adv_b * ratio
                surr2 = -adv_b * ratio.clamp(1.0 - cfg.clip_param, 1.0 + cfg.clip_param)
                l_pi = torch.maximum(surr1, surr2).mean()

                # Exact Left-Right Equivariance Mirror Loss ONLY on standing & flat ground!
                # CRITICAL: w_sym_row = 0.0 near asymmetric stepping obstacles (curbs/stairs/barriers/gaps/piles)
                # so the policy NEVER locks into a_FR === a_FL at a symmetric stair approach and freely breaks symmetry
                # to lift ONE leading front leg first in a crisp alternating panther stride!
                if cfg.sym_coef > 0.0 and buf["pc_m"] is not None:
                    sb = min(4096, pc_b.shape[0])
                    mu_m = self.pi(buf["pc_m"][ii[:sb]], buf["sc_m"][ii[:sb]])
                    has_asym_obs = (
                        (sc_b[:sb, 174:178].amax(dim=-1) > 0.04)
                        | (sc_b[:sb, 0:77].amax(dim=-1) > 0.55)
                        | (sc_b[:sb, 0:77].amin(dim=-1) < 0.30)
                    )
                    is_stand_or_flat = ((pc_b[:sb, 53] < 0.5) | (~has_asym_obs)).float()
                    w_sym_row = 1.20 * is_stand_or_flat
                    sym_l = (((mu_m - self.mdp.mirror_actions(mu[:sb])) ** 2).mean(dim=-1) * w_sym_row).mean()
                else:
                    sym_l = torch.zeros((), device=self.dev)

                v_clipped = oval_b + (v - oval_b).clamp(-cfg.clip_param, cfg.clip_param)
                l_v = 0.5 * torch.maximum((v - ret_b) ** 2, (v_clipped - ret_b) ** 2).mean()

                loss = l_pi + cfg.value_loss_coef * l_v - cfg.entropy_coef * ent + cfg.sym_coef * sym_l

                self.opt.zero_grad(set_to_none=True)
                loss.backward()
                gn = nn.utils.clip_grad_norm_(
                    list(self.pi.parameters()) + [self.log_std] + list(self.critic.parameters()),
                    cfg.max_grad_norm,
                )
                if torch.isfinite(gn):
                    self.opt.step()
                    # Keep exploration std strictly left-right symmetric & smoothly annealed for precision terrains!
                    with torch.no_grad():
                        hi_std = self.cfg.max_std if cur_max_std is None else cur_max_std
                        self.log_std.copy_(
                            0.5 * (self.log_std + self.log_std[self.mdp._m_j_perm])
                        ).clamp_(math.log(self.cfg.min_std), math.log(hi_std))

                pi_l_sum += float(l_pi.item())
                v_l_sum += float(l_v.item())
                sym_l_sum += float(sym_l.item())
                kl_sum += kl_v
                cnt += 1

        with torch.no_grad():
            torch._foreach_lerp_(list(self.pi_ema.parameters()), list(self.pi.parameters()), 1.0 - cfg.pi_ema)

        return {
            "pi_loss": pi_l_sum / max(1, cnt),
            "v_loss": v_l_sum / max(1, cnt),
            "sym_loss": sym_l_sum / max(1, cnt),
            "kl": kl_sum / max(1, cnt),
            "std": float(self._std().mean().item()),
            "lr": self.lr,
        }

    def save(self, it: int, tag: str | None = None) -> Path:
        for b_ema, b in zip(self.pi_ema.buffers(), self.pi.buffers()):
            b_ema.copy_(b)
        ck = {
            "iteration": it,
            "sim_steps": self.total_sim_steps,
            "auto_pace": self.sim.auto_pace,
            "move_v_th": self.sim.move_v_th,
            "prop_cmd_dim": self.mdp.prop_cmd_dim,
            "pol_scan_dim": self.mdp.pol_scan_dim,
            "wm_terrain_dim": self.mdp.wm_terrain_dim,
            "pi": self.pi.state_dict(),
            "pi_ema": self.pi_ema.state_dict(),
            "log_std": self.log_std.detach().cpu(),
            "critic": self.critic.state_dict(),
            "cfg": asdict(self.cfg),
        }
        name = f"mjwarp_ppo_{tag}.pt" if tag else f"mjwarp_ppo_iter_{it:05d}.pt"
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
        best_sr = -1.0
        print(
            f"[MJWarp-PPO] Starting {cfg.iterations} iters x {cfg.horizon}x{self.sim.N} | "
            f"auto_pace={self.sim.auto_pace} (th={self.sim.move_v_th})",
            flush=True,
        )
        for it in range(1, cfg.iterations + 1):
            frac = (it - 1) / max(1, cfg.iterations - 1)
            cur_max_std = cfg.max_std + frac * (cfg.final_max_std - cfg.max_std)
            buf = self.collect()
            upd = self.update(buf, cur_max_std=cur_max_std)

            if it % cfg.log_every == 0 or it == 1:
                dt_m = (time.perf_counter() - t0) / 60.0
                fps = self.total_sim_steps / max(1e-3, time.perf_counter() - t0)
                sr_all = self.sim.sgs.success_rate()
                mean_sr = float(sr_all.mean().item())
                fam_sr = {
                    fn: round(float(sr_all[self.sim.arena.tile_type == fi].mean().item()), 3)
                    for fi, fn in enumerate(self.sim.arena.family_names)
                }
                rec = {
                    "iter": it,
                    "min": round(dt_m, 2),
                    "sim_steps": self.total_sim_steps,
                    "fps": round(fps, 1),
                    "mean_sr": round(mean_sr, 4),
                    "rew_s": round(float(buf["rew_s"]), 3),
                    "fwd_vx": round(float(buf["fwd_vx"]), 3),
                    "foot_clr_cm": round(float(buf["foot_clr_cm"]), 2),
                    **{k: round(v, 5) for k, v in upd.items()},
                    "fam_sr": fam_sr,
                }
                with self.metrics_path.open("a") as f:
                    f.write(json.dumps(rec) + "\n")
                print(
                    f"[MJWarp-PPO {it:4d}/{cfg.iterations}] {dt_m:5.1f}m | fps={fps:6.0f} | vx={buf['fwd_vx']:+.2f} fc={buf['foot_clr_cm']:4.1f}cm | "
                    f"SR={mean_sr:.3f} (fl={fam_sr['flat_and_curbs']:.2f} st={fam_sr['solid_stairs']:.2f} hol={fam_sr['hollow_stairs']:.2f} "
                    f"cr={fam_sr['crawl_tunnel']:.2f} rod={fam_sr['rodent_barrier']:.2f} "
                    f"hp={fam_sr['high_platform']:.2f} wl={fam_sr.get('dead_end_wall', 0.0):.2f} pil={fam_sr.get('avoid_pillars', 0.0):.2f}) | "
                    f"r={buf['rew_s']:+.2f} std={upd['std']:.2f} kl={upd['kl']:.4f}",
                    flush=True,
                )
                if mean_sr > best_sr and it >= 50:
                    best_sr = mean_sr
                    self.save(it, tag="best")

            if it % cfg.ckpt_every == 0:
                self.save(it)

        return self.save(cfg.iterations, tag="final")

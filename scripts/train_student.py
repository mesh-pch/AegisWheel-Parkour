#!/usr/bin/env python3
"""Launch Stage 2 Native MuJoCo-Warp GPU Depth Visual Student Training (Stage 2A or Stage 2B)."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from aegiswheel.mjwarp_tgi.arena import build_mjwarp_parkour_arena
from aegiswheel.mjwarp_tgi.kinematics import RobotKinematics
from aegiswheel.mjwarp_tgi.mdp import ParkourMDP
from aegiswheel.mjwarp_tgi.sim_mjwarp import MjWarpParkourSim
from aegiswheel.mjwarp_tgi.student_trainer import MjWarpStudentCfg, MjWarpStudentTrainer
from aegiswheel.mjwarp_tgi.world_model import ImpulseWorldModel, TeacherPolicy


def main() -> None:
    ap = argparse.ArgumentParser(description="Train Pure-GRU Visual Student on native MuJoCo-Warp GPU depth")
    ap.add_argument("--teacher-ckpt", type=Path, required=True, help="Stage 1 MuJoCo-Warp TGI Teacher checkpoint (.pt)")
    ap.add_argument("--warm-start", type=Path, default=None, help="Optional Stage 2A Student checkpoint for Stage 2B")
    ap.add_argument("--log-dir", type=Path, required=True)
    ap.add_argument("--stage", choices=("2a", "2a_shield", "2b", "2b_ppo", "2c_ppo"), default="2a")
    ap.add_argument("--num-envs", type=int, default=1024)
    ap.add_argument("--iterations", type=int, default=700)
    ap.add_argument("--lr", type=float, default=None)
    ap.add_argument("--wm-bptt-weight", type=float, default=None)
    ap.add_argument("--no-trnet", action="store_true")
    ap.add_argument("--moe-experts", type=int, default=4)
    ap.add_argument("--seed", type=int, default=6420)
    ap.add_argument("--device", type=str, default="cuda:0")
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)

    ck = torch.load(args.teacher_ckpt, map_location="cpu", weights_only=False)
    auto_pace = bool(ck.get("auto_pace", False))
    move_v_th = float(ck.get("move_v_th", 0.48))

    print(f"[Student-Launch] Teacher={args.teacher_ckpt} | stage={args.stage} | auto_pace={auto_pace} (th={move_v_th})", flush=True)
    arena = build_mjwarp_parkour_arena(device=args.device)
    kin = RobotKinematics(arena.model, device=args.device)
    mdp = ParkourMDP(kin, arena.hm, device=args.device, auto_pace=auto_pace, move_v_th=move_v_th)

    pause_prob = 0.08 if args.stage == "2a" else 0.16
    pause_dur = (2.0, 5.0) if args.stage == "2a" else (4.0, 9.0)
    sim = MjWarpParkourSim(
        arena,
        num_envs=args.num_envs,
        device=args.device,
        auto_pace=auto_pace,
        move_v_th=move_v_th,
        pause_prob=pause_prob,
        pause_dur_s=pause_dur,
        enable_depth=True,
    )

    teacher = TeacherPolicy(
        prop_dim=int(ck.get("prop_cmd_dim", mdp.prop_cmd_dim)),
        scan_dim=int(ck.get("pol_scan_dim", mdp.pol_scan_dim)),
    )
    teacher.load_state_dict(ck.get("pi_ema", ck["pi"]))

    wm = None
    if args.stage == "2b" and "wm" in ck:
        wm = ImpulseWorldModel(mdp.wm_terrain_dim, kin.jmask)
        wm.load_state_dict(ck["wm"])

    if args.stage == "2a":
        cfg = MjWarpStudentCfg(
            iterations=args.iterations,
            num_envs=args.num_envs,
            lr=args.lr if args.lr is not None else 4.5e-4,
            use_start_trnet=not args.no_trnet,
            moe_experts=args.moe_experts,
            ada_gt_start=0.70,
            ada_gt_end=0.0,
            ada_gt_decay_iters=int(0.50 * args.iterations),
            beta_start=0.70,
            beta_end=0.05,
            beta_decay_iters=int(0.65 * args.iterations),
            w_sym=0.25,
            use_sym_aug=True,
            wm_bptt_weight=args.wm_bptt_weight if args.wm_bptt_weight is not None else 0.0,
            both_blind_prob=0.0,
            depth_only_blind_prob=0.0,
            odom_only_drop_prob=0.0,
            mid_blackout_prob=0.0,
        )
    elif args.stage == "2a_shield":
        cfg = MjWarpStudentCfg(
            iterations=args.iterations,
            num_envs=args.num_envs,
            lr=args.lr if args.lr is not None else 2.2e-4,
            min_lr=3.0e-5,
            use_start_trnet=not args.no_trnet,
            moe_experts=args.moe_experts,
            ada_gt_start=0.0,
            ada_gt_end=0.0,
            ada_gt_decay_iters=1,
            beta_start=0.45,
            beta_end=0.05,
            beta_decay_iters=int(0.65 * args.iterations),
            w_sym=0.30,
            use_sym_aug=True,
            wm_bptt_weight=0.0,
            both_blind_prob=0.05,
            depth_only_blind_prob=0.04,
            odom_only_drop_prob=0.05,
            mid_blackout_prob=0.002,
            ckpt_every=100,
        )
    elif args.stage == "2b_ppo":
        cfg = MjWarpStudentCfg(
            iterations=args.iterations,
            num_envs=args.num_envs,
            chunk_steps=24,
            epochs=4,
            minibatches=4,
            lr=args.lr if args.lr is not None else 1.5e-4,
            min_lr=3.0e-5,
            use_start_trnet=not args.no_trnet,
            moe_experts=args.moe_experts,
            ada_gt_start=0.0,
            ada_gt_end=0.0,
            beta_start=0.0,
            beta_end=0.0,
            w_dagger=0.18,         # Gentle Teacher BC anchor while Visual Recurrent PPO optimizes real survival & agility!
            w_tr=1.6,
            w_aux=1.0,
            w_foothold=1.4,
            w_vis_sem=1.0,
            w_vis_front=0.8,
            w_moe_bal=0.05,
            w_sym=0.20,
            use_sym_aug=True,
            use_ppo_finetune=True,
            wm_bptt_weight=0.0,
            both_blind_prob=0.10,
            depth_only_blind_prob=0.08,
            odom_only_drop_prob=0.10,
            mid_blackout_prob=0.004,
        )
    elif args.stage == "2c_ppo":
        cfg = MjWarpStudentCfg(
            iterations=args.iterations,
            num_envs=args.num_envs,
            chunk_steps=24,
            epochs=4,
            minibatches=4,
            lr=args.lr if args.lr is not None else 1.0e-4,
            min_lr=2.5e-5,
            use_start_trnet=not args.no_trnet,
            moe_experts=args.moe_experts,
            ada_gt_start=0.0,
            ada_gt_end=0.0,
            beta_start=0.0,
            beta_end=0.0,
            w_dagger=0.28,         # Strong style/pre-lift anchor while precision-annealed Visual PPO unlocks beams & barriers!
            w_tr=2.0,
            w_aux=1.2,
            w_foothold=1.8,
            w_vis_sem=1.4,
            w_vis_front=1.1,
            w_moe_bal=0.05,
            w_sym=0.35,            # Tight closed-loop standing L/R symmetry
            use_sym_aug=True,
            use_ppo_finetune=True,
            ppo_entropy_coef=0.0002,
            ppo_init_std=0.14,
            ppo_min_std=0.06,
            ppo_max_std=0.15,
            ppo_final_max_std=0.075,
            wm_bptt_weight=0.0,
            both_blind_prob=0.07,
            depth_only_blind_prob=0.05,
            odom_only_drop_prob=0.06,
            mid_blackout_prob=0.003,
            ckpt_every=40,
        )
    else:
        cfg = MjWarpStudentCfg(
            iterations=args.iterations,
            num_envs=args.num_envs,
            lr=args.lr if args.lr is not None else 2.0e-4,
            use_start_trnet=not args.no_trnet,
            moe_experts=args.moe_experts,
            ada_gt_start=0.0,
            ada_gt_end=0.0,
            beta_start=0.05,
            beta_end=0.0,
            beta_decay_iters=100,
            w_sym=0.20,
            use_sym_aug=True,
            wm_bptt_weight=args.wm_bptt_weight if args.wm_bptt_weight is not None else 0.0,
            both_blind_prob=0.10,
            depth_only_blind_prob=0.08,
            odom_only_drop_prob=0.10,
            mid_blackout_prob=0.004,
        )

    trainer = MjWarpStudentTrainer(
        sim=sim,
        mdp=mdp,
        teacher=teacher,
        wm=wm,
        cfg=cfg,
        log_dir=args.log_dir,
        warm_start_ckpt=args.warm_start,
        teacher_critic_state=ck.get("critic", None) if args.stage in ("2b_ppo", "2c_ppo") else None,
        device=args.device,
    )
    out_path = trainer.train()
    print(f"[Student-Launch] DONE -> {out_path}", flush=True)


if __name__ == "__main__":
    main()

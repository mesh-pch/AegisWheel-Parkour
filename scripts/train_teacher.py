#!/usr/bin/env python3
"""Launch High-Throughput Native MuJoCo-Warp Stage 1 Teacher PPO Training (Version A or Version B)."""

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
from aegiswheel.mjwarp_tgi.ppo_trainer import MjWarpPPOCfg, MjWarpPPOTrainer
from aegiswheel.mjwarp_tgi.sim_mjwarp import MjWarpParkourSim


def main() -> None:
    ap = argparse.ArgumentParser(description="Train AegisW-16 Stage 1 Teacher on native MuJoCo-Warp GPU PPO")
    ap.add_argument("--num-envs", type=int, default=2048)
    ap.add_argument("--iterations", type=int, default=1200)
    ap.add_argument("--auto-pace", action="store_true")
    ap.add_argument("--move-v-th", type=float, default=0.48)
    ap.add_argument("--pause-prob", type=float, default=0.12)
    ap.add_argument("--warm-start", type=Path, default=None)
    ap.add_argument("--log-dir", type=Path, required=True)
    ap.add_argument("--seed", type=int, default=6601)
    ap.add_argument("--device", type=str, default="cuda:0")
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)

    arena = build_mjwarp_parkour_arena(device=args.device, include_shield_priors=False, seed=42)
    kin = RobotKinematics(arena.model, device=args.device)
    mdp = ParkourMDP(kin, arena.hm, device=args.device, auto_pace=args.auto_pace, move_v_th=args.move_v_th)
    sim = MjWarpParkourSim(
        arena,
        num_envs=args.num_envs,
        device=args.device,
        auto_pace=args.auto_pace,
        move_v_th=args.move_v_th,
        pause_prob=args.pause_prob,
    )
    cfg = MjWarpPPOCfg(iterations=args.iterations, num_envs=args.num_envs)
    trainer = MjWarpPPOTrainer(sim, mdp, cfg, args.log_dir, warm_start_ckpt=args.warm_start, device=args.device)
    out = trainer.train()
    print(f"[MJWarp-PPO] DONE -> {out}", flush=True)


if __name__ == "__main__":
    main()

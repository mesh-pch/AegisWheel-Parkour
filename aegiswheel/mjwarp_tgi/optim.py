"""Muon + AdamW hybrid optimizer & cosine LR schedule (from SuperMimic / Terrain-Grounded Imagination)."""

from __future__ import annotations

import math
import torch
import torch.nn as nn


@torch.no_grad()
def _zeropower_via_newtonschulz5(G: torch.Tensor, steps: int = 5) -> torch.Tensor:
    """Fast orthogonalization via Newton-Schulz quintic iteration (bf16)."""
    a, b, c = (3.4445, -4.7750, 2.0315)
    X = G.bfloat16()
    transposed = X.size(0) > X.size(1)
    if transposed:
        X = X.T
    X = X / (X.norm() + 1e-7)
    for _ in range(steps):
        A = X @ X.T
        B = b * A + c * (A @ A)
        X = a * X + B @ X
    if transposed:
        X = X.T
    return X.to(G.dtype)


class HybridMuonAdam:
    """Applies Muon (orthogonalized momentum) to 2D hidden matrices and AdamW to biases/norms/1D params."""

    def __init__(
        self,
        module: nn.Module,
        lr: float = 2e-4,
        betas: tuple[float, float] = (0.9, 0.95),
        muon_momentum: float = 0.95,
        muon_lr_mult: float = 1.0,
        weight_decay: float = 0.0,
        min_dim: int = 8,
    ):
        self.base_lr = float(lr)
        self.muon_lr_mult = float(muon_lr_mult)
        self.muon_momentum = float(muon_momentum)
        self.weight_decay = float(weight_decay)

        muon_params, adam_params = [], []
        for p in module.parameters():
            if not p.requires_grad:
                continue
            if p.ndim == 2 and min(p.shape) >= min_dim:
                muon_params.append(p)
            else:
                adam_params.append(p)

        self.muon_params = muon_params
        self.muon_buf = [torch.zeros_like(p) for p in muon_params]
        self.adam = torch.optim.AdamW(adam_params, lr=lr, betas=betas, weight_decay=weight_decay) if adam_params else None
        self.cur_lr = float(lr)

    def zero_grad(self, set_to_none: bool = True) -> None:
        for p in self.muon_params:
            p.grad = None if set_to_none else torch.zeros_like(p)
        if self.adam is not None:
            self.adam.zero_grad(set_to_none=set_to_none)

    def set_lr(self, lr: float) -> None:
        self.cur_lr = float(lr)
        if self.adam is not None:
            for g in self.adam.param_groups:
                g["lr"] = self.cur_lr

    @torch.no_grad()
    def step(self) -> None:
        if self.adam is not None:
            self.adam.step()
        lr_m = self.cur_lr * self.muon_lr_mult
        beta = self.muon_momentum
        for p, buf in zip(self.muon_params, self.muon_buf):
            if p.grad is None:
                continue
            g = p.grad
            buf.mul_(beta).add_(g)
            g_nesterov = g + beta * buf
            u = _zeropower_via_newtonschulz5(g_nesterov)
            # RMS-matched Muon step scaling (SuperMimic / TGI)
            scale = 0.2 * math.sqrt(max(p.shape[0], p.shape[1]))
            if self.weight_decay > 0.0:
                p.mul_(1.0 - lr_m * self.weight_decay)
            p.add_(u, alpha=-lr_m * scale)

    def state_dict(self) -> dict:
        return {
            "cur_lr": self.cur_lr,
            "muon_lr_mult": self.muon_lr_mult,
            "muon_buf": [b.cpu() for b in self.muon_buf],
            "adam": self.adam.state_dict() if self.adam is not None else None,
        }

    def load_state_dict(self, sd: dict, device: str) -> None:
        self.cur_lr = float(sd.get("cur_lr", self.base_lr))
        self.muon_lr_mult = float(sd.get("muon_lr_mult", self.muon_lr_mult))
        for b, saved in zip(self.muon_buf, sd["muon_buf"]):
            b.copy_(saved.to(device))
        if self.adam is not None and sd.get("adam") is not None:
            self.adam.load_state_dict(sd["adam"])


def cosine_lr(base_lr: float, it: int, total_iters: int, min_ratio: float = 0.1) -> float:
    u = min(1.0, max(0.0, float(it) / max(1.0, float(total_iters))))
    return base_lr * (min_ratio + 0.5 * (1.0 - min_ratio) * (1.0 + math.cos(math.pi * u)))

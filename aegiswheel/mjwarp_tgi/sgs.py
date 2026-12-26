"""Success-Guided Curriculum Sampler (adapted directly from Terrain-Grounded Imagination / TGI)."""

from __future__ import annotations

import torch


class SuccessGuidedSampler:
    """Adaptive per-(terrain, level) curriculum concentrating rollout budget on the learning frontier."""

    def __init__(
        self,
        n_cfg: int,
        device: str,
        group: torch.Tensor,
        group_prior: torch.Tensor,
        prev: torch.Tensor,
        window: int = 24,
        neighbor: float = 0.25,
        target: float = 0.80,
        give: float = 0.45,
        eps: float = 0.05,
    ):
        self.n_cfg = int(n_cfg)
        self.device = device
        self.group = group.long().to(device)
        self.n_groups = int(group_prior.numel())
        self.group_prior = (group_prior.float() / group_prior.sum().clamp(min=1e-9)).to(device)
        self.prev = prev.long().to(device)
        self.window = int(window)
        self.neighbor = float(neighbor)
        self.target = float(target)
        self.give = float(give)
        self.eps = float(eps)

        self.buf = torch.zeros((n_cfg, window), dtype=torch.float32, device=device)
        self.ptr = torch.zeros(n_cfg, dtype=torch.long, device=device)
        self.count = torch.zeros(n_cfg, dtype=torch.long, device=device)
        self.sr_ema = torch.zeros(n_cfg, dtype=torch.float32, device=device)

    @torch.no_grad()
    def record(self, cfg_ids: torch.Tensor, success: torch.Tensor) -> None:
        if cfg_ids.numel() == 0:
            return
        ids = cfg_ids.long()
        vals = success.float()
        # Handle duplicate ids cleanly via scatter mean into ring buffer
        uniq, inv = torch.unique(ids, return_inverse=True)
        cnt = torch.bincount(inv, minlength=uniq.numel()).float().clamp(min=1.0)
        mean_val = torch.zeros(uniq.numel(), device=self.device).scatter_add_(0, inv, vals) / cnt
        p = self.ptr[uniq]
        self.buf[uniq, p] = mean_val
        self.ptr[uniq] = (p + 1) % self.window
        self.count[uniq] = (self.count[uniq] + 1).clamp(max=self.window)
        self.sr_ema[uniq] = self.buf[uniq].sum(dim=-1) / self.count[uniq].float().clamp(min=1.0)

    @torch.no_grad()
    def success_rate(self) -> torch.Tensor:
        return self.sr_ema

    @torch.no_grad()
    def probs(self) -> torch.Tensor:
        sr = self.sr_ema
        has_prev = self.prev >= 0
        prev_sr = torch.where(has_prev, sr[self.prev.clamp(min=0)], torch.ones_like(sr))
        # Frontier score: focus heavily on Level 0 until unlocked, then cascade cleanly 0 -> 1 -> 2 -> 3 -> 4!
        unlock = torch.where(has_prev, torch.clamp(prev_sr / max(self.target * 0.65, 0.2), 0.02, 1.0), torch.ones_like(sr))
        need = torch.clamp(self.target - sr, min=0.04) + self.neighbor * (1.0 - sr)
        raw_w = unlock * need + 0.015

        # Reattribute spare share from mastered groups to harder groups (matching TGI!)
        g_solved = torch.zeros(self.n_groups, device=self.device)
        for g in range(self.n_groups):
            m = self.group == g
            if m.any():
                g_solved[g] = sr[m].mean()
        active_g = (self.group_prior > 0.0).float()
        spare = self.group_prior * self.give * torch.clamp(g_solved / max(self.target, 0.1), 0.0, 1.0)
        unsolved = active_g * torch.clamp(1.0 - g_solved, min=0.05)
        g_share = (self.group_prior - spare) + spare.sum() * (unsolved / unsolved.sum().clamp(min=1e-9))

        p_cfg = torch.zeros(self.n_cfg, device=self.device)
        for g in range(self.n_groups):
            m = self.group == g
            if m.any():
                wg = raw_w[m]
                p_cfg[m] = g_share[g] * (wg / wg.sum().clamp(min=1e-9))
        return p_cfg / p_cfg.sum().clamp(min=1e-9)

    @torch.no_grad()
    def sample(self, n: int) -> torch.Tensor:
        return torch.multinomial(self.probs(), n, replacement=True)

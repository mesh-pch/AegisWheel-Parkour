"""Physically realistic stereo flying-pixel augmentation & edge-preserving despeckle filter.

Addresses real-world stereo depth artifacts on hollow stairs, thin 2 cm rodent barriers,
and 30 cm gap edges:
1. ``StereoFlyingPixelAugmentor`` (GPU batched, used during Student training):
   - Edge-discontinuity flying pixels (interpolated foreground/background ghost depths at
     sharp depth jumps like hollow stair edges, thin rodent barriers, and gap rims).
   - Isolated random flying speckles (sudden near false obstacles & far dropouts, 1x1 & 2x2).
   - Small specular / textureless dropout patches (e.g., shiny metal hollow treads / baffles).
   - Distance-dependent stereo disparity quantization/noise (``sigma_Z ~ Z^2 / (f * b)``).
   - Far-left stereo matching occlusion strip (non-overlapping left-camera margin).
2. ``despeckle_depth_torch`` / ``despeckle_depth_numpy`` (edge-preserving flying-pixel filter):
   - Uses a fast 3x3 median-deviation outlier check: pixels deviating > ``jump_thresh_m``
     from their 3x3 neighborhood median are replaced by the median (eliminates isolated
     flying points & 1-pixel edge bridges WITHOUT blurring flat treads or erasing 2 cm barriers).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
import torch.nn.functional as F


@dataclass
class StereoArtifactsCfg:
    """Realistic stereo flying-pixel & noise augmentation parameters for Student training."""

    enabled: bool = True
    # 1. Edge-discontinuity flying pixels (hollow stair edges, thin barriers, gap rims)
    edge_grad_thresh_m: float = 0.22        # Depth jump triggering edge-artifact candidacy
    edge_flying_prob: float = 0.25          # Fraction of sharp-edge pixels corrupted into flying pixels
    edge_dropout_ratio: float = 0.35        # Among corrupted edge pixels, fraction dropped to invalid vs interpolated
    # 2. Isolated random flying speckles (false close spikes + far dropouts)
    speckle_prob_range: tuple[float, float] = (0.002, 0.015)  # 0.2% - 1.5% pixels per frame
    speckle_cluster_prob: float = 0.002     # Occasional 2x2 flying-pixel clusters
    speckle_near_min_m: float = 0.18
    speckle_near_max_m: float = 1.40
    # 3. Specular / textureless small dropout holes
    max_dropout_patches: int = 3
    patch_size_range: tuple[int, int] = (2, 5)
    # 4. Quadratic stereo disparity noise + real-robot >1.5 m heavy-tail noise & jump spikes
    #    (typical stereo range noise profile: <1.5 m 1-5 mm; >1.5 m median 24 mm + ~10% pixels >0.20 m jumps!)
    disparity_noise_px_range: tuple[float, float] = (0.05, 0.38)
    far_range_thresh_m: float = 1.50
    far_range_noise_m: float = 0.025
    far_range_jump_prob: float = 0.08
    far_range_jump_range_m: tuple[float, float] = (0.20, 0.55)
    # 5. Far-left stereo occlusion blind margin (columns at 48x64 resolution)
    left_margin_cols_range: tuple[int, int] = (0, 3)
    # Optional edge-preserving despeckle filter applied to depth BEFORE feeding LocalOdomTerrainMemory
    apply_despeckle_for_memory: bool = True
    despeckle_jump_thresh_m: float = 0.18


@torch.no_grad()
def despeckle_depth_torch(
    depth_m: torch.Tensor,
    jump_thresh_m: float = 0.18,
    depth_min_m: float = 0.15,
    depth_max_m: float = 3.00,
) -> torch.Tensor:
    """Fast GPU 3x3 edge-preserving flying-pixel rejection on ``(N, H, W)`` metric depth [m].

    Replaces isolated flying pixels (and invalid ``<= 0`` / non-finite values) whose value
    deviates from the 3x3 spatial median by more than ``jump_thresh_m``, while preserving
    genuine step edges (stairs, thin rodent barriers, gap cliffs).
    """
    orig_ndim = depth_m.ndim
    if orig_ndim == 2:
        x = depth_m.unsqueeze(0).unsqueeze(0)
    elif orig_ndim == 3:
        x = depth_m.unsqueeze(1)
    else:
        x = depth_m

    invalid = (~torch.isfinite(x)) | (x <= 0.0)
    x_clean = torch.where(invalid, torch.full_like(x, depth_max_m), x).clamp(depth_min_m, depth_max_m)

    # Extract 3x3 neighborhoods: (N, 9, H, W)
    padded = F.pad(x_clean, (1, 1, 1, 1), mode="replicate")
    patches = padded.unfold(2, 3, 1).unfold(3, 3, 1)  # (N, 1, H, W, 3, 3)
    patches = patches.reshape(x_clean.shape[0], x_clean.shape[1], x_clean.shape[2], x_clean.shape[3], 9)
    med = patches.median(dim=-1).values

    # Only replace pixels that are outliers relative to their 3x3 median (edge-preserving!)
    is_outlier = invalid | (torch.abs(x_clean - med) > jump_thresh_m)
    out = torch.where(is_outlier, med, x_clean)

    if orig_ndim == 2:
        return out[0, 0]
    if orig_ndim == 3:
        return out[:, 0]
    return out


def despeckle_depth_numpy(
    depth_m: np.ndarray,
    jump_thresh_m: float = 0.18,
    depth_min_m: float = 0.15,
    depth_max_m: float = 3.00,
) -> np.ndarray:
    """CPU/NumPy exact counterpart of ``despeckle_depth_torch`` for ``(H, W)`` float32 depth."""
    import cv2

    d = np.asarray(depth_m, dtype=np.float32).copy()
    invalid = (~np.isfinite(d)) | (d <= 0.0)
    d[invalid] = depth_max_m
    np.clip(d, depth_min_m, depth_max_m, out=d)

    med = cv2.medianBlur(d, 3)
    is_outlier = invalid | (np.abs(d - med) > jump_thresh_m)
    d[is_outlier] = med[is_outlier]
    return d


class StereoFlyingPixelAugmentor:
    """GPU batched stereo flying-pixel & artifact simulator for Student training."""

    def __init__(
        self,
        fx_stereo_640: float = 264.97,
        baseline_m: float = 0.0999,
        depth_min_m: float = 0.15,
        depth_max_m: float = 3.00,
        cfg: StereoArtifactsCfg | None = None,
    ) -> None:
        self.cfg = cfg or StereoArtifactsCfg()
        self.fx_b = float(fx_stereo_640 * baseline_m)
        self.depth_min_m = float(depth_min_m)
        self.depth_max_m = float(depth_max_m)

    @torch.no_grad()
    def __call__(self, clean_depth_m: torch.Tensor) -> torch.Tensor:
        """Inject realistic stereo flying pixels & artifacts onto ``(N, H, W)`` clean metric depth [m]."""
        if not self.cfg.enabled:
            return clean_depth_m

        cfg = self.cfg
        N, H, W = clean_depth_m.shape
        device = clean_depth_m.device
        d = clean_depth_m.clone().clamp(self.depth_min_m, self.depth_max_m)

        # --- 1. Quadratic stereo disparity noise (sigma_Z ~ Z^2 / (f*b)) + real >1.5 m heavy-tail jumps ---
        sigma_d = torch.empty((N, 1, 1), device=device).uniform_(*cfg.disparity_noise_px_range)
        disp = self.fx_b / d.clamp_min(self.depth_min_m)
        disp_noisy = (disp + torch.randn_like(disp) * sigma_d).clamp_min(self.fx_b / self.depth_max_m)
        d = (self.fx_b / disp_noisy).clamp(self.depth_min_m, self.depth_max_m)
        if cfg.far_range_noise_m > 0.0 or cfg.far_range_jump_prob > 0.0:
            is_far = (d > cfg.far_range_thresh_m) & (d < self.depth_max_m - 0.02)
            if is_far.any():
                if cfg.far_range_noise_m > 0.0:
                    d = torch.where(is_far, d + torch.randn_like(d) * cfg.far_range_noise_m, d)
                if cfg.far_range_jump_prob > 0.0:
                    far_jump = is_far & (torch.rand((N, H, W), device=device) < cfg.far_range_jump_prob)
                    if far_jump.any():
                        j_lo, j_hi = cfg.far_range_jump_range_m
                        j_mag = torch.empty((N, H, W), device=device).uniform_(j_lo, j_hi)
                        j_sign = torch.where(torch.rand((N, H, W), device=device) < 0.5, 1.0, -1.0)
                        d = torch.where(far_jump, d + j_sign * j_mag, d)
                d = d.clamp(self.depth_min_m, self.depth_max_m)

        # --- 2. Edge-discontinuity flying pixels (hollow stair edges, thin barriers, gap rims) ---
        padded = F.pad(d.unsqueeze(1), (1, 1, 1, 1), mode="replicate")
        local_max = F.max_pool2d(padded, kernel_size=3, stride=1).squeeze(1)
        local_min = -F.max_pool2d(-padded, kernel_size=3, stride=1).squeeze(1)
        grad = local_max - local_min
        is_edge = grad > cfg.edge_grad_thresh_m

        u_edge = torch.rand((N, H, W), device=device)
        corrupt_edge = is_edge & (u_edge < cfg.edge_flying_prob)
        if corrupt_edge.any():
            # Blend randomly between foreground local_min and background local_max -> mid-air flying pixel!
            alpha = torch.rand((N, H, W), device=device)
            interp_val = local_min + alpha * (local_max - local_min)
            # Some edge pixels drop out to invalid (0 -> depth_max) instead of floating mid-air
            drop_mask = torch.rand((N, H, W), device=device) < cfg.edge_dropout_ratio
            edge_val = torch.where(drop_mask, torch.full_like(d, self.depth_max_m), interp_val)
            d = torch.where(corrupt_edge, edge_val, d)

        # --- 3. Isolated flying speckles (false close spikes + far dropouts) ---
        p_speckle = torch.empty((N, 1, 1), device=device).uniform_(*cfg.speckle_prob_range)
        u_sp = torch.rand((N, H, W), device=device)
        is_speckle = u_sp < p_speckle
        if is_speckle.any():
            # 60% false close flying points (hardest case: phantom obstacle!), 40% far dropouts
            is_near_fly = torch.rand((N, H, W), device=device) < 0.60
            near_vals = torch.empty((N, H, W), device=device).uniform_(
                cfg.speckle_near_min_m, cfg.speckle_near_max_m
            )
            sp_vals = torch.where(is_near_fly, near_vals, torch.full_like(d, self.depth_max_m))
            d = torch.where(is_speckle, sp_vals, d)

        # Occasional 2x2 flying-pixel clusters (survive naive 1-px filters if not despeckled properly!)
        if cfg.speckle_cluster_prob > 0.0 and H >= 4 and W >= 4:
            seeds = (torch.rand((N, 1, H // 2, W // 2), device=device) < cfg.speckle_cluster_prob).float()
            clusters = F.interpolate(seeds, size=(H, W), mode="nearest").squeeze(1) > 0.5
            if clusters.any():
                c_vals = torch.empty((N, H, W), device=device).uniform_(
                    cfg.speckle_near_min_m, self.depth_max_m
                )
                d = torch.where(clusters, c_vals, d)

        # --- 4. Small specular / textureless dropout patches ---
        if cfg.max_dropout_patches > 0:
            n_patches = int(torch.randint(0, cfg.max_dropout_patches + 1, (1,), device=device).item())
            lo_s, hi_s = cfg.patch_size_range
            for _ in range(n_patches):
                ph = int(torch.randint(lo_s, hi_s + 1, (1,)).item())
                pw = int(torch.randint(lo_s, hi_s + 1, (1,)).item())
                y0 = int(torch.randint(0, max(1, H - ph), (1,)).item())
                x0 = int(torch.randint(0, max(1, W - pw), (1,)).item())
                env_mask = (torch.rand(N, device=device) < 0.4).view(N, 1, 1)
                patch_view = d[:, y0 : y0 + ph, x0 : x0 + pw]
                d[:, y0 : y0 + ph, x0 : x0 + pw] = torch.where(
                    env_mask, torch.full_like(patch_view, self.depth_max_m), patch_view
                )

        # --- 5. Far-left stereo matching occlusion margin ---
        lo_m, hi_m = cfg.left_margin_cols_range
        if hi_m > 0:
            margin_cols = torch.randint(lo_m, hi_m + 1, (N, 1, 1), device=device)
            col_idx = torch.arange(W, device=device).view(1, 1, W)
            left_mask = col_idx < margin_cols
            d = torch.where(left_mask, torch.full_like(d, self.depth_max_m), d)

        return d

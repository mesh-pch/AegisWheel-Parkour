"""Differentiable 3D Multi-Layer Terrain Field & HeightMap for AegisW-16 Parkour.

Extends Terrain-Grounded Imagination's 2.5D ``GeometryField`` to true 3D multi-layer parkour:
  1. Floor/obstacle column layer ``floor_z(x, y)`` (solid stairs, risers, walls, 3 cm rodent barriers,
     20/25/30 cm balance beams over -0.85 m pits, irregular plum-blossom piles, 65 cm bumpy platforms).
  2. Overhead ceiling slab layer ``ceil_under_z(x, y), ceil_top_z(x, y)`` (44-50 cm low-clearance
     crawl tunnels & beams -> exact differentiable SDF & downward/front-lip normal on robot forehead!).
  3. Multi-hit top/under/hidden arrays for exact privileged scans AND Stage 2 formalized foothold labels!
  4. Smooth support field ``support(x, y) in [0, 1]`` pulling feet cleanly onto narrow beams & piles.
"""

from __future__ import annotations

import numpy as np
from scipy.ndimage import distance_transform_edt
import torch
import torch.nn.functional as F


class HeightMap3D:
    """GPU 2D multi-layer terrain grid with bilinear & nearest queries + smooth support & impassable shield fields."""

    def __init__(
        self,
        floor_z: torch.Tensor,
        top_z: torch.Tensor,
        under_z: torch.Tensor,
        hidden_z: torch.Tensor,
        ceil_under_z: torch.Tensor,
        ceil_top_z: torch.Tensor,
        origin_xy: tuple[float, float],
        res: float,
        imp_mask: torch.Tensor | None = None,
    ):
        self.floor_z = floor_z.contiguous()            # (NX, NY) main walkable floor (under tunnels = 0.0)
        self.top_z = top_z.contiguous()                # (NX, NY) highest surface (on tunnels = roof top)
        self.under_z = under_z.contiguous()            # (NX, NY) underside of top slab (hollow tread / roof)
        self.hidden_z = hidden_z.contiguous()          # (NX, NY) support surface beneath underside
        self.ceil_under_z = ceil_under_z.contiguous()  # (NX, NY) +10.0 if no overhead ceiling, else underside z
        self.ceil_top_z = ceil_top_z.contiguous()      # (NX, NY) -10.0 if no overhead ceiling, else roof top z
        self.nx, self.ny = floor_z.shape
        self.ox, self.oy = float(origin_xy[0]), float(origin_xy[1])
        self.res = float(res)
        self.support: torch.Tensor | None = None
        if imp_mask is None:
            self.imp_mask = torch.zeros_like(self.floor_z)
            self.imp_dist = torch.full_like(self.floor_z, 3.0)
        else:
            self.imp_mask = imp_mask.float().contiguous()
            m_np = (self.imp_mask.detach().cpu().numpy() > 0.5)
            if np.any(m_np):
                d_np = np.minimum(distance_transform_edt(~m_np).astype(np.float32) * self.res, 3.0)
            else:
                d_np = np.full((self.nx, self.ny), 3.0, dtype=np.float32)
            self.imp_dist = torch.from_numpy(d_np).to(self.floor_z.device).contiguous()

    def _bilinear(self, grid: torch.Tensor, xy: torch.Tensor) -> torch.Tensor:
        xy = torch.nan_to_num(xy, nan=0.0, posinf=0.0, neginf=0.0)
        u = ((xy[..., 0] - self.ox) / self.res).clamp(0.0, self.nx - 1.001)
        v = ((xy[..., 1] - self.oy) / self.res).clamp(0.0, self.ny - 1.001)
        i0 = u.floor().long().clamp(0, self.nx - 1)
        j0 = v.floor().long().clamp(0, self.ny - 1)
        du = u - i0.float()
        dv = v - j0.float()
        i1 = (i0 + 1).clamp(max=self.nx - 1)
        j1 = (j0 + 1).clamp(max=self.ny - 1)
        g00 = grid[i0, j0]
        g10 = grid[i1, j0]
        g01 = grid[i0, j1]
        g11 = grid[i1, j1]
        return (1 - du) * (1 - dv) * g00 + du * (1 - dv) * g10 + (1 - du) * dv * g01 + du * dv * g11

    def _nearest(self, grid: torch.Tensor, xy: torch.Tensor) -> torch.Tensor:
        xy = torch.nan_to_num(xy, nan=0.0, posinf=0.0, neginf=0.0)
        i = ((xy[..., 0] - self.ox) / self.res).round().long().clamp(0, self.nx - 1)
        j = ((xy[..., 1] - self.oy) / self.res).round().long().clamp(0, self.ny - 1)
        return grid[i, j]

    def query(self, xy: torch.Tensor) -> torch.Tensor:
        """Differentiable bilinear floor height query."""
        return self._bilinear(self.floor_z, xy)

    def query_nearest(self, xy: torch.Tensor) -> torch.Tensor:
        return self._nearest(self.floor_z, xy)

    def query_multihit_nearest(self, xy: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        i = ((xy[..., 0] - self.ox) / self.res).round().long().clamp(0, self.nx - 1)
        j = ((xy[..., 1] - self.oy) / self.res).round().long().clamp(0, self.ny - 1)
        return self.top_z[i, j], self.under_z[i, j], self.hidden_z[i, j]

    def query_ceil_under(self, xy: torch.Tensor) -> torch.Tensor:
        return self._nearest(self.ceil_under_z, xy)

    @torch.no_grad()
    def build_support_field(self, window: float = 0.45, hole_depth: float = 0.20, sigma: float = 0.08) -> None:
        """Smooth support indicator in [0, 1] (0 in pits/gaps, 1 centered on solid decks/beams/piles)."""
        r = max(1, int(round(window / self.res)))
        k = 2 * r + 1
        h4 = self.floor_z.unsqueeze(0).unsqueeze(0)
        local_top = F.max_pool2d(h4, kernel_size=k, stride=1, padding=r).squeeze(0).squeeze(0)
        solid = (self.floor_z > (local_top - hole_depth)).float()
        # Gaussian blur so gradient pulls feet toward beam / pile centers!
        rs = max(1, int(round(2.5 * sigma / self.res)))
        xs = torch.arange(-rs, rs + 1, device=self.floor_z.device, dtype=torch.float32) * self.res
        g1 = torch.exp(-0.5 * (xs / sigma) ** 2)
        g1 = g1 / g1.sum()
        s4 = solid.unsqueeze(0).unsqueeze(0)
        s4 = F.conv2d(F.pad(s4, (rs, rs, 0, 0), mode="replicate"), g1.view(1, 1, 1, -1))
        s4 = F.conv2d(F.pad(s4, (0, 0, rs, rs), mode="replicate"), g1.view(1, 1, -1, 1))
        self.support = (s4.squeeze(0).squeeze(0) * solid).clamp(0.0, 1.0).contiguous()

    def query_support(self, xy: torch.Tensor) -> torch.Tensor:
        assert self.support is not None
        return self._bilinear(self.support, xy)

    def query_impassable_dist(self, xy: torch.Tensor) -> torch.Tensor:
        """Differentiable 2D Euclidean distance [m] to nearest impassable wall/pillar (capped at 3.0 m)."""
        return self._bilinear(self.imp_dist, xy)

    def query_impassable_mask(self, xy: torch.Tensor) -> torch.Tensor:
        """Nearest binary impassable obstacle indicator in {0.0, 1.0}."""
        return self._nearest(self.imp_mask, xy)


class GeometryField3D:
    """Differentiable 3D signed distance field for BOTH floor obstacles AND overhead ceilings.

    Selects the nearest column/slab without gradient over a local window, then recomputes the
    exact box distance with gradient w.r.t. 3D point ``x``.
    """

    def __init__(self, hm: HeightMap3D, window: int = 3, clip: float = 0.60):
        self.hm = hm
        self.h = hm.floor_z
        self.cu = hm.ceil_under_z
        self.ct = hm.ceil_top_z
        self.nx, self.ny = hm.nx, hm.ny
        self.ox, self.oy = hm.ox, hm.oy
        self.res = hm.res
        self.clip = float(clip)
        k = torch.arange(-window, window + 1, device=hm.floor_z.device)
        di, dj = torch.meshgrid(k, k, indexing="ij")
        self.di = di.flatten()
        self.dj = dj.flatten()

    def _floor_column(self, x: torch.Tensor, i: torch.Tensor, j: torch.Tensor):
        half = 0.5 * self.res
        ex = x[..., 0] - (self.ox + i.float() * self.res)
        ey = x[..., 1] - (self.oy + j.float() * self.res)
        dx = torch.relu(ex.abs() - half)
        dy = torch.relu(ey.abs() - half)
        dz = x[..., 2] - self.h[i.clamp(0, self.nx - 1), j.clamp(0, self.ny - 1)]
        lat2 = dx * dx + dy * dy
        above = dz > 0
        beside = (~above) & (lat2 > 0)
        d_out = torch.sqrt(lat2 + torch.relu(dz) ** 2 + 1e-12)
        d = torch.where(above, d_out, torch.where(beside, torch.sqrt(lat2 + 1e-12), dz))
        return d, (ex, ey, dx, dy, dz, above, beside)

    def _ceil_slab(self, x: torch.Tensor, i: torch.Tensor, j: torch.Tensor):
        """Signed distance from point x to floating ceiling slab box [cu, ct] at column (i, j)."""
        ic = i.clamp(0, self.nx - 1)
        jc = j.clamp(0, self.ny - 1)
        cu = self.cu[ic, jc]
        ct = self.ct[ic, jc]
        has_c = cu < 5.0
        half = 0.5 * self.res
        ex = x[..., 0] - (self.ox + i.float() * self.res)
        ey = x[..., 1] - (self.oy + j.float() * self.res)
        dx = torch.relu(ex.abs() - half)
        dy = torch.relu(ey.abs() - half)
        cz = 0.5 * (cu + ct)
        hz = 0.5 * (ct - cu).clamp(min=0.01)
        ez = x[..., 2] - cz
        dz_out = torch.relu(ez.abs() - hz)
        outside = (dx > 0) | (dy > 0) | (dz_out > 0)
        d_out = torch.sqrt(dx * dx + dy * dy + dz_out * dz_out + 1e-12)
        # Inside slab: negative distance to underside (pushes robot DOWN out of ceiling!)
        d_in = torch.maximum(cu - x[..., 2], torch.maximum(ex.abs() - half, ey.abs() - half))
        d = torch.where(has_c, torch.where(outside, d_out, d_in), torch.full_like(d_out, 5.0))
        return d, (ex, ey, ez, dx, dy, dz_out, has_c, outside)

    def query(self, x: torch.Tensor, normal: bool = False):
        xd = torch.nan_to_num(x.detach(), nan=0.0, posinf=0.0, neginf=0.0)
        i0 = ((xd[..., 0] - self.ox) / self.res).round().long().clamp(0, self.nx - 1)
        j0 = ((xd[..., 1] - self.oy) / self.res).round().long().clamp(0, self.ny - 1)
        with torch.no_grad():
            I = i0.unsqueeze(-1) + self.di
            J = j0.unsqueeze(-1) + self.dj
            df_all, _ = self._floor_column(xd.unsqueeze(-2), I, J)
            bf = df_all.argmin(-1, keepdim=True)
            fi, fj = I.gather(-1, bf).squeeze(-1), J.gather(-1, bf).squeeze(-1)

            dc_all, _ = self._ceil_slab(xd.unsqueeze(-2), I, J)
            bc = dc_all.argmin(-1, keepdim=True)
            ci, cj = I.gather(-1, bc).squeeze(-1), J.gather(-1, bc).squeeze(-1)

        df, (ex, ey, dx, dy, dz, above, beside) = self._floor_column(x, fi, fj)
        dc, (cex, cey, cez, cdx, cdy, cdz, chas, cout) = self._ceil_slab(x, ci, cj)
        use_ceil = chas & (dc.detach() < df.detach())
        d = torch.where(use_ceil, dc, df)

        if not normal:
            return d.clamp(max=self.clip)

        with torch.no_grad():
            # Floor outward normal
            sx, sy = torch.sign(ex) * dx, torch.sign(ey) * dy
            up = torch.stack((torch.zeros_like(df), torch.zeros_like(df), torch.ones_like(df)), -1)
            n_out = torch.stack((sx, sy, torch.relu(dz)), -1)
            n_side = torch.stack((sx, sy, torch.zeros_like(df)), -1)
            nf = torch.where(above.unsqueeze(-1), n_out, torch.where(beside.unsqueeze(-1), n_side, up))
            nf = nf / nf.norm(dim=-1, keepdim=True).clamp(min=1e-9)

            # Ceiling outward normal (points DOWN -z under roof, and -x/+x at front/back lip!)
            csx, csy, csz = torch.sign(cex) * cdx, torch.sign(cey) * cdy, torch.sign(cez) * cdz
            down = torch.stack((torch.zeros_like(dc), torch.zeros_like(dc), -torch.ones_like(dc)), -1)
            nc_out = torch.stack((csx, csy, csz), -1)
            nc = torch.where(cout.unsqueeze(-1), nc_out, down)
            nc = nc / nc.norm(dim=-1, keepdim=True).clamp(min=1e-9)

            n = torch.where(use_ceil.unsqueeze(-1), nc, nf)

        return d.clamp(max=self.clip), n

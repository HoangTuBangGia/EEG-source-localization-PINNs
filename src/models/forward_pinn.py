"""
Physics-Informed Neural Network for the EEG forward problem
in a 3-layer concentric spherical head model.

Approach: Data-driven PINN with physics regularisation.
  - The network directly predicts φ (no singular decomposition).
  - Electrode data from the analytical solution drives learning.
  - PDE + BCs serve as physics regularisation.

This avoids the φ_∞ decomposition problem where the infinite-medium
potential has completely wrong magnitude for bounded geometry.

Architecture: Multi-network (one sub-network per layer) to handle
the discontinuity in ∂φ/∂r at layer interfaces.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import numpy as np
from pathlib import Path


class SubNet(nn.Module):
    """MLP sub-network for one spherical layer."""

    def __init__(self, layers: list[int], act: str = "tanh"):
        super().__init__()
        act_map = {"tanh": nn.Tanh, "gelu": nn.GELU}
        seq = []
        d_in = 3
        for h in layers:
            seq += [nn.Linear(d_in, h), act_map[act]()]
            d_in = h
        seq.append(nn.Linear(d_in, 1))
        self.net = nn.Sequential(*seq)
        for m in self.net:
            if isinstance(m, nn.Linear):
                nn.init.xavier_normal_(m.weight)
                nn.init.zeros_(m.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


# ── helpers ──────────────────────────────────────────────────────────────

def _grad(y: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
    return torch.autograd.grad(
        y, x, grad_outputs=torch.ones_like(y), create_graph=True
    )[0]


def _laplacian(y: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
    g = _grad(y, x)
    lap = torch.zeros(len(x), 1, device=x.device)
    for i in range(3):
        gi = torch.autograd.grad(
            g[:, i], x, grad_outputs=torch.ones_like(g[:, i]), create_graph=True
        )[0][:, i : i + 1]
        lap = lap + gi
    return lap


def _radial_deriv(y: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
    g = _grad(y, x)
    r = torch.norm(x, dim=1, keepdim=True).clamp(min=1e-8)
    return (g * x / r).sum(dim=1, keepdim=True)


# ── Trainer ──────────────────────────────────────────────────────────────

class ForwardPINNTrainer:
    """Data-driven PINN with physics regularisation for EEG forward problem."""

    def __init__(
        self,
        radii: np.ndarray,
        conductivities: np.ndarray,
        r_dipole: np.ndarray,
        q_dipole: np.ndarray,
        device: str = "cuda" if torch.cuda.is_available() else "cpu",
        hidden_layers: list[int] | None = None,
        lr: float = 1e-3,
    ):
        self.dev = torch.device(device)
        self.radii = np.asarray(radii, dtype=np.float64)
        self.sigma = np.asarray(conductivities, dtype=np.float64)
        self.K = len(radii)

        self.r_dip = torch.tensor(r_dipole, dtype=torch.float32, device=self.dev)
        self.q_dip = torch.tensor(q_dipole, dtype=torch.float32, device=self.dev)

        hl = hidden_layers or [64, 64, 64]
        self.nets = nn.ModuleList([SubNet(hl) for _ in range(self.K)]).to(self.dev)

        self.opt = torch.optim.Adam(self.nets.parameters(), lr=lr)
        self.sched = torch.optim.lr_scheduler.CosineAnnealingLR(
            self.opt, T_max=5000, eta_min=1e-6
        )
        self.hist: dict[str, list[float]] = {
            k: [] for k in ("total", "pde", "bc_pot", "bc_flux", "data")
        }
        # normalisation scale (set from data)
        self.phi_scale: float = 1.0

    # ── sampling ──

    def _sample(self, n_int: int, n_bc: int):
        rng = np.random.default_rng(seed=42)
        n_per = max(n_int // self.K, 100)
        n_pb = max(n_bc // self.K, 50)
        interior: dict[int, torch.Tensor] = {}
        boundary: dict[int, torch.Tensor] = {}

        for k in range(self.K):
            # interior
            ri = self.radii[k - 1] if k > 0 else 0.02
            ro = self.radii[k]
            r = (rng.uniform(ri**3, ro**3, n_per)) ** (1 / 3)
            th = np.arccos(1 - 2 * rng.uniform(size=n_per))
            ph = rng.uniform(0, 2 * np.pi, n_per)
            xyz = np.column_stack([
                r * np.sin(th) * np.cos(ph),
                r * np.sin(th) * np.sin(ph),
                r * np.cos(th),
            ])
            interior[k] = torch.tensor(xyz, dtype=torch.float32, device=self.dev)

            # boundary at r = radii[k]
            rk = self.radii[k]
            th = np.arccos(1 - 2 * rng.uniform(size=n_pb))
            ph = rng.uniform(0, 2 * np.pi, n_pb)
            xyz = np.column_stack([
                rk * np.sin(th) * np.cos(ph),
                rk * np.sin(th) * np.sin(ph),
                rk * np.cos(th),
            ])
            boundary[k] = torch.tensor(xyz, dtype=torch.float32, device=self.dev)

        return interior, boundary

    # ── train step ──

    def train_step(
        self,
        n_int: int,
        n_bc: int,
        phi_data_t: torch.Tensor,
        xyz_data_t: torch.Tensor,
        w: dict[str, float],
    ) -> dict[str, float]:
        self.nets.train()
        self.opt.zero_grad()
        interior, boundary = self._sample(n_int, n_bc)

        # 1) PDE:  ∇²φₖ = 0  in each region (away from dipole)
        #    Since σ is constant per layer:  σₖ∇²φ = 0  ⟹  ∇²φ = 0
        loss_pde = torch.tensor(0.0, device=self.dev)
        for k in range(self.K):
            x = interior[k].requires_grad_(True)
            phi_k = self.nets[k](x)
            lap = _laplacian(phi_k, x)
            loss_pde = loss_pde + torch.mean(lap**2)

        # 2) Interface BCs  (k = 0..K-2: at r = radii[k])
        loss_pot = torch.tensor(0.0, device=self.dev)
        loss_flux = torch.tensor(0.0, device=self.dev)

        for k in range(self.K - 1):
            p = boundary[k].requires_grad_(True)
            phi_in = self.nets[k](p)
            phi_out = self.nets[k + 1](p)

            #  a) potential continuity
            loss_pot = loss_pot + torch.mean((phi_in - phi_out)**2)

            #  b) normal current continuity  σₖ ∂φₖ/∂r = σₖ₊₁ ∂φₖ₊₁/∂r
            dr_in = _radial_deriv(phi_in, p)
            p2 = boundary[k].detach().clone().requires_grad_(True)
            phi_out2 = self.nets[k + 1](p2)
            dr_out = _radial_deriv(phi_out2, p2)
            loss_flux = loss_flux + torch.mean(
                (self.sigma[k] * dr_in - self.sigma[k + 1] * dr_out)**2
            )

        # 3) Outer Neumann:  ∂φ/∂n = 0
        p_out = boundary[self.K - 1].requires_grad_(True)
        phi_surf = self.nets[self.K - 1](p_out)
        dr_surf = _radial_deriv(phi_surf, p_out)
        loss_flux = loss_flux + torch.mean(dr_surf**2)

        # 4) Data fitting (electrodes on outermost layer)
        phi_pred = self.nets[self.K - 1](xyz_data_t)
        loss_data = torch.mean((phi_pred - phi_data_t)**2)

        # total
        loss = (w["pde"] * loss_pde + w["pot"] * loss_pot
                + w["flux"] * loss_flux + w["data"] * loss_data)
        loss.backward()
        nn.utils.clip_grad_norm_(self.nets.parameters(), 1.0)
        self.opt.step()
        self.sched.step()

        out = {
            "total": loss.item(),
            "pde": loss_pde.item(),
            "bc_pot": loss_pot.item(),
            "bc_flux": loss_flux.item(),
            "data": loss_data.item(),
        }
        for k2, v in out.items():
            self.hist[k2].append(v)
        return out

    # ── high-level ──

    def train_loop(
        self,
        n_epochs: int = 5000,
        n_int: int = 3000,
        n_bc: int = 900,
        phi_data: np.ndarray | None = None,
        xyz_data: np.ndarray | None = None,
        w_pde: float = 0.1,
        w_pot: float = 1.0,
        w_flux: float = 1.0,
        w_data: float = 100.0,
        print_every: int = 500,
    ) -> dict:
        if phi_data is None or xyz_data is None:
            raise ValueError("Data (phi_data, xyz_data) is required for this PINN approach.")

        # normalise potentials so data loss and physics losses are comparable
        self.phi_scale = float(np.max(np.abs(phi_data))) + 1e-30
        phi_norm = phi_data / self.phi_scale

        pd = torch.tensor(phi_norm.reshape(-1, 1), dtype=torch.float32, device=self.dev)
        xd = torch.tensor(xyz_data, dtype=torch.float32, device=self.dev)

        weights = {"pde": w_pde, "pot": w_pot, "flux": w_flux, "data": w_data}

        for ep in range(n_epochs):
            L = self.train_step(n_int, n_bc, pd, xd, weights)
            if (ep + 1) % print_every == 0:
                lr = self.opt.param_groups[0]["lr"]
                print(
                    f"Epoch {ep+1:5d} | "
                    f"Tot {L['total']:.3e}  PDE {L['pde']:.3e}  "
                    f"Pot {L['bc_pot']:.3e}  Flux {L['bc_flux']:.3e}  "
                    f"Data {L['data']:.3e}  LR {lr:.2e}"
                )
        return self.hist

    def predict(self, xyz: np.ndarray) -> np.ndarray:
        """Predict potentials (de-normalised back to Volts)."""
        self.nets.eval()
        with torch.no_grad():
            xt = torch.tensor(xyz, dtype=torch.float32, device=self.dev)
            r = torch.norm(xt, dim=1)
            phi = torch.zeros(len(xt), 1, device=self.dev)
            for k in range(self.K):
                ri = self.radii[k - 1] if k > 0 else 0.0
                ro = self.radii[k]
                mask = (r >= ri) & (r <= ro + 1e-6)
                if mask.any():
                    phi[mask] = self.nets[k](xt[mask])
        return phi.cpu().numpy().ravel() * self.phi_scale

    def save(self, path: str | Path):
        torch.save({
            "nets": self.nets.state_dict(),
            "opt": self.opt.state_dict(),
            "hist": self.hist,
            "phi_scale": self.phi_scale,
        }, path)

    def load(self, path: str | Path):
        ckpt = torch.load(path, map_location=self.dev)
        self.nets.load_state_dict(ckpt["nets"])
        self.phi_scale = ckpt["phi_scale"]
        self.hist = ckpt["hist"]

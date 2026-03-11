"""
Experiment: Train and validate the Forward PINN against the analytical solution.

For a given dipole configuration:
  1) Compute ground-truth potentials (analytical)
  2) Train PINN to solve the forward problem
  3) Compare PINN prediction vs analytical at electrode positions
  4) Report metrics: RE, RDM, MAG, Correlation
  5) Save convergence plots and results
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

import numpy as np
import matplotlib.pyplot as plt
import torch

# ── Reproducibility ──
SEED = 42
np.random.seed(SEED)
torch.manual_seed(SEED)
torch.cuda.manual_seed_all(SEED)
torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark = False

from src.analytical.spherical_forward import (
    SphericalHeadModel,
    generate_electrode_positions,
    DEFAULT_RADII,
    DEFAULT_CONDUCTIVITIES,
)
from src.models.forward_pinn import ForwardPINNTrainer
from src.utils.metrics import (
    relative_error,
    relative_difference_measure,
    magnitude_ratio,
    correlation_coefficient,
)


def run_single_dipole_experiment(
    r_dipole: np.ndarray,
    q_dipole: np.ndarray,
    n_electrodes: int = 32,
    n_epochs: int = 5000,
    save_dir: Path | None = None,
    tag: str = "",
):
    """Run forward PINN experiment for a single dipole."""
    print(f"\n{'='*60}")
    print(f"Forward PINN Experiment{' - ' + tag if tag else ''}")
    print(f"Dipole: pos={r_dipole}, moment={q_dipole}")
    print(f"{'='*60}")

    # --- Analytical ground truth ---
    model_analytical = SphericalHeadModel()
    electrodes = generate_electrode_positions(n_electrodes, DEFAULT_RADII[-1])
    phi_analytical = model_analytical.forward(r_dipole, q_dipole, electrodes)

    print(f"Analytical potential range: [{phi_analytical.min():.3e}, {phi_analytical.max():.3e}] V")

    # --- Train PINN ---
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Device: {device}")

    trainer = ForwardPINNTrainer(
        radii=DEFAULT_RADII,
        conductivities=DEFAULT_CONDUCTIVITIES,
        r_dipole=r_dipole,
        q_dipole=q_dipole,
        device=device,
        hidden_layers=[64, 64, 64],
        lr=1e-3,
    )

    loss_history = trainer.train_loop(
        n_epochs=n_epochs,
        n_int=3000,
        n_bc=900,
        phi_data=phi_analytical,
        xyz_data=electrodes,
        w_pde=0.1,
        w_pot=1.0,
        w_flux=1.0,
        w_data=100.0,
        print_every=500,
    )

    # --- Evaluate ---
    phi_pinn = trainer.predict(electrodes)

    re = relative_error(phi_pinn, phi_analytical)
    rdm = relative_difference_measure(phi_pinn, phi_analytical)
    mag = magnitude_ratio(phi_pinn, phi_analytical)
    corr = correlation_coefficient(phi_pinn, phi_analytical)

    print(f"\n--- Metrics ---")
    print(f"Relative Error (RE):     {re:.4f}  ({re*100:.2f}%)")
    print(f"RDM:                     {rdm:.4f}")
    print(f"MAG:                     {mag:.4f}")
    print(f"Correlation:             {corr:.6f}")

    results = {
        "r_dipole": r_dipole,
        "q_dipole": q_dipole,
        "phi_analytical": phi_analytical,
        "phi_pinn": phi_pinn,
        "re": re,
        "rdm": rdm,
        "mag": mag,
        "correlation": corr,
        "loss_history": loss_history,
    }

    # --- Plots ---
    if save_dir is not None:
        save_dir = Path(save_dir)
        save_dir.mkdir(parents=True, exist_ok=True)

        # Pretty config name for titles
        config_labels = {
            "radial_shallow": "Radial Shallow ($r_0$=0.75)",
            "radial_deep": "Radial Deep ($r_0$=0.35)",
            "tangential": "Tangential ($r_0$=0.70)",
            "oblique": "Oblique (off-axis)",
        }
        config_title = config_labels.get(tag, tag)

        # Moving average helper
        def _moving_avg(arr, window=50):
            arr = np.array(arr)
            if len(arr) < window:
                return arr
            kernel = np.ones(window) / window
            return np.convolve(arr, kernel, mode="valid")

        # Thesis-quality matplotlib settings
        plt.rcParams.update({
            "font.size": 13,
            "axes.titlesize": 14,
            "axes.labelsize": 13,
            "xtick.labelsize": 11,
            "ytick.labelsize": 11,
            "legend.fontsize": 11,
            "figure.dpi": 200,
        })

        # ── 1. Loss convergence (5 subplots) ──
        loss_keys = ["total", "pde", "bc_pot", "bc_flux", "data"]
        loss_labels = {
            "total": "Total Loss",
            "pde": r"$\mathcal{L}_{pde}$",
            "bc_pot": r"$\mathcal{L}_{pot}$",
            "bc_flux": r"$\mathcal{L}_{flux}$",
            "data": r"$\mathcal{L}_{data}$",
        }
        loss_colors = {
            "total": "#2c3e50",
            "pde": "#e74c3c",
            "bc_pot": "#3498db",
            "bc_flux": "#2ecc71",
            "data": "#9b59b6",
        }

        fig, axes = plt.subplots(1, 5, figsize=(22, 4))
        fig.suptitle(f"Loss Convergence — {config_title}", fontsize=15, fontweight="bold", y=1.02)
        for ax, key in zip(axes, loss_keys):
            raw = np.array(loss_history[key])
            color = loss_colors[key]
            ax.semilogy(raw, linewidth=0.3, alpha=0.35, color=color)
            ma = _moving_avg(raw, window=50)
            offset = len(raw) - len(ma)
            ax.semilogy(np.arange(offset, offset + len(ma)), ma,
                        linewidth=1.8, color=color, label="MA-50")
            ax.set_title(loss_labels[key])
            ax.set_xlabel("Epoch")
            if key == "total":
                ax.set_ylabel("Loss (log)")
            ax.grid(True, alpha=0.25, linestyle="--")
            ax.legend(loc="upper right", framealpha=0.7)
        plt.tight_layout()
        plt.savefig(save_dir / f"loss_convergence{('_' + tag) if tag else ''}.png",
                    dpi=200, bbox_inches="tight")
        plt.close()

        # ── 2. Potential comparison (3 subplots) ──
        fig, axes = plt.subplots(1, 3, figsize=(17, 5))
        fig.suptitle(f"PINN vs Analytical — {config_title}", fontsize=15, fontweight="bold", y=1.02)

        idx_sort = np.argsort(phi_analytical)
        ax = axes[0]
        ax.plot(phi_analytical[idx_sort], label="Analytical", linewidth=2.2, color="#2c3e50")
        ax.plot(phi_pinn[idx_sort], "--", label="PINN", linewidth=2.2, color="#e74c3c")
        ax.set_xlabel("Electrode (sorted)")
        ax.set_ylabel("Potential (V)")
        ax.set_title("Potential Profile")
        ax.legend(framealpha=0.8)
        ax.grid(True, alpha=0.25, linestyle="--")

        ax = axes[1]
        ax.scatter(phi_analytical, phi_pinn, s=30, alpha=0.8, color="#3498db", edgecolors="white", linewidths=0.5)
        lims = [
            min(phi_analytical.min(), phi_pinn.min()),
            max(phi_analytical.max(), phi_pinn.max()),
        ]
        margin = (lims[1] - lims[0]) * 0.05
        lims = [lims[0] - margin, lims[1] + margin]
        ax.plot(lims, lims, "k--", linewidth=1, alpha=0.6)
        ax.set_xlabel("Analytical (V)")
        ax.set_ylabel("PINN (V)")
        ax.set_title(f"Scatter Plot (Corr={corr:.4f})")
        ax.set_aspect("equal")
        ax.grid(True, alpha=0.25, linestyle="--")

        ax = axes[2]
        error = phi_pinn - phi_analytical
        colors = ["#e74c3c" if e > 0 else "#3498db" for e in error[idx_sort]]
        ax.bar(range(len(error)), error[idx_sort], width=0.8, color=colors, alpha=0.8)
        ax.set_xlabel("Electrode (sorted)")
        ax.set_ylabel("Error (V)")
        ax.set_title(f"Residual Error (RE={re*100:.2f}%)")
        ax.axhline(y=0, color="black", linewidth=0.5)
        ax.grid(True, alpha=0.25, linestyle="--")

        plt.tight_layout()
        plt.savefig(save_dir / f"potential_comparison{('_' + tag) if tag else ''}.png",
                    dpi=200, bbox_inches="tight")
        plt.close()

        # Reset rcParams
        plt.rcdefaults()

        print(f"Plots saved to {save_dir}")

    return results


def run_multiple_dipoles():
    """Run forward PINN experiments for several representative dipole configurations."""
    save_dir = Path(__file__).resolve().parent.parent.parent / "results" / "forward_pinn"

    configs = [
        {
            "tag": "radial_shallow",
            "r_dipole": np.array([0.0, 0.0, 0.75]),
            "q_dipole": np.array([0.0, 0.0, 1e-6]),
        },
        {
            "tag": "radial_deep",
            "r_dipole": np.array([0.0, 0.0, 0.35]),
            "q_dipole": np.array([0.0, 0.0, 1e-6]),
        },
        {
            "tag": "tangential",
            "r_dipole": np.array([0.0, 0.0, 0.7]),
            "q_dipole": np.array([1e-6, 0.0, 0.0]),
        },
        {
            "tag": "oblique",
            "r_dipole": np.array([0.3, 0.4, 0.5]),
            "q_dipole": np.array([5e-7, 3e-7, 7e-7]),
        },
    ]

    all_results = []
    for cfg in configs:
        result = run_single_dipole_experiment(
            r_dipole=cfg["r_dipole"],
            q_dipole=cfg["q_dipole"],
            n_electrodes=32,
            n_epochs=5000,
            save_dir=save_dir,
            tag=cfg["tag"],
        )
        all_results.append(result)

    # Summary table
    print(f"\n{'='*70}")
    print("SUMMARY")
    print(f"{'='*70}")
    print(f"{'Config':<20} {'RE':>8} {'RDM':>8} {'MAG':>8} {'Corr':>10}")
    print("-" * 58)
    for cfg, res in zip(configs, all_results):
        print(
            f"{cfg['tag']:<20} "
            f"{res['re']:.4f}   "
            f"{res['rdm']:.4f}   "
            f"{res['mag']:.4f}   "
            f"{res['correlation']:.6f}"
        )


if __name__ == "__main__":
    run_multiple_dipoles()

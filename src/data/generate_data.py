"""
Generate simulated EEG datasets from the analytical spherical head model.

Each sample consists of:
  - Dipole parameters: position (r, θ, φ) and moment (qx, qy, qz)
  - Clean scalp potentials from analytical forward solution
  - Noisy versions at specified SNR levels

The dataset is saved as a single .npz file for easy loading.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))
from src.analytical.spherical_forward import (
    SphericalHeadModel,
    generate_electrode_positions,
    generate_electrode_positions_upper,
)


def random_dipole_position(
    r_min: float = 0.2,
    r_max: float = 0.85,
    rng: np.random.Generator | None = None,
) -> np.ndarray:
    """Sample a random dipole position inside the brain sphere.

    Parameters
    ----------
    r_min, r_max : float
        Min/max radius (must be < innermost shell radius 0.87).
    rng : numpy Generator

    Returns
    -------
    pos : (3,) array in Cartesian coordinates
    """
    if rng is None:
        rng = np.random.default_rng()

    # Uniform in volume: r ~ U(r_min^3, r_max^3)^{1/3}
    r = (rng.uniform(r_min**3, r_max**3)) ** (1 / 3)
    theta = np.arccos(1 - 2 * rng.uniform())  # uniform on sphere
    phi = rng.uniform(0, 2 * np.pi)

    x = r * np.sin(theta) * np.cos(phi)
    y = r * np.sin(theta) * np.sin(phi)
    z = r * np.cos(theta)
    return np.array([x, y, z])


def random_dipole_moment(
    amplitude_range: tuple[float, float] = (1e-7, 1e-5),
    rng: np.random.Generator | None = None,
) -> np.ndarray:
    """Sample a random dipole moment vector.

    Direction is uniformly random on the unit sphere.
    Amplitude is log-uniform in the given range.

    Returns
    -------
    moment : (3,) array in A·m
    """
    if rng is None:
        rng = np.random.default_rng()

    # Random direction
    direction = rng.standard_normal(3)
    direction /= np.linalg.norm(direction)

    # Log-uniform amplitude
    log_amp = rng.uniform(np.log10(amplitude_range[0]), np.log10(amplitude_range[1]))
    amplitude = 10**log_amp

    return direction * amplitude


def add_noise(phi_clean: np.ndarray, snr_db: float, rng: np.random.Generator | None = None) -> np.ndarray:
    """Add Gaussian noise to potentials at a specified SNR (dB).

    SNR is defined as:  SNR_dB = 20 * log10(||signal|| / ||noise||)

    Parameters
    ----------
    phi_clean : (N,) or (M, N) array
    snr_db : float
    rng : numpy Generator

    Returns
    -------
    phi_noisy : same shape as phi_clean
    """
    if rng is None:
        rng = np.random.default_rng()

    signal_power = np.linalg.norm(phi_clean, axis=-1, keepdims=True)
    noise_std = signal_power / (10 ** (snr_db / 20))
    noise = rng.standard_normal(phi_clean.shape) * noise_std
    return phi_clean + noise


def generate_dataset(
    n_samples: int = 1000,
    n_electrodes: int = 32,
    snr_levels: list[float] | None = None,
    r_min: float = 0.2,
    r_max: float = 0.85,
    upper_hemisphere: bool = True,
    seed: int = 42,
) -> dict[str, np.ndarray]:
    """Generate a complete simulated EEG dataset.

    Parameters
    ----------
    n_samples : int
        Number of dipole configurations to generate.
    n_electrodes : int
        Number of scalp electrodes.
    snr_levels : list of float
        SNR values in dB for noisy versions.  Default: [5, 10, 20, 40].
    r_min, r_max : float
        Range for dipole radius.
    upper_hemisphere : bool
        If True, place electrodes on upper hemisphere only.
    seed : int
        Random seed for reproducibility.

    Returns
    -------
    dataset : dict with keys:
        'dipole_positions' : (M, 3)
        'dipole_moments'   : (M, 3)
        'electrodes'       : (N, 3)
        'phi_clean'        : (M, N)
        'phi_noisy_{snr}'  : (M, N)  for each SNR level
        'radii'            : (K,) head model radii
        'conductivities'   : (K,) head model conductivities
    """
    if snr_levels is None:
        snr_levels = [5, 10, 20, 40]

    rng = np.random.default_rng(seed)

    # Setup model and electrodes
    model = SphericalHeadModel()
    if upper_hemisphere:
        electrodes = generate_electrode_positions_upper(n_electrodes, model.radii[-1])
    else:
        electrodes = generate_electrode_positions(n_electrodes, model.radii[-1])

    # Generate dipole configurations
    positions = np.zeros((n_samples, 3))
    moments = np.zeros((n_samples, 3))
    phi_clean = np.zeros((n_samples, n_electrodes))

    for i in range(n_samples):
        positions[i] = random_dipole_position(r_min, r_max, rng)
        moments[i] = random_dipole_moment(rng=rng)
        phi_clean[i] = model.forward(positions[i], moments[i], electrodes)

        if (i + 1) % 100 == 0:
            print(f"  Generated {i+1}/{n_samples} samples")

    # Build output
    dataset = {
        "dipole_positions": positions,
        "dipole_moments": moments,
        "electrodes": electrodes,
        "phi_clean": phi_clean,
        "radii": model.radii,
        "conductivities": model.conductivities,
    }

    # Add noisy versions
    for snr in snr_levels:
        key = f"phi_noisy_{int(snr)}dB"
        dataset[key] = add_noise(phi_clean, snr, rng)

    return dataset


def save_dataset(dataset: dict, filepath: str | Path) -> None:
    """Save dataset to .npz file."""
    np.savez_compressed(filepath, **dataset)
    print(f"Dataset saved to {filepath}")


def load_dataset(filepath: str | Path) -> dict[str, np.ndarray]:
    """Load dataset from .npz file."""
    data = np.load(filepath)
    return dict(data)


if __name__ == "__main__":
    print("Generating training dataset (1000 samples, 32 electrodes)...")
    train_data = generate_dataset(
        n_samples=1000,
        n_electrodes=32,
        seed=42,
    )
    save_dataset(train_data, Path(__file__).resolve().parent.parent.parent / "results" / "train_data.npz")

    print("\nGenerating test dataset (200 samples, 32 electrodes)...")
    test_data = generate_dataset(
        n_samples=200,
        n_electrodes=32,
        seed=123,
    )
    save_dataset(test_data, Path(__file__).resolve().parent.parent.parent / "results" / "test_data.npz")

    # Print summary statistics
    print(f"\nTrain: {train_data['phi_clean'].shape}")
    print(f"  Potential range: [{train_data['phi_clean'].min():.3e}, {train_data['phi_clean'].max():.3e}] V")
    print(f"  Dipole radius range: [{np.linalg.norm(train_data['dipole_positions'], axis=1).min():.3f}, "
          f"{np.linalg.norm(train_data['dipole_positions'], axis=1).max():.3f}]")
    print(f"  Dipole amplitude range: [{np.linalg.norm(train_data['dipole_moments'], axis=1).min():.3e}, "
          f"{np.linalg.norm(train_data['dipole_moments'], axis=1).max():.3e}] A·m")

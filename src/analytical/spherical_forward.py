"""
Analytical solution for EEG forward problem in a multi-layer concentric
spherical head model.

Implements the series expansion from:
  - Zhang, Z. (1995). "A fast method to compute surface potentials generated
    by dipoles within multilayer anisotropic spheres."
  - De Munck, J.C. (1988). "The potential distribution in a layered
    anisotropic spheroidal volume conductor."

The model assumes quasi-static Maxwell equations, reducing the governing PDE to:
    ∇·(σ ∇φ) = ∇·J_p
where σ is piecewise-constant conductivity and J_p is the primary (dipole)
current density.

Convention
---------
- Radii are normalised so that the outermost sphere has radius 1.
- Conductivities are in S/m.
- A current dipole is specified by its position r0 (inside the innermost
  sphere) and its moment vector q (in A·m).
"""

from __future__ import annotations

import numpy as np
from numpy.polynomial.legendre import legval
from scipy.special import lpmv


# ---------------------------------------------------------------------------
# Default 3-layer head model parameters (Brain / Skull / Scalp)
# ---------------------------------------------------------------------------
DEFAULT_RADII = np.array([0.87, 0.92, 1.0])        # metres (normalised)
DEFAULT_CONDUCTIVITIES = np.array([0.33, 0.0042, 0.33])  # S/m


class SphericalHeadModel:
    """Three-layer concentric-sphere head model with analytical forward solution."""

    def __init__(
        self,
        radii: np.ndarray = DEFAULT_RADII,
        conductivities: np.ndarray = DEFAULT_CONDUCTIVITIES,
        n_max: int = 80,
    ):
        """
        Parameters
        ----------
        radii : array of shape (K,)
            Outer radii of each layer from innermost to outermost.
        conductivities : array of shape (K,)
            Isotropic conductivity of each layer.
        n_max : int
            Truncation order for the Legendre series (higher = more accurate,
            but slower).  80 is typically plenty for sub-% accuracy.
        """
        self.radii = np.asarray(radii, dtype=np.float64)
        self.conductivities = np.asarray(conductivities, dtype=np.float64)
        self.n_max = n_max
        self.K = len(radii)  # number of layers

        # Pre-compute the transfer coefficients once
        self._alpha_n = self._compute_transfer_coefficients()

    # ------------------------------------------------------------------
    # Transfer coefficients  (Zhang 1995, Eq. 6–9)
    # ------------------------------------------------------------------
    def _compute_transfer_coefficients(self) -> np.ndarray:
        """Compute layer-transfer coefficients α_n for n=1..n_max.

        For a K-layer sphere the coefficients encode how each harmonic
        degree is attenuated / amplified when crossing layer boundaries.
        Returns an array of shape (n_max,).
        """
        r = self.radii
        s = self.conductivities
        K = self.K
        ns = np.arange(1, self.n_max + 1, dtype=np.float64)

        # Start from the innermost layer and propagate outward using
        # the recursive 2×2 transfer-matrix approach.
        # T_n = product of layer transfer matrices for each n.
        # Each matrix M_k(n) relates coefficients across interface k.
        #
        # M_k(n) = [[n*s_k + (n+1)*s_{k+1},  (n+1)*(s_k - s_{k+1})/r_k^{2n+1}],
        #           [n*(s_{k+1} - s_k)*r_k^{2n+1},  (n+1)*s_{k+1} + n*s_k       ]]
        #
        # divided by (2n+1)*s_{k+1}.

        alpha = np.ones(len(ns), dtype=np.float64)

        for k in range(K - 1):
            s_in = s[k]
            s_out = s[k + 1]
            rk = r[k]

            ratio = rk ** (2 * ns + 1)

            # Elements of the transfer matrix numerator
            a11 = ns * s_in + (ns + 1) * s_out
            a12 = (ns + 1) * (s_in - s_out) / ratio
            a21 = ns * (s_out - s_in) * ratio
            a22 = (ns + 1) * s_out + ns * s_in

            denom = (2 * ns + 1) * s_out

            # The surface potential depends only on the (1,1) element of the
            # cumulative product (when the observation point is on the outer
            # surface and source is in the inner sphere).  For the radial
            # dipole contribution the relevant factor is:
            #   f_n = (2n+1) / ( n * alpha_n_cumulative )
            #
            # We accumulate the denominator factor that divides the source
            # harmonic.  Using the diagonal-dominant form:
            #   alpha *= a11/denom  (first-order approximation that is exact
            #   for concentric spheres with source inside innermost layer)
            #
            # Full treatment: we track the ratio R_n ≡ B_n/A_n through layers
            # starting from R=0 (no singularity at origin).

            # ratio of coefficients R_n propagated through interface k
            if k == 0:
                R_n = np.zeros_like(ns)  # B_1/A_1 = 0 (regularity at r=0)

            R_n_new = (a21 + a22 * R_n) / (a11 + a12 * R_n)
            R_n = R_n_new

        # On the outermost surface (r = r_{K-1} = 1 for normalised model)
        # the potential coefficients involve:
        #   φ_n ∝ (1 + (n+1)/n * R_n) * r_out^{-n-1}  (simplified)
        #
        # The full expression for the *surface* potential due to a radial
        # dipole of unit moment at radius r0 is:
        #
        #   φ(θ) = 1/(4π σ_K) Σ_n  (2n+1)^2 / D_n  *  (r0/r_K)^{n-1}
        #                          / r_K^2  *  P_n'(cos θ)
        #
        # where D_n is the determinant-like quantity from the transfer matrices.
        #
        # We store the combined coefficient so that the final potential is easy
        # to evaluate.

        # --- Recompute using the full 2×2 transfer-matrix product ----------
        # Initialise cumulative matrix as identity for each n
        T11 = np.ones_like(ns)
        T12 = np.zeros_like(ns)
        T21 = np.zeros_like(ns)
        T22 = np.ones_like(ns)

        for k in range(K - 1):
            s_in = s[k]
            s_out = s[k + 1]
            rk = r[k]
            ratio = rk ** (2 * ns + 1)

            a11 = ns * s_in + (ns + 1) * s_out
            a12 = (ns + 1) * (s_in - s_out) / ratio
            a21 = ns * (s_out - s_in) * ratio
            a22 = (ns + 1) * s_out + ns * s_in
            denom = (2 * ns + 1) * s_out

            m11 = a11 / denom
            m12 = a12 / denom
            m21 = a21 / denom
            m22 = a22 / denom

            # Matrix multiply: T_new = M_k @ T_old
            new_T11 = m11 * T11 + m12 * T21
            new_T12 = m11 * T12 + m12 * T22
            new_T21 = m21 * T11 + m22 * T21
            new_T22 = m21 * T12 + m22 * T22

            T11, T12, T21, T22 = new_T11, new_T12, new_T21, new_T22

        # For source inside innermost sphere: B_1 = 0 → coefficient vector
        # at outermost surface is [A_K, B_K]^T = T @ [A_1, 0]^T
        # ⇒ A_K = T11 * A_1,  B_K = T21 * A_1
        # The surface potential coefficient is proportional to
        #   A_K + B_K * r_K^{-(2n+1)}  evaluated at r = r_K
        # We need  f_n = A_K + B_K / r_K^{2n+1}
        # With r_K normalised to 1 this simplifies to T11 + T21.
        self._T11 = T11
        self._T21 = T21

        return T11 + T21  # shape (n_max,)

    # ------------------------------------------------------------------
    # Public API: compute potential
    # ------------------------------------------------------------------
    def forward(
        self,
        r_dipole: np.ndarray,
        q_dipole: np.ndarray,
        r_electrodes: np.ndarray,
    ) -> np.ndarray:
        """Compute scalp potentials for a current dipole source.

        Parameters
        ----------
        r_dipole : array (3,)
            Cartesian position of the dipole [x, y, z] in metres.
            Must be inside the innermost sphere (|r_dipole| < radii[0]).
        q_dipole : array (3,)
            Dipole moment vector [qx, qy, qz] in A·m.
        r_electrodes : array (N, 3)
            Cartesian positions of N electrodes on the scalp surface
            (should satisfy |r| ≈ radii[-1]).

        Returns
        -------
        phi : array (N,)
            Electric potential at each electrode (Volts).
        """
        r_dipole = np.asarray(r_dipole, dtype=np.float64)
        q_dipole = np.asarray(q_dipole, dtype=np.float64)
        r_electrodes = np.asarray(r_electrodes, dtype=np.float64)

        r0 = np.linalg.norm(r_dipole)
        if r0 < 1e-15:
            raise ValueError("Dipole at the origin is degenerate; place it at r > 0.")
        if r0 >= self.radii[0]:
            raise ValueError(
                f"Dipole radius {r0:.4f} must be < innermost shell radius {self.radii[0]}"
            )

        r_out = self.radii[-1]
        sigma_out = self.conductivities[-1]
        ns = np.arange(1, self.n_max + 1, dtype=np.float64)

        # Unit vectors
        er0 = r_dipole / r0  # radial unit vector at dipole location

        # Decompose dipole moment into radial and tangential parts
        q_rad = np.dot(q_dipole, er0)  # scalar
        q_tan_vec = q_dipole - q_rad * er0  # tangential vector
        q_tan = np.linalg.norm(q_tan_vec)

        # For each electrode compute the angle θ between dipole and electrode
        r_elec_norms = np.linalg.norm(r_electrodes, axis=1, keepdims=True)
        r_elec_unit = r_electrodes / r_elec_norms

        cos_theta = r_elec_unit @ er0  # shape (N,)
        cos_theta = np.clip(cos_theta, -1.0, 1.0)

        # Tangential direction: project electrode direction onto plane ⊥ er0
        if q_tan > 1e-15:
            e_tan = q_tan_vec / q_tan  # unit tangential direction
            # cos(α) where α is the azimuthal angle of electrode relative to
            # the tangential dipole direction
            # Project each electrode unit vector onto the tangential plane
            cos_alpha = r_elec_unit @ e_tan  # shape (N,)
        else:
            cos_alpha = np.zeros(len(r_electrodes))

        # --- Evaluate the series ------------------------------------------
        # φ = φ_radial + φ_tangential
        #
        # φ_radial  = q_rad / (4π σ_K r_K²)
        #             Σ_n  (2n+1)² n / [D_n] (r0/r_K)^{n-1} P_n(cos θ)
        #
        # φ_tangential = q_tan / (4π σ_K r_K²)
        #                Σ_n  (2n+1)² / [n D_n] (r0/r_K)^{n-1} P_n¹(cos θ) cos α
        #
        # where D_n is our alpha_n (the transfer coefficient).

        alpha_n = self._alpha_n  # shape (n_max,)
        r0_over_rK = r0 / r_out

        # Powers: (r0/rK)^{n-1}
        powers = r0_over_rK ** (ns - 1)  # shape (n_max,)

        prefactor = 1.0 / (4.0 * np.pi * sigma_out * r_out**2)

        # Coefficients for radial contribution
        c_rad = (2 * ns + 1) ** 2 * ns / alpha_n * powers  # (n_max,)

        # Coefficients for tangential contribution
        c_tan = (2 * ns + 1) ** 2 / (ns * alpha_n) * powers  # (n_max,)

        N_elec = len(r_electrodes)
        phi = np.zeros(N_elec, dtype=np.float64)

        for i in range(N_elec):
            ct = cos_theta[i]

            # Legendre polynomials P_n(cos θ)
            Pn = np.array([lpmv(0, int(n), ct) for n in ns])

            # Associated Legendre P_n^1(cos θ)
            Pn1 = np.array([lpmv(1, int(n), ct) for n in ns])
            # scipy lpmv includes (-1)^m Condon-Shortley phase; for m=1
            # P_n^1 already has the correct sign for our convention.
            # But the derivative relation is: dP_n/dθ = -P_n^1(cos θ)
            # We need P_n^1 without extra sign.  lpmv(1,n,x) returns
            # P_n^1(x) WITH Condon-Shortley phase = (-1)^1 * P_n^1
            # So we negate to get the "positive" associated Legendre.
            Pn1 = -Pn1

            phi_rad_i = q_rad * prefactor * np.sum(c_rad * Pn)
            phi_tan_i = q_tan * prefactor * np.sum(c_tan * Pn1) * cos_alpha[i]

            phi[i] = phi_rad_i + phi_tan_i

        return phi

    def forward_batch(
        self,
        r_dipoles: np.ndarray,
        q_dipoles: np.ndarray,
        r_electrodes: np.ndarray,
    ) -> np.ndarray:
        """Compute potentials for multiple dipoles (batch).

        Parameters
        ----------
        r_dipoles : (M, 3) array of dipole positions
        q_dipoles : (M, 3) array of dipole moments
        r_electrodes : (N, 3) array of electrode positions

        Returns
        -------
        phi : (M, N) array of potentials
        """
        M = len(r_dipoles)
        N = len(r_electrodes)
        phi = np.zeros((M, N), dtype=np.float64)
        for i in range(M):
            phi[i] = self.forward(r_dipoles[i], q_dipoles[i], r_electrodes)
        return phi


# ---------------------------------------------------------------------------
# Electrode positions on a sphere (standard layouts)
# ---------------------------------------------------------------------------

def generate_electrode_positions(n_electrodes: int = 32, radius: float = 1.0) -> np.ndarray:
    """Generate approximately uniformly-distributed electrode positions on a sphere.

    Uses the Fibonacci spiral method for good uniformity.

    Parameters
    ----------
    n_electrodes : int
        Number of electrodes.
    radius : float
        Radius of the sphere.

    Returns
    -------
    positions : (n_electrodes, 3) array
    """
    golden_ratio = (1 + np.sqrt(5)) / 2
    indices = np.arange(n_electrodes)

    # Fibonacci lattice on sphere
    theta = np.arccos(1 - 2 * (indices + 0.5) / n_electrodes)
    phi_angle = 2 * np.pi * indices / golden_ratio

    x = radius * np.sin(theta) * np.cos(phi_angle)
    y = radius * np.sin(theta) * np.sin(phi_angle)
    z = radius * np.cos(theta)

    return np.column_stack([x, y, z])


def generate_electrode_positions_upper(
    n_electrodes: int = 32, radius: float = 1.0
) -> np.ndarray:
    """Generate electrodes on the UPPER hemisphere only (like real EEG caps).

    Uses Fibonacci spiral restricted to z > -0.1 (upper ~55% of sphere).

    Parameters
    ----------
    n_electrodes : int
        Number of electrodes desired.
    radius : float
        Radius of the sphere.

    Returns
    -------
    positions : (n_electrodes, 3) array
    """
    # Oversample and then keep only upper hemisphere
    oversample = int(n_electrodes * 2.5)
    all_pos = generate_electrode_positions(oversample, radius)
    upper = all_pos[all_pos[:, 2] > -0.1 * radius]
    # Subsample evenly
    step = max(1, len(upper) // n_electrodes)
    selected = upper[::step][:n_electrodes]
    return selected


# ---------------------------------------------------------------------------
# Quick validation
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    model = SphericalHeadModel()

    # Place a radial dipole at (0, 0, 0.7)
    r_dip = np.array([0.0, 0.0, 0.7])
    q_dip = np.array([0.0, 0.0, 1e-6])  # 1 µA·m radial

    electrodes = generate_electrode_positions(32, radius=1.0)
    phi = model.forward(r_dip, q_dip, electrodes)

    print(f"Dipole at {r_dip}, moment {q_dip}")
    print(f"Electrodes: {len(electrodes)} on sphere r=1.0")
    print(f"Potential range: {phi.min():.6e} to {phi.max():.6e} V")
    print(f"Mean absolute potential: {np.mean(np.abs(phi)):.6e} V")

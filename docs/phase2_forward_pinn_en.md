# Phase 2: EEG Forward Problem using PINNs in a Spherical Head Model

## Detailed Technical Documentation

---

## Table of Contents

1. [Problem Overview](#1-problem-overview)
2. [Physical and Mathematical Foundations](#2-physical-and-mathematical-foundations)
3. [Analytical Solution](#3-analytical-solution)
4. [Simulated Data Generation](#4-simulated-data-generation)
5. [Physics-Informed Neural Network (PINN)](#5-physics-informed-neural-network-pinn)
6. [Development Process and Lessons Learned](#6-development-process-and-lessons-learned)
7. [Evaluation Metrics](#7-evaluation-metrics)
8. [Experimental Results](#8-experimental-results)
9. [Source Code Structure](#9-source-code-structure)
10. [References](#10-references)

---

## 1. Problem Overview

### 1.1 The EEG Forward Problem

**Inputs:**
- Dipole source position inside the brain: $\mathbf{r}_0 = (x_0, y_0, z_0)$
- Dipole moment vector: $\mathbf{q} = (q_x, q_y, q_z)$ (unit: A·m)
- Head geometry model (3-layer concentric spheres)

**Outputs:**
- Electric potentials on the scalp surface at electrode locations: $\phi(\mathbf{r})$ (unit: Volt)

**Significance:** The forward problem enables computing EEG scalp potentials given a known source of electrical activity inside the brain. It serves as the foundation for solving the inverse problem (determining source location from measured EEG signals).

### 1.2 Three-Layer Spherical Head Model

The model uses 3 concentric layers representing the anatomical structure of the head:

| Layer | Tissue | Radius $r_k$ | Conductivity $\sigma_k$ (S/m) |
|-------|--------|---------------|-------------------------------|
| 1 (innermost) | Brain | 0.87 | 0.33 |
| 2 (middle) | Skull | 0.92 | 0.0042 |
| 3 (outermost) | Scalp | 1.00 | 0.33 |

> **Note:** Radii are normalized so that the outermost sphere has $r_K = 1.0$. The brain-to-skull conductivity ratio is ≈ 80:1, which is the most critical feature since the skull acts as an insulating layer, attenuating signals very strongly (~33× compared to a homogeneous model).

---

## 2. Physical and Mathematical Foundations

### 2.1 Quasi-static Maxwell's Equations

In the EEG frequency range (1–100 Hz), the electromagnetic wavelength (~3000 km) >> head dimensions (~0.2 m), so we neglect wave propagation effects and use the **quasi-static** approximation:

$$\nabla \times \mathbf{E} \approx 0 \quad \Rightarrow \quad \mathbf{E} = -\nabla \phi$$

### 2.2 Poisson's Equation for the Electric Potential

From the current continuity equation:

$$\nabla \cdot \mathbf{J} = 0$$

where the total current density $\mathbf{J} = \mathbf{J}_p + \mathbf{J}_v$ consists of:
- $\mathbf{J}_p$: primary current — the biological source within the brain
- $\mathbf{J}_v = \sigma \mathbf{E} = -\sigma \nabla \phi$: volume current — ohmic current

This yields the **governing PDE**:

$$\boxed{\nabla \cdot (\sigma \nabla \phi) = \nabla \cdot \mathbf{J}_p}$$

### 2.3 The Current Dipole Source Model

The primary source is modeled as a **current dipole** — representing the aggregate electrical activity of thousands of synchronously activated pyramidal neurons:

$$\mathbf{J}_p(\mathbf{r}) = \mathbf{q} \cdot \delta(\mathbf{r} - \mathbf{r}_0)$$

where:
- $\mathbf{q}$: dipole moment vector (A·m), typically with amplitude $10^{-7}$ ~ $10^{-5}$ A·m
- $\mathbf{r}_0$: dipole position inside the brain ($|\mathbf{r}_0| < r_1 = 0.87$)
- $\delta$: Dirac delta function

### 2.4 System of Equations for the Multi-Layer Model

Since $\sigma$ is constant within each layer, the equation in each region becomes:

$$\nabla^2 \phi_k = 0 \quad \text{(Laplace equation)} \qquad k = 1, 2, \ldots, K$$

(except at the source location in layer 1).

**Boundary conditions at each interface** ($r = r_k$, $k = 1, \ldots, K-1$):

1. **Potential continuity:**
$$\phi_k(r_k, \theta, \varphi) = \phi_{k+1}(r_k, \theta, \varphi)$$

2. **Normal current continuity:**
$$\sigma_k \frac{\partial \phi_k}{\partial r}\bigg|_{r=r_k} = \sigma_{k+1} \frac{\partial \phi_{k+1}}{\partial r}\bigg|_{r=r_k}$$

**Outer boundary condition** ($r = r_K$): zero normal current (the head is surrounded by air, $\sigma_{air} = 0$):

$$\sigma_K \frac{\partial \phi_K}{\partial r}\bigg|_{r=r_K} = 0 \quad \Leftrightarrow \quad \frac{\partial \phi_K}{\partial n} = 0 \text{ (Neumann BC)}$$

**Regularity condition at the origin:** $\phi$ remains finite as $r \to 0$.

---

## 3. Analytical Solution

### 3.1 Legendre Series Expansion Method

Thanks to the spherical symmetry, we expand the potential in **spherical harmonics**. For a dipole source, the solution takes the form of an infinite series:

$$\phi(\mathbf{r}) = \phi_{rad}(\mathbf{r}) + \phi_{tan}(\mathbf{r})$$

**Radial component:**

$$\phi_{rad}(\theta) = \frac{q_{rad}}{4\pi \sigma_K r_K^2} \sum_{n=1}^{N_{max}} \frac{(2n+1)^2 \cdot n}{D_n} \left(\frac{r_0}{r_K}\right)^{n-1} P_n(\cos\theta)$$

**Tangential component:**

$$\phi_{tan}(\theta, \alpha) = \frac{q_{tan}}{4\pi \sigma_K r_K^2} \sum_{n=1}^{N_{max}} \frac{(2n+1)^2}{n \cdot D_n} \left(\frac{r_0}{r_K}\right)^{n-1} P_n^1(\cos\theta) \cos\alpha$$

where:
- $q_{rad} = \mathbf{q} \cdot \hat{\mathbf{r}}_0$: radial component of the dipole moment
- $q_{tan} = |\mathbf{q} - q_{rad}\hat{\mathbf{r}}_0|$: tangential component
- $P_n(\cos\theta)$: Legendre polynomial of degree $n$
- $P_n^1(\cos\theta)$: associated Legendre function, degree $n$, order $m=1$
- $\theta$: angle between dipole position and electrode position
- $\alpha$: azimuthal angle of the electrode in the tangential plane
- $D_n$: transfer coefficient — encodes attenuation across layers
- $N_{max} = 80$: series truncation order

### 3.2 Transfer Matrix — Zhang's Method (1995)

To compute the coefficients $D_n$, we use the 2×2 **transfer matrix** method for each degree $n$.

At each interface $k$ ($k = 1, \ldots, K-1$), the transfer matrix is:

$$\mathbf{M}_k(n) = \frac{1}{(2n+1)\sigma_{k+1}} \begin{pmatrix} n\sigma_k + (n+1)\sigma_{k+1} & (n+1)(\sigma_k - \sigma_{k+1}) / r_k^{2n+1} \\ n(\sigma_{k+1} - \sigma_k) r_k^{2n+1} & (n+1)\sigma_{k+1} + n\sigma_k \end{pmatrix}$$

The cumulative transfer matrix is the product of individual layer matrices:

$$\mathbf{T}(n) = \mathbf{M}_{K-1}(n) \cdots \mathbf{M}_1(n) = \begin{pmatrix} T_{11} & T_{12} \\ T_{21} & T_{22} \end{pmatrix}$$

Due to the regularity condition at the origin ($B_1 = 0$), the transfer coefficient is:

$$D_n = T_{11}(n) + T_{21}(n)$$

### 3.3 Dipole Moment Decomposition

The dipole moment $\mathbf{q}$ is decomposed into two components:

```
q_rad = q · r̂₀           (radial)
q_tan = |q - q_rad · r̂₀|  (tangential)
```

where $\hat{\mathbf{r}}_0 = \mathbf{r}_0 / |\mathbf{r}_0|$ is the radial unit vector at the source location.

The azimuthal angle $\alpha$ is computed via projection:
$$\cos\alpha_i = \hat{\mathbf{r}}_i \cdot \hat{\mathbf{e}}_{tan}$$

where $\hat{\mathbf{e}}_{tan} = (\mathbf{q} - q_{rad}\hat{\mathbf{r}}_0) / q_{tan}$.

### 3.4 Associated Legendre Function Convention

`scipy.special.lpmv(1, n, x)` returns $P_n^1(x)$ **including the Condon-Shortley phase** $(-1)^m$. With $m = 1$, the result has the opposite sign from the positive convention. The code negates it via `Pn1 = -Pn1` to use the correct convention:

$$P_n^1(\cos\theta) \quad \text{(positive convention, without } (-1)^m\text{)}$$

### 3.5 Physical Consistency Validation

Four tests verify the physical correctness of the analytical solution:

| Test | Description | Expected | Result |
|------|-------------|----------|--------|
| 1 | Radial dipole at (0,0,0.7) | Maximum potential near pole $z = 1$ | ✅ |
| 2 | Tangential dipole | Symmetric bipolar pattern | ✅ |
| 3 | Shallow vs deep source | Shallow signal > deep signal | ✅ |
| 4 | Skull attenuation | Potential ratio (heterogeneous/homogeneous) ≈ 0.03 | ✅ |

---

## 4. Simulated Data Generation

### 4.1 Dipole Position Sampling — Volume-Uniform Distribution

To ensure a **uniform** distribution within the spherical volume, one cannot sample $r$ directly from a uniform distribution (as that would concentrate points near the center). Instead:

$$r = \left(U(r_{min}^3, r_{max}^3)\right)^{1/3}$$

where $U(a, b)$ is the uniform distribution on $[a, b]$, $r_{min} = 0.2$, $r_{max} = 0.85$.

The direction $(\theta, \varphi)$ is sampled uniformly on the sphere:
$$\theta = \arccos(1 - 2U(0,1)), \qquad \varphi = U(0, 2\pi)$$

### 4.2 Dipole Moment Sampling — Log-Uniform Amplitude

Dipole amplitudes span multiple orders of magnitude ($10^{-7}$ ~ $10^{-5}$ A·m), so a **log-uniform** distribution is used:

$$|\mathbf{q}| = 10^{U(\log_{10}(10^{-7}), \log_{10}(10^{-5}))}$$

The moment direction is sampled by drawing a vector from the standard Gaussian distribution $\mathcal{N}(0, I_3)$ and normalizing. This is the standard method for generating uniformly random directions on a sphere.

### 4.3 Electrode Placement — Fibonacci Spiral

Electrodes are distributed **approximately uniformly** on the sphere using the **Fibonacci spiral** (lattice) method:

$$\theta_i = \arccos\left(1 - \frac{2(i + 0.5)}{N}\right), \qquad \varphi_i = \frac{2\pi i}{\Phi}$$

where $\Phi = \frac{1 + \sqrt{5}}{2} \approx 1.618$ is the golden ratio, $N = 32$ is the number of electrodes.

The variant `generate_electrode_positions_upper()` keeps only electrodes on the upper hemisphere ($z > -0.1r_K$), similar to real EEG caps.

### 4.4 Noise Addition — Gaussian Noise Model

Noise is added at a specified SNR (Signal-to-Noise Ratio):

$$\phi_{noisy} = \phi_{clean} + \sigma_{noise} \cdot \mathcal{N}(0, 1)$$

$$\sigma_{noise} = \frac{\|\phi_{clean}\|}{10^{SNR_{dB}/20}}$$

SNR levels: 5 dB, 10 dB, 20 dB, 40 dB — from heavy to light noise.

### 4.5 Dataset Parameters

| Parameter | Value |
|-----------|-------|
| Training samples | 1000 |
| Test samples | 200 |
| Number of electrodes | 32 |
| Dipole radius range | [0.2, 0.85] |
| Moment amplitude range | [$10^{-7}$, $10^{-5}$] A·m |
| Clean potential range | [$-7.19 \times 10^{-4}$, $2.15 \times 10^{-4}$] V |
| Storage format | `.npz` (NumPy compressed) |
| Random seed | 42 |

---

## 5. Physics-Informed Neural Network (PINN)

### 5.1 PINN Concept

A **Physics-Informed Neural Network** (Raissi et al., 2019) is an artificial neural network trained not only with data but also with **physical constraints** embedded directly into the loss function.

Core idea: use **automatic differentiation** from the deep learning framework (PyTorch) to compute partial derivatives of the network output with respect to its inputs, then enforce that they satisfy the governing PDE.

### 5.2 Architecture: Multi-Network (One Sub-Network per Layer)

Since the conductivity $\sigma$ is **discontinuous** across layers → the derivative $\partial\phi/\partial r$ is also discontinuous at the interfaces. A single network cannot represent this discontinuity. Solution: use **K separate sub-networks**, one for each layer:

```
Layer 1 (Brain):  φ₁(x,y,z) = SubNet₁(x,y,z)     (0 < r ≤ 0.87)
Layer 2 (Skull):  φ₂(x,y,z) = SubNet₂(x,y,z)     (0.87 < r ≤ 0.92)
Layer 3 (Scalp):  φ₃(x,y,z) = SubNet₃(x,y,z)     (0.92 < r ≤ 1.00)
```

### 5.3 SubNet Architecture (MLP)

Each SubNet is a **Multi-Layer Perceptron** (MLP):

```
Input (3) → Linear(3, 64) → Tanh → Linear(64, 64) → Tanh → Linear(64, 64) → Tanh → Linear(64, 1) → Output
```

| Parameter | Value |
|-----------|-------|
| Input size | 3 (x, y, z) |
| Hidden layers | 3 |
| Hidden layer size | 64 |
| Activation function | Tanh |
| Weight initialization | Xavier Normal |
| Output size | 1 (normalized potential) |

**Why Tanh?** Tanh is continuous and infinitely differentiable ($C^\infty$), which is essential for PINNs since we need to compute second-order derivatives (Laplacian) via automatic differentiation. ReLU is unsuitable because its second derivative is either zero or undefined.

**Xavier Normal initialization:** Ensures that signal variance neither explodes nor vanishes as it propagates through layers. For Tanh activation, Xavier yields better results than default initialization.

### 5.4 Loss Function

The total loss consists of 4 components:

$$\boxed{\mathcal{L} = w_{pde}\mathcal{L}_{pde} + w_{pot}\mathcal{L}_{pot} + w_{flux}\mathcal{L}_{flux} + w_{data}\mathcal{L}_{data}}$$

#### 5.4.1 PDE Loss — Laplace Equation

Within each layer (away from the source), $\sigma_k$ is constant, so:
$$\nabla \cdot (\sigma_k \nabla \phi_k) = \sigma_k \nabla^2 \phi_k = 0 \quad \Rightarrow \quad \nabla^2 \phi_k = 0$$

$$\mathcal{L}_{pde} = \frac{1}{K} \sum_{k=1}^{K} \frac{1}{N_{int}^{(k)}} \sum_{i=1}^{N_{int}^{(k)}} \left(\nabla^2 \hat{\phi}_k(\mathbf{r}_i)\right)^2$$

The **Laplacian** is computed via automatic differentiation:
$$\nabla^2 f = \frac{\partial^2 f}{\partial x^2} + \frac{\partial^2 f}{\partial y^2} + \frac{\partial^2 f}{\partial z^2}$$

```python
def _laplacian(y, x):
    g = torch.autograd.grad(y, x, create_graph=True)[0]  # gradient ∇f
    lap = 0
    for i in range(3):  # loop over x, y, z
        gi = torch.autograd.grad(g[:, i], x, create_graph=True)[0][:, i]  # ∂²f/∂xᵢ²
        lap = lap + gi
    return lap
```

#### 5.4.2 Interface BC Loss — Potential Continuity

$$\mathcal{L}_{pot} = \sum_{k=1}^{K-1} \frac{1}{N_{bc}^{(k)}} \sum_{i=1}^{N_{bc}^{(k)}} \left(\hat{\phi}_k(\mathbf{r}_i) - \hat{\phi}_{k+1}(\mathbf{r}_i)\right)^2$$

#### 5.4.3 Interface BC Loss — Normal Current Continuity

$$\mathcal{L}_{flux} = \sum_{k=1}^{K-1} \frac{1}{N_{bc}^{(k)}} \sum_{i=1}^{N_{bc}^{(k)}} \left(\sigma_k \frac{\partial \hat{\phi}_k}{\partial r}\bigg|_{\mathbf{r}_i} - \sigma_{k+1} \frac{\partial \hat{\phi}_{k+1}}{\partial r}\bigg|_{\mathbf{r}_i}\right)^2$$

plus the outer Neumann BC:

$$+ \frac{1}{N_{bc}^{(K)}} \sum_{i=1}^{N_{bc}^{(K)}} \left(\frac{\partial \hat{\phi}_K}{\partial r}\bigg|_{\mathbf{r}_i}\right)^2$$

**Radial derivative:**
$$\frac{\partial \phi}{\partial r} = \nabla \phi \cdot \hat{\mathbf{r}} = \frac{1}{r}(\nabla \phi \cdot \mathbf{r})$$

```python
def _radial_deriv(y, x):
    g = _grad(y, x)                                    # ∇φ
    r = torch.norm(x, dim=1, keepdim=True).clamp(1e-8) # |r|
    return (g * x / r).sum(dim=1, keepdim=True)         # ∇φ · r̂
```

#### 5.4.4 Data Loss — Electrode Data Fitting

$$\mathcal{L}_{data} = \frac{1}{N_{elec}} \sum_{i=1}^{N_{elec}} \left(\hat{\phi}_K(\mathbf{r}_i^{elec}) - \tilde{\phi}_i\right)^2$$

where $\tilde{\phi}_i$ is the potential from the analytical solution (ground truth) at the $i$-th electrode.

### 5.5 Loss Weights and Balancing

| Loss | Weight | Role |
|------|--------|------|
| $\mathcal{L}_{pde}$ | $w_{pde} = 0.1$ | Physics constraint (regularization) |
| $\mathcal{L}_{pot}$ | $w_{pot} = 1.0$ | Potential continuity |
| $\mathcal{L}_{flux}$ | $w_{flux} = 1.0$ | Current continuity |
| $\mathcal{L}_{data}$ | $w_{data} = 100.0$ | Data fitting (dominant) |

**Design philosophy:** Data loss is dominant ($w_{data} = 100$) because:
1. We **have** accurate data from the analytical solution → maximize its utilization
2. Physics losses ($\mathcal{L}_{pde}$, $\mathcal{L}_{pot}$, $\mathcal{L}_{flux}$) serve as **regularization** — helping the network generalize better at points where no data is available
3. In practice, using only physics losses without data makes PINN convergence very difficult for this problem (see Section 6)

### 5.6 Potential Normalization

EEG potentials have very small values (on the order of $10^{-7}$ ~ $10^{-4}$ V). Training directly on these values would result in very small gradients, making learning difficult. Solution: **normalize** by the maximum absolute value:

$$\tilde{\phi} = \frac{\phi}{\phi_{scale}}, \qquad \phi_{scale} = \max_i |\phi_i|$$

The network predicts $\tilde{\phi}$ (values in $[-1, 1]$). During inference, multiply back:

$$\hat{\phi} = \hat{\tilde{\phi}} \cdot \phi_{scale}$$

### 5.7 Training Point Sampling

At each epoch, random points are sampled:

| Type | Points per layer | Method |
|------|-----------------|--------|
| Interior (within layer) | ~1000 | Volume-uniform ($r^{1/3}$) |
| Boundary (at interface) | ~300 | Uniform on sphere surface |

**Sampling technique:** Collocation points are **resampled every epoch** to avoid overfitting to a fixed set, equivalent to **stochastic collocation**.

### 5.8 Optimization Techniques

| Parameter | Value | Explanation |
|-----------|-------|-------------|
| Optimizer | Adam | Adaptive learning rate, widely used for PINNs |
| Learning rate | $10^{-3}$ (initial) | Standard value for Adam |
| LR Scheduler | CosineAnnealingLR | Gradually decreases LR following a cosine curve, $T_{max}=5000$, $\eta_{min}=10^{-6}$ |
| Gradient clipping | max_norm = 1.0 | Prevents gradient explosion, stabilizes training |
| Epochs | 5000 | Sufficient for convergence with the scheduler |

**CosineAnnealingLR:**
$$\eta_t = \eta_{min} + \frac{1}{2}(\eta_{max} - \eta_{min})\left(1 + \cos\left(\frac{t \pi}{T_{max}}\right)\right)$$

LR decreases from $10^{-3}$ → $10^{-6}$ following a cosine curve, enabling exploration at the beginning and fine-tuning at the end.

### 5.9 Prediction (Inference)

During prediction, each point $(x, y, z)$ is assigned to its corresponding layer based on $r = \sqrt{x^2 + y^2 + z^2}$:

```
if r ∈ [0, r₁]:       use SubNet₁
if r ∈ (r₁, r₂]:      use SubNet₂  
if r ∈ (r₂, r₃+ε]:    use SubNet₃    (ε = 10⁻⁶ for boundary tolerance)
```

> **Boundary tolerance (+$10^{-6}$):** Electrodes have $r = r_K = 1.0$ exactly. Due to floating-point precision errors, they may fall outside the mask `r <= r_K`. Adding a small tolerance $\varepsilon = 10^{-6}$ ensures electrodes are always correctly assigned to the outermost layer.

---

## 6. Development Process and Lessons Learned

### 6.1 Version 1: Single Network + φ_∞ Decomposition

**Idea (theoretical):** Decompose the total potential as:
$$\phi = \phi_\infty + \phi_{corr}$$

- $\phi_\infty$: solution in an infinite homogeneous medium (known exactly, analytical form)
- $\phi_{corr}$: correction due to the layered structure (predicted by the neural network)

$\phi_\infty$ for a dipole at $\mathbf{r}_0$ with moment $\mathbf{q}$:

$$\phi_\infty(\mathbf{r}) = \frac{1}{4\pi\sigma_1} \frac{\mathbf{q} \cdot (\mathbf{r} - \mathbf{r}_0)}{|\mathbf{r} - \mathbf{r}_0|^3}$$

**Result:** RE = **75,394%** — complete failure.

**Root cause:** A single network cannot represent the discontinuity in $\partial\phi/\partial r$ at the layer interfaces. The network produces a smooth solution regardless of BCs.

### 6.2 Version 2: Multi-Network + φ_∞ Decomposition

**Improvement:** Use K sub-networks (multi-network) to handle discontinuities.

**Result:** RE = **33,349%** — still a failure.

**Root causes:** 
- $\phi_\infty$ has a completely wrong magnitude compared to the true $\phi$ in a model with skull. The skull attenuates signals by ~33×, but $\phi_\infty$ does not account for this.
- The network must learn a $\phi_{corr}$ larger than $\phi_\infty$ itself → ill-conditioned problem
- `.detach()` in the BC loss prevented gradients from flowing back to the outer network (bug)

### 6.3 Version 3: Direct Data-Driven (SUCCESS)

**Fundamental changes:**
1. **Completely removed** $\phi_\infty$ decomposition
2. Network **directly** predicts $\phi$ (normalized)
3. Data loss is **dominant** ($w_{data} = 100$), physics losses serve as regularization
4. Fixed the `.detach()` bug in the BC loss

**Result:** RE = **3.09%**, Correlation = **0.9997** — success.

### 6.4 Lessons Learned

| Issue | Lesson |
|-------|--------|
| φ_∞ decomposition | Ineffective when geometry drastically changes solution magnitude (skull attenuates 33×). Decomposition only works when $\phi_{corr} \ll \phi_\infty$ |
| Single vs Multi-network | **Must** use multi-network when σ is discontinuous — a single network cannot represent derivative discontinuities |
| Data vs Physics | For the EEG forward problem, data-driven + physics regularization is more effective than pure-physics PINN |
| Normalization | **Mandatory** normalization for very small values ($10^{-7}$ V) |
| Gradient flow | Carefully check `.detach()` — it severs the gradient computation graph |

---

## 7. Evaluation Metrics

### 7.1 Relative Error (RE)

$$RE = \frac{\|\hat{\phi} - \phi\|_2}{\|\phi\|_2}$$

Measures overall deviation (both amplitude and pattern). RE < 5% → good, RE < 10% → acceptable.

### 7.2 Relative Difference Measure (RDM)

$$RDM = \left\|\frac{\hat{\phi}}{\|\hat{\phi}\|} - \frac{\phi}{\|\phi\|}\right\|_2$$

Measures **topographic pattern** similarity, independent of amplitude. RDM = 0 → perfect pattern match.

### 7.3 Magnitude Ratio (MAG)

$$MAG = \frac{\|\hat{\phi}\|_2}{\|\phi\|_2}$$

Measures amplitude ratio. MAG = 1 → perfect amplitude match.

### 7.4 Correlation Coefficient

$$\rho = \frac{\sum(\hat{\phi}_i - \bar{\hat{\phi}})(\phi_i - \bar{\phi})}{\sqrt{\sum(\hat{\phi}_i - \bar{\hat{\phi}})^2 \sum(\phi_i - \bar{\phi})^2}}$$

Pearson correlation. $\rho = 1$ → perfect correlation.

---

## 8. Experimental Results

### 8.1 Test Configurations

4 dipole configurations representing common scenarios:

| Configuration | Position $\mathbf{r}_0$ | Moment $\mathbf{q}$ (A·m) | Characteristics |
|--------------|------------------------|---------------------------|-----------------|
| radial_shallow | (0, 0, 0.75) | (0, 0, $10^{-6}$) | Radial, near surface |
| radial_deep | (0, 0, 0.35) | (0, 0, $10^{-6}$) | Radial, deep in brain |
| tangential | (0, 0, 0.7) | ($10^{-6}$, 0, 0) | Purely tangential |
| oblique | (0.3, 0.4, 0.5) | ($5\times10^{-7}$, $3\times10^{-7}$, $7\times10^{-7}$) | Oblique, off-axis |

### 8.2 Results

| Configuration | RE (%) | RDM | MAG | Correlation |
|--------------|--------|-----|-----|-------------|
| radial_shallow | **1.35** | 0.0112 | 0.9924 | 0.999933 |
| radial_deep | **2.09** | 0.0159 | 0.9863 | 0.999874 |
| tangential | **1.17** | 0.0089 | 0.9924 | 0.999960 |
| oblique | **2.71** | 0.0229 | 0.9852 | 0.999711 |

### 8.3 Result Figures

#### 8.3.1 Radial Shallow ($r_0 = 0.75$)

**Loss convergence:**

![Loss Convergence — Radial Shallow](../results/forward_pinn/loss_convergence_radial_shallow.png)

**Potential comparison (PINN vs Analytical):**

![Potential Comparison — Radial Shallow](../results/forward_pinn/potential_comparison_radial_shallow.png)

#### 8.3.2 Radial Deep ($r_0 = 0.35$)

**Loss convergence:**

![Loss Convergence — Radial Deep](../results/forward_pinn/loss_convergence_radial_deep.png)

**Potential comparison (PINN vs Analytical):**

![Potential Comparison — Radial Deep](../results/forward_pinn/potential_comparison_radial_deep.png)

#### 8.3.3 Tangential ($r_0 = 0.70$)

**Loss convergence:**

![Loss Convergence — Tangential](../results/forward_pinn/loss_convergence_tangential.png)

**Potential comparison (PINN vs Analytical):**

![Potential Comparison — Tangential](../results/forward_pinn/potential_comparison_tangential.png)

#### 8.3.4 Oblique (off-axis)

**Loss convergence:**

![Loss Convergence — Oblique](../results/forward_pinn/loss_convergence_oblique.png)

**Potential comparison (PINN vs Analytical):**

![Potential Comparison — Oblique](../results/forward_pinn/potential_comparison_oblique.png)

### 8.4 Results Analysis

- **RE < 3%** across all configurations (target: < 10%) ✅
- **Correlation > 0.9997** — the network reproduces the topographic pattern nearly perfectly ✅
- **MAG ≈ 0.985–0.992** — amplitude accurate to 98.5–99.2% ✅
- **RDM < 0.023** — very small topographic deviation ✅
- The **tangential** source achieves the lowest RE (1.17%) — the model learns the bipolar pattern well
- The **deep** source (radial_deep, $r = 0.35$) has the highest RE (2.09%) — due to weaker signals at the surface, making precise amplitude reconstruction more challenging

### 8.4 Training Time

- 5000 epochs × 4 configurations ≈ **8 minutes** total (on NVIDIA GeForce GPU, Acer Aspire A715-43G)
- Per configuration ≈ 2 minutes

---

## 9. Source Code Structure

```
Thesis/
├── src/
│   ├── analytical/
│   │   └── spherical_forward.py    # Analytical solution (Zhang 1995)
│   ├── data/
│   │   └── generate_data.py        # Simulated data generation
│   ├── models/
│   │   └── forward_pinn.py         # PINN for forward problem
│   ├── utils/
│   │   └── metrics.py              # Evaluation functions (RE, RDM, MAG, Corr)
│   └── experiments/
│       └── exp_forward.py          # Experiment script
├── tests/
│   └── test_analytical.py          # Physical consistency tests
├── results/
│   ├── train_data.npz              # Training dataset
│   ├── test_data.npz               # Test dataset
│   └── forward_pinn/               # Results (plots, metrics)
│       ├── loss_convergence_*.png
│       └── potential_comparison_*.png
├── docs/
│   ├── phase2_forward_pinn.md      # Documentation (Vietnamese)
│   └── phase2_forward_pinn_en.md   # Documentation (English, this file)
└── pyproject.toml                  # uv project config
```

### 9.1 Dependency Stack

| Package | Version | Role |
|---------|---------|------|
| Python | 3.12 | Language |
| PyTorch | 2.10.0+cu128 | Deep learning framework, auto-diff |
| NumPy | 2.4.3 | Numerical computing |
| SciPy | — | Legendre functions (`lpmv`) |
| Matplotlib | — | Plotting |
| DeepXDE | 1.15.0 | PINN framework (for comparison) |
| uv | — | Python package manager |

---

## 10. References

### Papers Directly Used

1. **Zhang, Z.** (1995). "A fast method to compute surface potentials generated by dipoles within multilayer anisotropic spheres." *Physics in Medicine and Biology*, 40(3), 335-349.
   - Basis for the analytical solution, transfer matrix method

2. **De Munck, J.C.** (1988). "The potential distribution in a layered anisotropic spheroidal volume conductor." *Journal of Applied Physics*, 64(2), 464-470.
   - Extension to spheroidal volume conductors, supplementary theory

3. **Raissi, M., Perdikaris, P., & Karniadakis, G.E.** (2019). "Physics-informed neural networks: A deep learning framework for solving forward and inverse problems involving nonlinear partial differential equations." *Journal of Computational Physics*, 378, 686-707.
   - Foundational PINN theory

### Related Background Knowledge

4. **Sarvas, J.** (1987). "Basic mathematical and electromagnetic concepts of the biomagnetic inverse problem." *Physics in Medicine and Biology*, 32(1), 11.
   - Mathematical foundations for the biomagnetic inverse problem

5. **Hallez, H., et al.** (2007). "Review on solving the forward problem in EEG source analysis." *Journal of NeuroEngineering and Rehabilitation*, 4, 46.
   - Comprehensive review of EEG forward problem methods

6. **Mosher, J.C., Leahy, R.M., & Lewis, P.S.** (1999). "EEG and MEG: Forward solutions for inverse methods." *IEEE Transactions on Biomedical Engineering*, 46(3), 245-259.
   - RE, RDM, MAG, Correlation metrics for evaluation

7. **Glorot, X. & Bengio, Y.** (2010). "Understanding the difficulty of training deep feedforward neural networks." *Proc. AISTATS*.
   - Xavier initialization

8. **Loshchilov, I. & Hutter, F.** (2017). "SGDR: Stochastic Gradient Descent with Warm Restarts." *ICLR*.
   - Cosine Annealing LR scheduler

---

## Appendix A: Execution Pipeline Summary

```
┌─────────────────────────────────────────────────────────────────┐
│  1. Initialize SphericalHeadModel(radii, σ)                     │
│     → Compute transfer coefficients D_n (Zhang 1995)            │
│                                                                 │
│  2. Set dipole (r₀, q) + electrodes (32 points on r=1.0)        │
│     → model.forward() → φ_analytical (ground truth)             │
│                                                                 │
│  3. Normalize: φ̃ = φ / max|φ|                                   │
│                                                                 │
│  4. Initialize ForwardPINNTrainer                               │
│     → 3 SubNets (Brain, Skull, Scalp)                           │
│     → Adam + CosineAnnealingLR                                  │
│                                                                 │
│  5. Training loop (5000 epochs):                                │
│     a. Randomly sample interior + boundary points               │
│     b. Compute L_pde = Σ (∇²φ̂_k)²                               │
│     c. Compute L_pot = Σ (φ̂_in - φ̂_out)²                        │
│     d. Compute L_flux = Σ (σ_k ∂φ̂_k/∂r - σ_{k+1} ∂φ̂_{k+1}/∂r)²  │
│     e. Compute L_data = Σ (φ̂_scalp - φ̃_analytical)²             │
│     f. loss.backward() → clip grad → optimizer.step()           │
│                                                                 │
│  6. Predict: φ̂ = SubNet_k(x,y,z) × φ_scale                      │
│                                                                 │
│  7. Evaluate: RE, RDM, MAG, Correlation                         │
└─────────────────────────────────────────────────────────────────┘
```

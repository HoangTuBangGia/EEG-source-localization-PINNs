"""Quick physical-consistency tests for the analytical forward solution."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
from src.analytical.spherical_forward import SphericalHeadModel, generate_electrode_positions

model = SphericalHeadModel()
electrodes = generate_electrode_positions(64, 1.0)

# Test 1: Radial dipole - potential should be strongest near the pole closest to dipole
r_dip = np.array([0., 0., 0.7])
q_dip = np.array([0., 0., 1e-6])
phi = model.forward(r_dip, q_dip, electrodes)
idx_max = np.argmax(phi)
print("Test 1: Radial dipole at (0,0,0.7), moment along z")
print(f"  Max potential electrode z={electrodes[idx_max,2]:.3f} (should be close to 1.0)")

# Test 2: Tangential dipole - should have bipolar pattern
r_dip = np.array([0., 0., 0.7])
q_dip = np.array([1e-6, 0., 0.])
phi = model.forward(r_dip, q_dip, electrodes)
print(f"Test 2: Tangential dipole")
print(f"  Min={phi.min():.3e}, Max={phi.max():.3e} (should be roughly symmetric bipolar)")

# Test 3: Deeper dipole should produce weaker signal
r_dip_shallow = np.array([0., 0., 0.8])
r_dip_deep = np.array([0., 0., 0.3])
q_dip = np.array([0., 0., 1e-6])
phi_shallow = model.forward(r_dip_shallow, q_dip, electrodes)
phi_deep = model.forward(r_dip_deep, q_dip, electrodes)
print(f"Test 3: Shallow(r=0.8) max={np.max(np.abs(phi_shallow)):.3e}, Deep(r=0.3) max={np.max(np.abs(phi_deep)):.3e}")
print(f"  Shallow > Deep: {np.max(np.abs(phi_shallow)) > np.max(np.abs(phi_deep))}")

# Test 4: Skull attenuation check
model_homo = SphericalHeadModel(conductivities=np.array([0.33, 0.33, 0.33]))
r_dip = np.array([0., 0., 0.5])
q_dip = np.array([0., 0., 1e-6])
phi_homo = model_homo.forward(r_dip, q_dip, electrodes)
phi_hetero = model.forward(r_dip, q_dip, electrodes)
ratio = np.max(np.abs(phi_hetero)) / np.max(np.abs(phi_homo))
print(f"Test 4: Homo max={np.max(np.abs(phi_homo)):.3e}, Hetero max={np.max(np.abs(phi_hetero)):.3e}")
print(f"  Skull effect ratio: {ratio:.2f}")

print("\nAll physical consistency checks done!")

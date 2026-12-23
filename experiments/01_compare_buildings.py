
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np
from src.seismobuild.models import (
    assemble_mass_matrix,
    assemble_stiffness_matrix,
    modal_analysis
)

# Baseline parameters
N = 5
floor_mass = 180000.0
base_stiffness = 150e6

masses = np.full(N, floor_mass)

# Model A: Regular
regular = np.full(N, base_stiffness)

# Model B: Soft ground storey
soft_story = regular.copy()
soft_story[0] = 0.50 * base_stiffness

# Model C: Intermediate vertical irregularity
vertical_irregular = regular.copy()
vertical_irregular[2] = 0.65 * base_stiffness

models = {
    "Regular": regular,
    "Soft Storey": soft_story,
    "Vertical Irregularity": vertical_irregular
}

M = assemble_mass_matrix(masses)

print("\nSEISMOBUILD ADVANCED")
print("MODAL ANALYSIS")
print("=" * 50)

for name, stiffness in models.items():

    K = assemble_stiffness_matrix(stiffness)

    omega, periods, modes = modal_analysis(M, K)

    print(f"\nMODEL: {name}")
    print("-" * 40)

    print("Storey stiffness (MN/m):")
    print(stiffness / 1e6)

    print("\nNatural periods:")
    for i, T in enumerate(periods):
        print(f"Mode {i+1}: {T:.5f} seconds")

    print("\nFirst mode shape:")
    print(modes[:, 0])

print("\nModal analysis completed.")

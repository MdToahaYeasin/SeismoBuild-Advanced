
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np
import matplotlib.pyplot as plt

from src.seismobuild.models import (
    assemble_mass_matrix,
    assemble_stiffness_matrix,
    modal_analysis,
    rayleigh_damping
)

from src.seismobuild.ground_motion import load_ground_motion
from src.seismobuild.dynamics import newmark_average_acceleration


N = 5
masses = np.full(N, 180000.0)
base_k = 150e6

regular = np.full(N, base_k)

soft = regular.copy()
soft[0] = 0.50 * base_k

irregular = regular.copy()
irregular[2] = 0.65 * base_k

models = {
    "Regular": regular,
    "Soft Storey": soft,
    "Vertical Irregularity": irregular
}

motion_file = (
    ROOT / "data" / "raw" / "ground_motions"
    / "synthetic_test_motion.csv"
)

time, ag, dt = load_ground_motion(motion_file)

M = assemble_mass_matrix(masses)

plt.figure(figsize=(8, 5))

for name, stiffness in models.items():

    K = assemble_stiffness_matrix(stiffness)

    omega, periods, modes = modal_analysis(M, K)

    C, alpha, beta = rayleigh_damping(
        M, K, omega, 0.05
    )

    u, v, a = newmark_average_acceleration(
        M, C, K, ag, dt
    )

    # Include ground displacement = 0
    all_u = np.column_stack([
        np.zeros(len(u)), u
    ])

    drift = np.diff(all_u, axis=1) / 3.0

    maximum_drift = np.max(np.abs(drift), axis=0)

    floors = np.arange(1, N + 1)

    plt.plot(
        maximum_drift * 100,
        floors,
        marker="o",
        label=name
    )

plt.xlabel("Maximum inter-storey drift ratio (%)")
plt.ylabel("Storey number")
plt.title("Maximum Storey Drift Distribution")
plt.legend()
plt.grid(True)
plt.tight_layout()

plt.savefig(
    ROOT / "outputs" / "figures"
    / "storey_drift_comparison.png",
    dpi=300
)

plt.close()

print("Storey drift comparison completed.")

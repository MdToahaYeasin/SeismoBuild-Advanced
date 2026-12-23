
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd

from src.seismobuild.models import (
    assemble_mass_matrix,
    assemble_stiffness_matrix,
    modal_analysis,
    rayleigh_damping
)

from src.seismobuild.ground_motion import load_ground_motion
from src.seismobuild.dynamics import newmark_average_acceleration
from src.seismobuild.metrics import calculate_response_metrics


motion_file = (
    ROOT / "data" / "raw" / "ground_motions"
    / "synthetic_test_motion.csv"
)

time, ag, dt = load_ground_motion(motion_file)

base_mass = 180000.0
base_k = 150e6
N = 5

results = []

for mass_factor in np.linspace(0.8, 1.2, 9):

    for stiffness_factor in np.linspace(0.6, 1.4, 9):

        masses = np.full(
            N, base_mass * mass_factor
        )

        stiffness = np.full(
            N, base_k * stiffness_factor
        )

        # Introduce a soft ground storey
        stiffness[0] *= 0.5

        M = assemble_mass_matrix(masses)
        K = assemble_stiffness_matrix(stiffness)

        omega, periods, modes = modal_analysis(M, K)

        C, alpha, beta = rayleigh_damping(
            M, K, omega, zeta=0.05
        )

        u, v, a = newmark_average_acceleration(
            M, C, K, ag, dt
        )

        metrics = calculate_response_metrics(
            u, 3.0
        )

        results.append({
            "Mass_Factor": mass_factor,
            "Stiffness_Factor": stiffness_factor,
            "Fundamental_Period_s": periods[0],
            "Roof_Displacement_m": metrics["roof_displacement_m"],
            "Maximum_Drift": metrics["maximum_drift_ratio"]
        })

df = pd.DataFrame(results)

df.to_csv(
    ROOT / "outputs" / "tables"
    / "sensitivity_results.csv",
    index=False
)

print(df.head())
print("\nSensitivity experiment completed.")

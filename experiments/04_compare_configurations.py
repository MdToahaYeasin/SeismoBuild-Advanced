
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from src.seismobuild.models import (
    assemble_mass_matrix,
    assemble_stiffness_matrix,
    modal_analysis,
    rayleigh_damping
)

from src.seismobuild.ground_motion import load_ground_motion
from src.seismobuild.dynamics import newmark_average_acceleration
from src.seismobuild.metrics import calculate_response_metrics


# BUILDING PARAMETERS

N = 5
masses = np.full(N, 180000.0)
base_k = 150e6

# Three configurations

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

# GROUND MOTION

motion_file = (
    ROOT / "data" / "raw" / "ground_motions"
    / "synthetic_test_motion.csv"
)

time, ag, dt = load_ground_motion(motion_file)

M = assemble_mass_matrix(masses)

results = []
response_histories = {}

for name, stiffness in models.items():

    K = assemble_stiffness_matrix(stiffness)

    omega, periods, modes = modal_analysis(M, K)

    C, alpha, beta = rayleigh_damping(
        M, K, omega, zeta=0.05
    )

    u, v, a = newmark_average_acceleration(
        M, C, K, ag, dt
    )

    metrics = calculate_response_metrics(
        u, story_height=3.0
    )

    results.append({
        "Model": name,
        "Fundamental_Period_s": periods[0],
        "Roof_Displacement_m": metrics["roof_displacement_m"],
        "Maximum_Drift_Ratio": metrics["maximum_drift_ratio"],
        "Maximum_Drift_Percent": metrics["maximum_drift_percent"]
    })

    response_histories[name] = u[:, -1]


# SAVE RESULTS

df = pd.DataFrame(results)

df.to_csv(
    ROOT / "outputs" / "tables"
    / "configuration_comparison.csv",
    index=False
)

print(df.to_string(index=False))


# COMPARISON PLOT

plt.figure(figsize=(10, 5))

for name, response in response_histories.items():
    plt.plot(time, response, label=name)

plt.xlabel("Time (seconds)")
plt.ylabel("Roof displacement (m)")
plt.title("Structural Configuration Comparison")
plt.legend()
plt.grid(True)
plt.tight_layout()

plt.savefig(
    ROOT / "outputs" / "figures"
    / "configuration_comparison.png",
    dpi=300
)

plt.close()

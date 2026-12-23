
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


# 1. BUILDING MODEL

N = 5

masses = np.full(N, 180000.0)
stiffness = np.full(N, 150e6)

# Start with the regular building
M = assemble_mass_matrix(masses)
K = assemble_stiffness_matrix(stiffness)

omega, periods, modes = modal_analysis(M, K)

C, alpha, beta = rayleigh_damping(
    M, K, omega, zeta=0.05
)


# 2. LOAD TEST GROUND MOTION

motion_file = (
    ROOT / "data" / "raw" / "ground_motions"
    / "synthetic_test_motion.csv"
)

time, ag, dt = load_ground_motion(motion_file)


# 3. RUN DYNAMIC ANALYSIS

u, v, a = newmark_average_acceleration(
    M, C, K, ag, dt
)


# 4. CALCULATE RESPONSE METRICS

metrics = calculate_response_metrics(
    u,
    story_height=3.0
)

print("\nDYNAMIC ANALYSIS RESULTS")
print("=" * 40)

print("Fundamental period:", periods[0], "seconds")
print("Roof displacement:", metrics["roof_displacement_m"], "m")
print("Maximum drift:", metrics["maximum_drift_percent"], "%")


# 5. SAVE RESULTS

result_dir = ROOT / "outputs" / "tables"
figure_dir = ROOT / "outputs" / "figures"

result_dir.mkdir(parents=True, exist_ok=True)
figure_dir.mkdir(parents=True, exist_ok=True)

df = pd.DataFrame({
    "time_s": time,
    "ground_acceleration_m_s2": ag,
    "roof_displacement_m": u[:, -1]
})

df.to_csv(
    result_dir / "dynamic_response.csv",
    index=False
)


# 6. PLOT GROUND MOTION

plt.figure(figsize=(10, 4))
plt.plot(time, ag)
plt.xlabel("Time (seconds)")
plt.ylabel("Ground acceleration (m/s²)")
plt.title("Input Ground Acceleration")
plt.grid(True)

plt.tight_layout()
plt.savefig(figure_dir / "ground_motion.png", dpi=300)
plt.close()


# 7. PLOT ROOF DISPLACEMENT

plt.figure(figsize=(10, 4))
plt.plot(time, u[:, -1])
plt.xlabel("Time (seconds)")
plt.ylabel("Roof displacement (m)")
plt.title("Roof Displacement Response")
plt.grid(True)

plt.tight_layout()
plt.savefig(figure_dir / "roof_displacement.png", dpi=300)
plt.close()


print("\nDynamic simulation completed.")

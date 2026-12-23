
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

from src.seismobuild.ground_motion import (
    load_ground_motion,
    calculate_pga_g
)

from src.seismobuild.dynamics import (
    newmark_average_acceleration
)

from src.seismobuild.metrics import (
    calculate_response_metrics
)


rng = np.random.default_rng(42)

motion_folder = ROOT / "data" / "raw" / "ground_motions"

files = [
    f for f in motion_folder.glob("*.csv")
    if f.name != "synthetic_test_motion.csv"
]

if not files:
    raise RuntimeError(
        "No real ground-motion CSV files found."
    )

records = []

N = 5
story_height = 3.0

for record_number, file_path in enumerate(files):

    time, ag, dt = load_ground_motion(file_path)

    record_id = file_path.stem

    pga_g = calculate_pga_g(ag)
    duration = time[-1] - time[0]

    for scenario in range(100):

        floor_mass = rng.uniform(150000, 210000)

        masses = np.full(N, floor_mass)

        stiffness = rng.uniform(
            90e6, 210e6, N
        )

        # Randomly investigate soft-storey cases
        soft_factor = rng.uniform(0.25, 1.0)
        stiffness[0] *= soft_factor

        damping = rng.uniform(0.02, 0.07)

        M = assemble_mass_matrix(masses)
        K = assemble_stiffness_matrix(stiffness)

        omega, periods, modes = modal_analysis(M, K)

        C, alpha, beta = rayleigh_damping(
            M, K, omega, damping
        )

        u, v, a = newmark_average_acceleration(
            M, C, K, ag, dt
        )

        metrics = calculate_response_metrics(
            u, story_height
        )

        # SDOF spectral acceleration at T1
        T1 = periods[0]
        w1 = 2 * np.pi / T1

        M1 = np.array([[1.0]])
        K1 = np.array([[w1**2]])
        C1 = np.array([[2 * damping * w1]])

        u1, v1, a1 = newmark_average_acceleration(
            M1, C1, K1, ag, dt
        )

        relative_acc = a1[:, 0]

        absolute_acc = relative_acc + ag

        Sa_T1_g = (
            np.max(np.abs(absolute_acc)) / 9.80665
        )

        records.append({
            "Record_ID": record_id,
            "Scenario": scenario,
            "Mass_kg": floor_mass,
            "K1_MN_m": stiffness[0] / 1e6,
            "K2_MN_m": stiffness[1] / 1e6,
            "K3_MN_m": stiffness[2] / 1e6,
            "K4_MN_m": stiffness[3] / 1e6,
            "K5_MN_m": stiffness[4] / 1e6,
            "Soft_Story_Factor": soft_factor,
            "Damping": damping,
            "PGA_g": pga_g,
            "Sa_T1_g": Sa_T1_g,
            "Duration_s": duration,
            "T1_s": T1,
            "Maximum_Drift_Ratio":
                metrics["maximum_drift_ratio"],
            "Roof_Displacement_m":
                metrics["roof_displacement_m"]
        })


df = pd.DataFrame(records)

output = ROOT / "data" / "processed"
output.mkdir(parents=True, exist_ok=True)

df.to_csv(
    output / "physics_simulation_dataset.csv",
    index=False
)

print("Dataset generated.")
print("Rows:", len(df))
print(df.describe())

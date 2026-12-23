
import numpy as np
import pandas as pd
from pathlib import Path

dt = 0.01
duration = 20.0

time = np.arange(0, duration + dt, dt)

# A synthetic, smoothly varying test acceleration
envelope = np.exp(-((time - 7.0) / 3.0) ** 2)

acceleration_g = (
    0.15
    * envelope
    * np.sin(2 * np.pi * 1.2 * time)
)

df = pd.DataFrame({
    "time_s": time,
    "accel_g": acceleration_g
})

output = (
    Path(__file__).resolve().parents[1]
    / "data"
    / "raw"
    / "ground_motions"
    / "synthetic_test_motion.csv"
)

df.to_csv(output, index=False)

print("Synthetic test motion created.")
print(output)

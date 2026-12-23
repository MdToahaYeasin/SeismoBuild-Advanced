
import numpy as np
import pandas as pd

# Reproducible experiment
rng = np.random.default_rng(42)

N = 1000

mass_factor = rng.uniform(0.8, 1.2, N)

stiffness_factor = rng.uniform(0.6, 1.4, N)

soft_story_factor = rng.uniform(0.25, 1.0, N)

damping_ratio = rng.uniform(0.02, 0.07, N)

samples = pd.DataFrame({
    "Mass_Factor": mass_factor,
    "Stiffness_Factor": stiffness_factor,
    "Soft_Story_Factor": soft_story_factor,
    "Damping_Ratio": damping_ratio
})

samples.to_csv(
    "monte_carlo_parameter_samples.csv",
    index=False
)

print(samples.describe())
print("\nMonte Carlo parameter sampling completed.")

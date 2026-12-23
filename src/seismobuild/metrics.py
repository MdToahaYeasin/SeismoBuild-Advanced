
import numpy as np


def calculate_response_metrics(
    displacement,
    story_height
):
    """
    Calculate peak roof displacement
    and peak inter-storey drift ratios.
    """

    u = np.asarray(displacement, dtype=float)

    n_floors = u.shape[1]

    if n_floors == 0 or story_height <= 0:
        raise ValueError("Invalid structural dimensions.")

    # Ground floor displacement is zero
    base = np.zeros((len(u), 1))

    # Include fixed ground at bottom
    all_displacements = np.column_stack([base, u])

    # Difference between adjacent floors
    drift = np.diff(all_displacements, axis=1)

    # Inter-storey drift ratio
    drift_ratio = np.abs(drift) / story_height

    # Maximum absolute roof displacement
    roof_displacement = np.max(np.abs(u[:, -1]))

    # Maximum drift ratio per storey
    max_story_drift = np.max(drift_ratio, axis=0)

    # Maximum across all storeys
    maximum_drift = np.max(max_story_drift)

    return {
        "roof_displacement_m": float(roof_displacement),
        "maximum_drift_ratio": float(maximum_drift),
        "maximum_drift_percent": float(maximum_drift * 100),
        "storey_max_drift": max_story_drift
    }

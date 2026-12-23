
import numpy as np
import pandas as pd


G = 9.80665


def load_ground_motion(file_path, scale_factor=1.0):
    """
    Read a CSV file with:
    time_s and accel_g.

    Convert acceleration from g to m/s^2.
    """

    df = pd.read_csv(file_path)

    required = {"time_s", "accel_g"}

    if not required.issubset(df.columns):
        raise ValueError(
            "CSV must contain time_s and accel_g columns."
        )

    time = df["time_s"].to_numpy(dtype=float)

    acceleration = (
        df["accel_g"].to_numpy(dtype=float)
        * G
        * scale_factor
    )

    if len(time) < 2:
        raise ValueError("Record needs at least two samples.")

    if not np.all(np.isfinite(time)):
        raise ValueError("Invalid time values.")

    if not np.all(np.isfinite(acceleration)):
        raise ValueError("Invalid acceleration values.")

    dt_values = np.diff(time)

    if np.any(dt_values <= 0):
        raise ValueError("Time must increase continuously.")

    dt = np.mean(dt_values)

    if not np.allclose(dt_values, dt, rtol=1e-4, atol=1e-8):
        raise ValueError(
            "Time intervals are not uniform. "
            "Resample the record before analysis."
        )

    return time, acceleration, dt


def calculate_pga(acceleration):
    """Calculate peak ground acceleration in m/s^2."""

    return float(np.max(np.abs(acceleration)))


def calculate_pga_g(acceleration):
    """Calculate PGA in units of g."""

    return calculate_pga(acceleration) / G

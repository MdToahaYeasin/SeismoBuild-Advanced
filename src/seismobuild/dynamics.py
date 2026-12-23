
import numpy as np


def newmark_average_acceleration(
    M,
    C,
    K,
    ground_acceleration,
    dt,
    beta=0.25,
    gamma=0.50
):
    """
    Linear MDOF earthquake response solver.

    Ground acceleration must be in m/s^2.
    Displacements are relative to the ground.

    Returns displacement, velocity, acceleration.
    """

    M = np.asarray(M, dtype=float)
    C = np.asarray(C, dtype=float)
    K = np.asarray(K, dtype=float)

    ag = np.asarray(ground_acceleration, dtype=float)

    n = M.shape[0]
    steps = len(ag)

    if M.shape != (n, n):
        raise ValueError("Invalid mass matrix.")

    if C.shape != (n, n) or K.shape != (n, n):
        raise ValueError("Matrix dimensions do not match.")

    if steps < 2 or dt <= 0:
        raise ValueError("Invalid time history or time step.")

    if beta <= 0 or gamma <= 0:
        raise ValueError("Invalid Newmark parameters.")

    r = np.ones(n)

    displacement = np.zeros((steps, n))
    velocity = np.zeros((steps, n))
    acceleration = np.zeros((steps, n))

    # Initial acceleration
    p0 = -M @ r * ag[0]

    acceleration[0] = np.linalg.solve(
        M,
        p0 - C @ velocity[0] - K @ displacement[0]
    )

    a0 = 1 / (beta * dt**2)
    a1 = gamma / (beta * dt)
    a2 = 1 / (beta * dt)
    a3 = 1 / (2 * beta) - 1
    a4 = gamma / beta - 1
    a5 = dt * (gamma / (2 * beta) - 1)

    effective_K = K + a0 * M + a1 * C

    # Factorization could be optimized later.
    # For this small model, repeated solves are adequate.

    for i in range(steps - 1):

        p_next = -M @ r * ag[i + 1]

        effective_force = (
            p_next
            + M @ (
                a0 * displacement[i]
                + a2 * velocity[i]
                + a3 * acceleration[i]
            )
            + C @ (
                a1 * displacement[i]
                + a4 * velocity[i]
                + a5 * acceleration[i]
            )
        )

        displacement[i + 1] = np.linalg.solve(
            effective_K,
            effective_force
        )

        acceleration[i + 1] = (
            a0 * (
                displacement[i + 1] - displacement[i]
            )
            - a2 * velocity[i]
            - a3 * acceleration[i]
        )

        velocity[i + 1] = (
            velocity[i]
            + dt * (
                (1 - gamma) * acceleration[i]
                + gamma * acceleration[i + 1]
            )
        )

    return displacement, velocity, acceleration

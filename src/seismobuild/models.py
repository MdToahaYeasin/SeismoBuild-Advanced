
import numpy as np
from scipy.linalg import eigh


def assemble_mass_matrix(masses):
    """
    Create a diagonal lumped-mass matrix.
    Masses must be in kg.
    """

    masses = np.asarray(masses, dtype=float)

    if masses.ndim != 1 or np.any(masses <= 0):
        raise ValueError("All floor masses must be positive.")

    return np.diag(masses)


def assemble_stiffness_matrix(stiffness):
    """
    Create the stiffness matrix for a shear building.

    Stiffness is ordered from ground floor to roof.
    Units: N/m.
    """

    stiffness = np.asarray(stiffness, dtype=float)

    if stiffness.ndim != 1 or np.any(stiffness <= 0):
        raise ValueError("All storey stiffnesses must be positive.")

    n = len(stiffness)
    K = np.zeros((n, n))

    for i in range(n):
        K[i, i] += stiffness[i]

        if i < n - 1:
            K[i, i] += stiffness[i + 1]
            K[i, i + 1] -= stiffness[i + 1]
            K[i + 1, i] -= stiffness[i + 1]

    return K


def modal_analysis(M, K):
    """
    Solve K*phi = omega^2*M*phi.

    Returns natural frequencies, periods,
    and mass-normalized mode shapes.
    """

    eigenvalues, eigenvectors = eigh(K, M)

    if np.any(eigenvalues <= 0):
        raise ValueError("Model has a non-positive eigenvalue.")

    omega = np.sqrt(eigenvalues)

    periods = 2 * np.pi / omega

    # Normalize eigenvectors to unit modal mass
    for i in range(eigenvectors.shape[1]):
        eigenvectors[:, i] /= np.sqrt(
            eigenvectors[:, i].T
            @ M
            @ eigenvectors[:, i]
        )

    return omega, periods, eigenvectors


def rayleigh_damping(M, K, omega, zeta=0.05):
    """
    Calculate Rayleigh damping:
    C = alpha*M + beta*K.

    Calibrate equal damping ratio at modes 1 and 3.
    """

    if not 0 < zeta < 1:
        raise ValueError("Damping ratio must be between 0 and 1.")

    w1 = omega[0]
    w3 = omega[min(2, len(omega) - 1)]

    matrix = np.array([
        [1 / (2 * w1), w1 / 2],
        [1 / (2 * w3), w3 / 2]
    ])

    alpha, beta = np.linalg.solve(
        matrix,
        np.array([zeta, zeta])
    )

    C = alpha * M + beta * K

    return C, alpha, beta

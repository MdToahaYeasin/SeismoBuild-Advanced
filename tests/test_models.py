
import numpy as np

from src.seismobuild.models import (
    assemble_mass_matrix,
    assemble_stiffness_matrix,
    modal_analysis
)


def test_mass_matrix():

    masses = [1000, 1000]

    M = assemble_mass_matrix(masses)

    assert np.allclose(M, [[1000, 0], [0, 1000]])


def test_stiffness_matrix():

    stiffness = [100, 200]

    K = assemble_stiffness_matrix(stiffness)

    expected = np.array([
        [300, -200],
        [-200, 200]
    ])

    assert np.allclose(K, expected)


def test_single_storey_period():

    m = 180000
    k = 150e6

    M = assemble_mass_matrix([m])
    K = assemble_stiffness_matrix([k])

    omega, periods, modes = modal_analysis(M, K)

    expected = 2 * np.pi * np.sqrt(m / k)

    assert np.isclose(periods[0], expected)


def test_modes_are_mass_normalized():

    M = assemble_mass_matrix([1000, 1200])

    K = assemble_stiffness_matrix([100000, 150000])

    omega, periods, modes = modal_analysis(M, K)

    modal_mass = modes.T @ M @ modes

    assert np.allclose(modal_mass, np.eye(2))


def test_invalid_mass():

    try:
        assemble_mass_matrix([1000, -100])
    except ValueError:
        return

    raise AssertionError("Invalid mass was not rejected.")

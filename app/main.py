
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import streamlit as st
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


st.set_page_config(
    page_title="SeismoBuild Advanced",
    page_icon="🏗️",
    layout="wide"
)

st.title("SeismoBuild Advanced")

st.caption(
    "Physics-Based Seismic Response Analysis "
    "and ML Surrogate Modelling"
)

st.warning(
    "Research prototype. This application is not "
    "a building safety certification or professional "
    "structural engineering assessment."
)


# SIDEBAR

st.sidebar.header("Building Parameters")

n = st.sidebar.slider(
    "Number of storeys", 3, 10, 5
)

mass = st.sidebar.number_input(
    "Floor mass (kg)",
    min_value=10000,
    max_value=1000000,
    value=180000
)

stiffness = st.sidebar.number_input(
    "Baseline stiffness (MN/m)",
    min_value=10.0,
    max_value=1000.0,
    value=150.0
)

damping = st.sidebar.slider(
    "Damping ratio",
    min_value=0.01,
    max_value=0.10,
    value=0.05
)

story_height = st.sidebar.number_input(
    "Storey height (m)",
    min_value=2.0,
    max_value=6.0,
    value=3.0
)

configuration = st.sidebar.selectbox(
    "Structural configuration",
    ["Regular", "Soft Storey", "Vertical Irregularity"]
)

soft_factor = st.sidebar.slider(
    "Ground-storey stiffness ratio",
    0.25, 1.0, 0.50
)

# BUILDING MODEL

masses = np.full(n, float(mass))

k = np.full(n, float(stiffness) * 1e6)

if configuration == "Soft Storey":
    k[0] *= soft_factor

elif configuration == "Vertical Irregularity":
    if n >= 3:
        k[n // 2] *= 0.65

M = assemble_mass_matrix(masses)
K = assemble_stiffness_matrix(k)

omega, periods, modes = modal_analysis(M, K)

C, alpha, beta = rayleigh_damping(
    M, K, omega, damping
)

st.subheader("Modal Analysis")

col1, col2, col3 = st.columns(3)

col1.metric(
    "Fundamental period",
    f"{periods[0]:.4f} s"
)

col2.metric(
    "Fundamental frequency",
    f"{1 / periods[0]:.4f} Hz"
)

col3.metric(
    "Storeys",
    n
)

with st.expander("View mass and stiffness matrices"):
    st.write("Mass matrix")
    st.dataframe(pd.DataFrame(M))

    st.write("Stiffness matrix (MN/m)")
    st.dataframe(pd.DataFrame(K / 1e6))


# GROUND MOTION

st.subheader("Earthquake Input")

motion_folder = ROOT / "data" / "raw" / "ground_motions"

motion_files = [
    f for f in motion_folder.glob("*.csv")
    if f.name != "synthetic_test_motion.csv"
]

if not motion_files:
    st.info(
        "Add documented earthquake CSV records "
        "to the ground_motions folder."
    )
else:

    selected = st.selectbox(
        "Select earthquake record",
        motion_files,
        format_func=lambda f: f.name
    )

    if st.button("Run structural analysis"):

        time, ag, dt = load_ground_motion(selected)

        u, v, a = newmark_average_acceleration(
            M, C, K, ag, dt
        )

        metrics = calculate_response_metrics(
            u, story_height
        )

        st.subheader("Dynamic Response")

        c1, c2 = st.columns(2)

        c1.metric(
            "Maximum roof displacement",
            f"{metrics['roof_displacement_m']:.5f} m"
        )

        c2.metric(
            "Maximum inter-storey drift",
            f"{metrics['maximum_drift_percent']:.4f}%"
        )

        fig, ax = plt.subplots(figsize=(10, 4))

        ax.plot(time, u[:, -1])

        ax.set_xlabel("Time (s)")
        ax.set_ylabel("Roof displacement (m)")
        ax.set_title("Roof displacement history")
        ax.grid(True)

        st.pyplot(fig)

        st.subheader("Storey Drift")

        floors = np.arange(1, n + 1)

        fig2, ax2 = plt.subplots(figsize=(8, 5))

        ax2.barh(
            floors,
            metrics["storey_max_drift"] * 100
        )

        ax2.set_xlabel("Maximum drift ratio (%)")
        ax2.set_ylabel("Storey")
        ax2.set_title("Storey drift distribution")
        ax2.grid(True)

        st.pyplot(fig2)

        st.success("Simulation completed.")

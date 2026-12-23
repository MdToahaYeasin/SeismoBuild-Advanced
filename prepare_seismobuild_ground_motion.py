"""
SeismoBuild Advanced: prepare a publicly linked Kocaeli ground-motion CSV.

Downloads the CSV linked by the public GitHub repository below, validates
its two numeric columns (t, acc_g), and writes the column names expected by
SeismoBuild Advanced: time_s, accel_g.

IMPORTANT:
- This is a third-party GitHub-hosted copy, not a primary strong-motion
  database download.
- Use it for initial software integration/testing only until the original
  station/component metadata and authoritative provenance are verified.
- The script does not scale, filter, baseline-correct, or otherwise alter
  the acceleration samples.
"""

from pathlib import Path
from urllib.request import urlopen
import csv
import io
import math

SOURCE_URL = (
    "https://raw.githubusercontent.com/"
    "Samjhana-Sharma-Structural-Engineering/"
    "Ground-Motion-Analysis-Acceleration-Velocity-and-Displacement-Time-History-/"
    "main/kocaeli.csv"
)

DEFAULT_OUTPUT = (
    Path("data")
    / "raw"
    / "ground_motions"
    / "Kocaeli_1999_DZC270_test.csv"
)


def main():
    output_path = DEFAULT_OUTPUT
    output_path.parent.mkdir(parents=True, exist_ok=True)

    print("Downloading source CSV...")
    with urlopen(SOURCE_URL, timeout=60) as response:
        raw_text = response.read().decode("utf-8-sig")

    reader = csv.DictReader(io.StringIO(raw_text))

    if not reader.fieldnames:
        raise ValueError("The downloaded file has no CSV header.")

    required = {"t", "acc_g"}
    if not required.issubset(set(reader.fieldnames)):
        raise ValueError(
            f"Expected source columns {required}; "
            f"found {reader.fieldnames}"
        )

    rows = []
    for line_number, row in enumerate(reader, start=2):
        try:
            t = float(row["t"])
            acc_g = float(row["acc_g"])
        except (TypeError, ValueError):
            raise ValueError(
                f"Non-numeric data on source CSV line {line_number}."
            )

        if not math.isfinite(t) or not math.isfinite(acc_g):
            raise ValueError(
                f"Non-finite value on source CSV line {line_number}."
            )

        rows.append((t, acc_g))

    if len(rows) < 2:
        raise ValueError("Not enough acceleration samples.")

    times = [r[0] for r in rows]
    accelerations = [r[1] for r in rows]

    dts = [times[i + 1] - times[i] for i in range(len(times) - 1)]

    if any(dt <= 0 for dt in dts):
        raise ValueError("Time values are not strictly increasing.")

    dt = dts[0]
    tolerance = max(1e-9, abs(dt) * 1e-5)

    if any(abs(x - dt) > tolerance for x in dts):
        raise ValueError(
            "The time step is not uniform; do not feed this file "
            "to the current solver without resampling."
        )

    # Preserve the source time and acceleration samples exactly.
    # The source starts at t=0 according to its published CSV.
    with output_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["time_s", "accel_g"])
        writer.writerows(rows)

    pga_g = max(abs(x) for x in accelerations)

    print("\nCSV PREPARED")
    print("------------")
    print(f"Output: {output_path}")
    print(f"Samples: {len(rows)}")
    print(f"Time step: {dt:.6f} s")
    print(f"Duration: {times[-1] - times[0]:.6f} s")
    print(f"PGA: {pga_g:.8f} g")
    print("Acceleration units: g (as stated by source column name)")
    print("No filtering, scaling, or baseline correction was applied.")
    print("\nAdd this file to your SeismoBuild Advanced ground_motions folder.")


if __name__ == "__main__":
    main()

"""Separate servo delay from shape error in the public pour telemetry.

measured(t) is compared with command(t - lag). A small residual at the best lag means
the arm follows the commanded path faithfully, only later.
"""
import csv
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RUNS = ("0.14", "0.22", "0.25", "0.29")


def load(run):
    """Right J5 command and measurement in radians, relative to the first command."""
    with (ROOT / "data/pour.csv").open(encoding="utf8") as f:
        rows = [r for r in csv.DictReader(f) if r["run"] == run]
    if not rows or len({r["segment"] for r in rows}) != 1:
        raise ValueError("Expected one continuous segment")
    t = np.array([float(r["t_s"]) for r in rows])
    measured = np.array([float(r["j5_delta_rad"]) for r in rows])
    # The published residual is measured minus commanded.
    command = measured - np.array([int(r["R5_urad"]) for r in rows]) / 1e6
    return t, command - command[0], measured - command[0]


def fit(t, command, measured, lags=np.arange(0, .601, .002), settle=.6):
    """Grid search over lag. Every lag is scored on the same samples."""
    keep = t >= settle
    rms = [np.sqrt(np.mean((measured[keep] - np.interp(t[keep]-lag, t, command))**2)) for lag in lags]
    i = int(np.argmin(rms))
    return float(lags[i]), float(rms[i])


def table():
    out = []
    for run in RUNS:
        t, command, measured = load(run)
        lag, residual = fit(t, command, measured)
        error = np.abs(measured - command)
        out.append(dict(speed_rad_s=float(run), duration_s=round(float(t[-1]), 2), peak_error_rad=round(float(error.max()), 4),
                        lag_ms=round(1000*lag), aligned_rms_rad=round(residual, 4),
                        raw_rms_rad=round(float(np.sqrt(np.mean((measured-command)[t >= .6]**2))), 4)))
    v, p = (np.array([r[k] for r in out]) for k in ("speed_rad_s", "peak_error_rad"))
    slope = float(v @ p / (v @ v))
    r2 = 1 - float(np.sum((p - slope*v)**2) / np.sum((p - p.mean())**2))
    return out, dict(peak_error_per_speed_s=round(slope, 4), r2=round(r2, 4))


def pack(step=5):
    """Decimated curves for telemetry.html."""
    runs = {}
    for run in RUNS:
        t, command, measured = load(run)
        runs[run] = dict(dt=round(float(np.median(np.diff(t)))*step, 5), cmd=np.round(command[::step], 4).tolist(),
                         q=np.round(measured[::step], 4).tolist())
    return "window.SERVO=" + json.dumps(runs, separators=(",", ":")) + ";\n"


if __name__ == "__main__":
    rows, line = table()
    print("speed  time_s  peak_rad  lag_ms  raw_rms  aligned_rms")
    for r in rows:
        print(f"{r['speed_rad_s']:.2f}   {r['duration_s']:6.2f}  {r['peak_error_rad']:.4f}   {r['lag_ms']:4d}    "
              f"{r['raw_rms_rad']:.4f}   {r['aligned_rms_rad']:.4f}")
    print("peak error = {peak_error_per_speed_s} s x speed, R2 = {r2}".format(**line))
    if "--write" in sys.argv:
        (ROOT / "telemetry.js").write_bytes(pack().encode())

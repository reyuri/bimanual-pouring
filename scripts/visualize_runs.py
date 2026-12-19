"""Plot observed start positions and the cycle-39 recovery plan from anonymized logs."""
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Polygon, Arc
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
INK, GRAY, TEAL = "#142e48", "#466077", "#007e73"
BLUE, RED = "#2262af", "#bf4843"
plt.rcParams.update({"text.color": INK, "axes.edgecolor": "#cbdbe5", "axes.labelcolor": GRAY,
                     "xtick.color": GRAY, "ytick.color": GRAY, "font.size": 11})


def coordinates():
    with (ROOT / "data/cup_positions.csv").open() as f:
        rows = list(csv.DictReader(f))
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.55))
    fig.subplots_adjust(left=.085, bottom=.17, right=.97, top=.79, wspace=.23)
    for ax, side, name, color in zip(axes, "lr", ("Left cup", "Right cup"), (RED, BLUE)):
        x, y = np.array([[float(r[side+k]) for k in "xy"] for r in rows]).T
        ax.set_axisbelow(True)
        ax.grid(color="#e5edf1")
        ax.scatter(x, y, s=26, color=color, alpha=.76, lw=0)
        ax.set(xlim=(-4, 128), ylim=(-4, 98), xlabel="Relative X (mm)", ylabel="Relative Y (mm)")
        ax.set_title(name, loc="left", fontsize=16, fontweight="bold", pad=30, color=color)
        ax.text(0, 1.045, f"{len(x)} starts     /     X span {np.ptp(x):.1f} mm     /     Y span {np.ptp(y):.1f} mm",
                transform=ax.transAxes, fontsize=11, color=GRAY)
    fig.savefig(ROOT / "results/positions.png", dpi=200)
    plt.close(fig)


def recovery():
    # The cup is an inclination glyph. No world-space translation is inferred.
    t, tilt = np.loadtxt(ROOT / "data/recovery.csv", delimiter=",", skiprows=1).T
    fig = plt.figure(figsize=(10, 3.55), dpi=115, facecolor="#f4f8fa")
    fig.text(.035, .887, "Cycle 39    /    Right cup recovery", weight="bold", fontsize=17)
    fig.text(.96, .89, "PLANNED MOTION    ·    2×", ha="right", color=TEAL, weight="bold")
    cup = fig.add_axes([.033, .18, .26, .62], aspect="equal", xlim=(-1.2, 1.2), ylim=(-1.2, 1.2))
    cup.set_axis_off()
    cup.plot([0, 0], [-1.1, 1.1], "--", color="#9db2c3", lw=1.35)
    arc = Arc((0, 0), 1.98, 1.98, theta1=90, theta2=200, color=TEAL, linewidth=2.1)
    cup.add_patch(arc)
    body = Polygon(np.zeros((4, 2)), closed=True, fc="#dbe9fc", ec=BLUE, lw=2)
    cup.add_patch(body)
    rim, = cup.plot([], [], color=BLUE, lw=5, solid_capstyle="round")
    cup.scatter([0], [0], color=BLUE, s=18, zorder=5)
    label = fig.text(.162, .092, "", ha="center", weight="bold", color=BLUE, fontsize=16)
    ax = fig.add_axes([.39, .225, .56, .515], facecolor="#f4f8fa")
    ax.set(xlim=(-.2, 13.1), ylim=(-5, 120), yticks=[0, 30, 60, 90, 120],
           xticks=[0, 2, 4, 6, 8, 10, 12], ylabel="Tilt (°)", xlabel="Plan time (s)")
    ax.grid(color="#d9e5ed")
    ax.plot(t, tilt, lw=2, color="#b9cad5")
    progress, = ax.plot([], [], lw=3, color=TEAL)
    marker, = ax.plot([], [], "o", ms=9, color=TEAL)
    stamp = fig.text(.95, .69, "", ha="right", color=TEAL, weight="bold", fontsize=13)
    frames = []
    for s in np.linspace(0, t[-1], 98):
        a = np.interp(s, t, tilt)
        c, sn = np.cos(np.deg2rad(a)), np.sin(np.deg2rad(a))
        xy = np.array([[-.45, .79], [.45, .79], [.32, -.79], [-.32, -.79]]) @ [[c, sn], [-sn, c]]
        body.set_xy(xy)
        rim.set_data(*xy[:2].T)
        arc.theta2 = 90 + a
        arc.set_visible(a > .2)
        progress.set_data(np.r_[t[t < s], s], np.r_[tilt[t < s], a])
        marker.set_data([s], [a])
        label.set_text(f"{a:.1f}°")
        stamp.set_text(f"{s:.2f} / {t[-1]:.2f} s")
        fig.canvas.draw()
        frames.append(Image.fromarray(np.asarray(fig.canvas.buffer_rgba())[:, :, :3].copy()))
    frames[0].save(ROOT / "media/recovery.webp", save_all=True, append_images=frames[1:],
                   duration=[760]+[66]*96+[1450], loop=0, lossless=True)
    plt.close(fig)


if __name__ == "__main__":
    coordinates()
    recovery()

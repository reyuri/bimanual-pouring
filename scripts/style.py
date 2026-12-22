"""Shared figure style. Every figure is written as SVG for light and dark pages, zh and en."""
import os
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "fig"
THEMES = {
    "light": dict(bg="#ffffff", ink="#1f2328", mute="#59636e", grid="#e4e8ec", base="#9aa4af", card="#f6f8fa",
                  line="#d1d9e0", a="#257de0", b="#f47230", c="#00b894", wash="#e8f1fc", band="#b6d5f8", bad="#cf222e"),
    "dark": dict(bg="#0d1117", ink="#e6edf3", mute="#9198a1", grid="#21262d", base="#6e7681", card="#151b23",
                 line="#3d444d", a="#338ced", b="#e76624", c="#00a888", wash="#12243b", band="#1b4377", bad="#f85149"),
}


def installed(*names):
    known = {f.name for f in font_manager.fontManager.ttflist}
    return [n for n in names if n in known]


SYSTEM = installed("Noto Sans CJK SC", "Microsoft YaHei", "PingFang SC", "DejaVu Sans")


def fonts():
    """FIG_FONT_DIR may hold Noto Sans SC. Otherwise use an installed CJK face."""
    folder = os.environ.get("FIG_FONT_DIR")
    names = []
    for path in sorted(Path(folder).glob("*.ttf")) if folder else ():
        font_manager.fontManager.addfont(str(path))
        names.append(font_manager.FontProperties(fname=str(path)).get_name())
    plt.rcParams["font.family"] = [*dict.fromkeys(names), *SYSTEM]


def render(name, draw, size):
    """draw(fig, c, t) receives the theme colours and a translator t(zh, en)."""
    fonts()
    OUT.mkdir(parents=True, exist_ok=True)
    for theme, c in THEMES.items():
        for lang in ("zh", "en"):
            plt.rcParams.update({
                "svg.fonttype": "path", "svg.hashsalt": name, "axes.unicode_minus": False, "font.size": 11,
                "text.color": c["ink"], "axes.labelcolor": c["mute"], "xtick.color": c["mute"],
                "ytick.color": c["mute"], "axes.edgecolor": c["line"], "axes.facecolor": c["bg"],
                "axes.spines.top": False, "axes.spines.right": False, "axes.grid": False,
                "xtick.major.size": 0, "ytick.major.size": 0})
            fig = plt.figure(figsize=size, facecolor=c["bg"])
            draw(fig, c, (lambda zh, en: zh) if lang == "zh" else (lambda zh, en: en))
            fig.savefig(OUT / f"{name}.{lang}.{theme}.svg", facecolor=c["bg"], metadata={"Date": None})
            plt.close(fig)
    print("wrote", name)


def title(ax, head, sub, c, pad=30):
    ax.set_title(head, loc="left", fontsize=14.5, fontweight="bold", color=c["ink"], pad=pad)
    ax.annotate(sub, (0, 1), xytext=(0, 11), textcoords="offset points", xycoords="axes fraction",
                fontsize=10.5, color=c["mute"])


def box(ax, x, y, w, h, head, lines, c, tone="card", edge=None, size=12):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=.10", lw=1.1,
                                fc=c[tone], ec=edge or c["line"], zorder=2))
    n = len(lines)
    top = y + h/2 + n*.115
    ax.text(x + w/2, top, head, ha="center", va="center", fontsize=size, fontweight="bold", color=c["ink"], zorder=3)
    for i, line in enumerate(lines):
        ax.text(x + w/2, top - .30 - i*.235, line, ha="center", va="center", fontsize=9.6, color=c["mute"], zorder=3)


def arrow(ax, points, color, lw=1.6, label=None, at=None, c=None, ls="-"):
    """Polyline with a head on the last leg."""
    for p, q in zip(points[:-2], points[1:-1]):
        ax.plot(*zip(p, q), color=color, lw=lw, ls=ls, zorder=1, solid_capstyle="round")
    ax.add_patch(FancyArrowPatch(points[-2], points[-1], arrowstyle="-|>", mutation_scale=12, lw=lw, ls=ls,
                                 color=color, shrinkA=0, shrinkB=0, zorder=1))
    if label:
        ax.text(*at, label, ha="center", va="center", fontsize=9.6, color=c["ink"], zorder=4,
                bbox=dict(fc=c["bg"], ec="none", pad=2.5))

"""Rebuild metrics from the released excerpts. No hardware, network or model required."""
import csv
import json
from collections import Counter
from math import dist
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
OUT = ROOT / "results"


def require(ok, message):
    if not ok:
        raise ValueError(message)


def rows(name):
    with (DATA / name).open(encoding="utf8") as f:
        return list(csv.DictReader(f))


def read(path):
    return json.loads(path.read_text(encoding="utf8"))


def attempts_report():
    attempts = rows("attempts.csv")
    selected = [r for r in attempts if int(r["selected"])]
    frames = sum(int(r["frames"]) for r in selected)
    require(all(r["status"] == "success" for r in selected), "Rejected attempt included")
    require(len({(r["batch"], r["episode"]) for r in selected}) == 150, "Duplicate or missing demos")
    require(len(selected) == 150 and frames == 166755, "Unexpected dataset size")
    require(Counter(r["direction"] for r in selected) == {"right_to_left": 75, "left_to_right": 75},
            "Direction imbalance")
    by_direction = {d: Counter(r["episode_type"] for r in selected if r["direction"] == d)
                    for d in ("right_to_left", "left_to_right")}
    require(by_direction["right_to_left"] == by_direction["left_to_right"], "Recovery imbalance")
    split = read(ROOT / "dataset/split.json")
    require(sorted(split["train_episodes"] + split["val_episodes"]) == list(range(150))
            and len(split["train_episodes"]) == 140, "Invalid train/val split")
    accepted = sum(r["status"] == "success" for r in attempts)
    return dict(attempts=len(attempts), accepted=accepted, acceptance_pct=round(100*accepted/len(attempts), 2),
                by_direction=by_direction, median_seconds=float(np.median([int(r["frames"]) for r in selected]))/15,
                selected=len(selected), frames=frames, types=Counter(r["episode_type"] for r in selected),
                failures=Counter(r["stage_reached"] for r in attempts if r["status"] == "failed"))


def tracking_report():
    events = read(DATA / "splices.json")
    points = [events[0]["old_xy"]]
    for e in events:
        require(e["old_xy"] == points[-1] and e["splice_ok"] and e["side"] == "left",
                "Discontinuous or unacknowledged target")
        # XY is stored to 0.1 mm, while shift_mm was computed before coordinate rounding.
        require(abs(1000 * dist(points[-1], e["new_xy"]) - e["shift_mm"]) < .2,
                "Inconsistent displacement")
        points.append(e["new_xy"])
    trace = rows("approach.csv")
    time = np.array([float(r["t_s"]) for r in trace])
    dt = np.diff(time)
    require(np.all(dt > 0), "Non-monotonic approach clock")
    tags = [(float(r["t_s"]), int(r["tag"])) for r in trace if int(r["tag"])]
    shifts, contacts = [], []
    pending = None
    for stamp, tag in tags:
        if tag == 2:
            require(pending is None, "Unpaired shift")
            pending = stamp
        elif tag == 1 and pending is not None:
            shifts.append(round((stamp-pending)*1000, 3))
            pending = None
        elif tag == 3:
            contacts.append(stamp)
    require(pending is None and len(shifts) == len(events) and len(contacts) == 2,
            "Event/telemetry mismatch")
    return points, dict(net_mm=round(1000*dist(points[0], points[-1]), 2),
                        shift_to_splice_ms=shifts, contact_s=contacts,
                        tick_hz=round(1/np.median(dt), 2), max_interval_ms=round(dt.max()*1000, 3),
                        peak_rad=max(float(r[k]) for r in trace for k in ("track_left_rad", "track_right_rad")))


def pour_stats(trace):
    ts = np.array([float(r["t_s"]) for r in trace])
    require(ts[0] == 0 and np.all(np.diff(ts) > 0), "Invalid pour timestamps")
    cols = [side + str(i) + "_urad" for side in "LR" for i in range(1, 8)]
    residual = np.array([[int(r[c]) for c in cols] for r in trace]) / 1e6
    recorded = np.array([[float(r["track_left_rad"]), float(r["track_right_rad"])] for r in trace])
    derived = np.abs(residual.reshape(-1, 2, 7)).max(axis=2)
    require(np.max(np.abs(derived - recorded)) <= 1.01e-6, "Per-joint residual mismatch")
    start = {}
    mask = [t - start.setdefault(r["segment"], t) > .15 for r, t in zip(trace, ts)]
    peak = np.max(derived[mask])
    return dict(duration_s=float(ts[-1]), peak_rad=float(peak),
                untrimmed_peak_rad=float(derived.max()),
                j5_span_rad=round(float(np.ptp([float(r["j5_delta_rad"]) for r in trace])), 6))


def rollout_report():
    hybrid = read(DATA / "hybrid.json")
    records = rows("latency.csv")
    times = [r for r in records if r["run"] == "hybrid"]
    by_cycle = {int(r["cycle"]): r for r in times}
    events = {e["event"]: e["cycle"] for e in hybrid["events"]}
    require(len(by_cycle) == len(times) and by_cycle[events["clearance_reject"]]["src"] == "pi0+slow",
            "Missing gated action")
    missing = set(range(1, events["home_grippers_open"] + 1)) - by_cycle.keys()
    require(missing == {events[k] for k in ["pregrasp_align", "vision_align", "pour_stall_unroll",
                                          "post_unroll_recovery"]}, "Missing or unmatched cycle")
    report = {}
    for key in ["infer_ms", "rtt_ms"]:
        arr = np.array([float(r[key]) for r in times])
        require(abs(arr.mean() - hybrid["mean_"+key]) < .1, "Latency summary mismatch")
        report[key] = dict(mean=round(arr.mean(), 2), p95=round(np.percentile(arr, 95), 2))
    report.update(requests=len(times), control_cycles=events["home_grippers_open"],
                  end_states=Counter(r["end"] for r in rows("rollouts.csv")))
    return report


def compare():
    val = {r["model"]: r for r in rows("validation.csv")}
    def changes(old, new):
        return {k: round(100*(float(val[new][k])/float(val[old][k])-1), 2)
                for k in ["arm_mae_k0", "arm_mae_k5", "arm_mae_k14", "arm_mae_mean", "gripper_trans_mae"]}
    pilot = {r["arm_target"]: r for r in rows("action_space.csv")}
    bench = rows("throughput.csv")
    require(all(int(r["micro_batch"])*int(r["accumulation"]) == 32 for r in bench), "Batch mismatch")
    speed = [32 / float(r["seconds_per_update"]) for r in bench]
    return {"S2_vs_S1_pct": changes("S1", "S2"), "8k_vs_10k_pct": changes("010000", "008000"),
            "pilot_relative_vs_absolute_pct": {
                k: round(100*(float(pilot["relative"][k])/float(pilot["absolute"][k])-1), 2)
                for k in ("arm_mae_k0", "arm_mae_mean", "chunk_jerk")},
            "throughput_gain_pct": round(100*(speed[-1]/speed[0]-1), 2)}


def robustness_report():
    starts = rows("cup_positions.csv")
    selected = [r for r in rows("attempts.csv") if r["selected"] == "1"]
    require([(r["batch"], r["episode"], r["kind"]) for r in starts] ==
            [(r["batch"], r["episode"], r["episode_type"]) for r in selected],
            "Cup observations do not match selected demonstrations")
    span = {axis: round(float(np.ptp([float(r[axis]) for r in starts])), 1)
            for axis in ("lx", "ly", "rx", "ry")}
    ranges = {}
    for kind in ("recovery_grasp", "recovery_pour_align"):
        offsets = [float(r["offset_mm"]) for r in starts if r["kind"] == kind]
        ranges[kind] = [min(offsets), max(offsets)]
    runs = rows("stream_runs.csv")
    require([(r["mode"], r["run"]) for r in runs] ==
            [(r["mode"], r["run"]) for r in rows("rollouts.csv")], "Run identifiers differ")
    means = [float(r["mean_infer_ms"]) for r in runs]
    profile = rows("recovery.csv")
    time = [float(r["plan_time_s"]) for r in profile]
    tilt = [float(r["tilt_deg"]) for r in profile]
    require(time[0] == 0 and np.all(np.diff(time) > 0) and np.all(np.diff(tilt) <= 0),
            "Invalid recovery plan")
    offline = read(DATA / "robustness.json")
    require(sorted(offline["val_episodes"]) == sorted(read(ROOT / "dataset/split.json")["val_episodes"]),
            "Validation episodes differ")
    pairs = len(offline["val_episodes"]) * 4
    return dict(start_span_mm=span, correction_range_mm=ranges, mean_inference_ms_range=[min(means), max(means)],
                direction_pairs=pairs, direction_agreements=round(offline["cf_dir_acc"]*pairs),
                plan=dict(points=len(time), duration_s=time[-1], start_deg=tilt[0], end_deg=tilt[-1]))


def main():
    OUT.mkdir(exist_ok=True)
    points, approach = tracking_report()
    samples = rows("pour.csv")
    stats = {run: pour_stats([r for r in samples if r["run"] == run])
             for run in ("baseline", "0.14", "0.22", "0.25", "0.29")}
    gain = 100 * (1 - stats["0.25"]["duration_s"] / stats["baseline"]["duration_s"])
    report = dict(collection=attempts_report(), approach=approach, pour=stats,
                  duration_reduction_pct=round(gain, 2), rollout=rollout_report(), validation=compare(),
                  robustness=robustness_report())
    summary = json.dumps(report, indent=2)
    print(summary)
    (OUT / "summary.json").write_bytes(summary.encode() + bytes([10]))
    plot(points, {k: (v["duration_s"], v["peak_rad"]) for k, v in stats.items()})
    plot_selection()


def plot(points, stats):
    ink, teal, gray, orange = "#122944", "#007e73", "#597086", "#bd5321"
    plt.rcParams.update({"font.size": 11, "text.color": ink, "axes.labelcolor": gray,
                         "xtick.color": gray, "ytick.color": gray, "axes.edgecolor": "#cedde3"})
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(12, 4.1))
    fig.subplots_adjust(left=.073, right=.97, bottom=.19, top=.76, wspace=.30)
    for a, title, subtitle in [
        (ax, "Online target updates", "Left cup   /   relative XY   /   3 accepted splices"),
        (bx, "Pour and return", "Time vs. peak error   /   lower left is better")]:
        a.set_title(title, loc="left", pad=34, fontsize=16, color=ink, weight="bold")
        a.text(0, 1.06, subtitle, transform=a.transAxes, color=gray, fontsize=10)
        a.spines[["top", "right"]].set_visible(False)
        a.grid(color="#e2eaee", lw=.8)
        a.set_axisbelow(True)
    y = [1000*dist(points[0], p) for p in points]
    ax.plot(range(4), y, "o-", lw=2.8, ms=8, color=teal)
    ax.set(xticks=range(4), xticklabels=["Initial", "Update 1", "Update 2", "Update 3"],
           ylabel="Distance from initial XY (mm)", ylim=(-12, 132), xlim=(-.25, 3.35))
    for i, v in enumerate(y):
        ax.annotate(f"{v:.1f}", (i, v), xytext=(0, 11), textcoords="offset points",
                    ha="center", color=teal, weight="bold")
    bx.set(xlabel="Elapsed time (s)", ylabel="Peak tracking error (rad)", xlim=(11,29), ylim=(.038,.121))
    for name, (t, peak) in stats.items():
        color = teal if name == "0.25" else orange if name == "baseline" else gray
        bx.scatter(t, peak, s=88, color=color)
        label = "S-curve" if name == "baseline" else name + " rad/s"
        bx.annotate(label, (t, peak), xytext=(8, 5), textcoords="offset points",
                    fontsize=10, color=color, weight="bold")
    fig.savefig(OUT / "control.png", dpi=165)
    plt.close(fig)


def plot_selection():
    """Show the ranking reversal without mixing joint and gripper units."""
    models = {r["model"]: r for r in rows("validation.csv")}
    ids = ["007000", "008000", "009000", "010000", "swa_top2"]
    labels = ["7k", "8k", "9k", "10k", "SWA"]
    fig, axes = plt.subplots(1, 2, figsize=(12, 3.55))
    fig.subplots_adjust(left=.075, right=.97, top=.72, bottom=.13, wspace=.21)
    for ax, key, title, scale, unit in [
        (axes[0], "arm_mae_mean", "Joint targets", 1000, "Full chunk MAE  /  mrad"),
        (axes[1], "gripper_trans_mae", "Gripper transitions", 1, "Switch window MAE  /  command units"),
    ]:
        ax.set_title(title, loc="left", weight="bold", fontsize=16, pad=32)
        ax.text(0, 1.07, unit + "  /  lower is better", transform=ax.transAxes, color="#597086")
        values = [scale*float(models[k][key]) for k in ids]
        ax.set_ylim(0, 1.22*max(values))
        ax.set_axisbelow(True)
        ax.grid(axis="y", color="#e2eaee")
        for edge in ("top", "right", "left"):
            ax.spines[edge].set_visible(False)
        for label, v in zip(labels, values):
            color = "#007e73" if label == "8k" else "#9eb3c6"
            bars = ax.bar(label, v, width=.64, color=color)
            ax.bar_label(bars, fmt="%.3f", padding=4, weight="bold",
                         color="#007e73" if label == "8k" else "#425972")
    fig.savefig(OUT / "selection.png", dpi=155)
    plt.close(fig)


if __name__ == "__main__":
    main()

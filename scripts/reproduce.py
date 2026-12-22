"""Rebuild metrics from the released excerpts. No hardware, network or model required."""
import csv
import json
from collections import Counter
from math import dist
from pathlib import Path

import numpy as np

import servo_lag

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


def loop_report():
    timing = rows("loop_timing.csv")
    hist = rows("loop_histogram.csv")
    ticks, gaps = (sum(int(r[k]) for r in timing) for k in ("ticks", "gaps_over_50ms"))
    require(sum(int(r["count"]) for r in hist) == ticks - gaps - len(timing), "Histogram does not match recordings")
    return dict(ticks=ticks, p99_ms=max(float(r["p99_ms"]) for r in timing), max_ms=max(float(r["max_ms"]) for r in timing))


def checkpoint_report():
    bench = rows("checkpoint_bench.csv")
    require(all(int(r["micro_batch"])*int(r["accumulation"]) == 32 for r in bench), "Batch mismatch")
    done = [r for r in bench if r["status"] == "OK"]
    best = min(done, key=lambda r: float(r["seconds_per_update"]))
    return dict(configurations=len(bench), out_of_memory=len(bench)-len(done), best_s=float(best["seconds_per_update"]),
                best_peak_gb=float(best["peak_gb"]), nested_s=float(done[0]["seconds_per_update"]),
                nested_forwards=int(done[0]["layer0_forwards"]))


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
    _, approach = tracking_report()
    samples = rows("pour.csv")
    stats = {run: pour_stats([r for r in samples if r["run"] == run])
             for run in ("baseline", "0.14", "0.22", "0.25", "0.29")}
    gain = 100 * (1 - stats["0.25"]["duration_s"] / stats["baseline"]["duration_s"])
    report = dict(collection=attempts_report(), approach=approach, pour=stats,
                  duration_reduction_pct=round(gain, 2), rollout=rollout_report(), validation=compare(),
                  robustness=robustness_report(), loop=loop_report(), checkpointing=checkpoint_report(),
                  servo=dict(zip(("runs", "fit"), servo_lag.table())))
    summary = json.dumps(report, indent=2)
    print(summary)
    (OUT / "summary.json").write_bytes(summary.encode() + bytes([10]))


if __name__ == "__main__":
    main()

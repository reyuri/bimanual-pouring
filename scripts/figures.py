"""Draw every README figure from data/. SVG, light and dark, zh and en.

    python scripts/figures.py            # all figures
    python scripts/figures.py servo      # one figure
"""
import sys
from math import dist

import numpy as np

from reproduce import DATA, read, rows
from servo_lag import RUNS, fit, load, table
from style import arrow, box, render, title


def bare(ax, c, axis="y"):
    (ax.yaxis if axis == "y" else ax.xaxis).grid(True, color=c["grid"])
    ax.set_axisbelow(True)
    ax.spines[["left", "bottom"] if axis == "x" else ["left"]].set_visible(False)


def system(fig, c, t):
    ax = fig.add_axes([0, 0, 1, 1], xlim=(0, 12), ylim=(-.12, 6.25))
    ax.axis("off")
    lanes = [(4.55, c["a"], t("真机闭环", "ROBOT LOOP")), (2.45, c["b"], t("策略支路", "POLICY BRANCH")), (.35, c["c"], t("数据与训练", "DATA AND TRAINING"))]
    for y, color, name in lanes:
        ax.text(.3, y+1.42, name, fontsize=10.5, color=color, fontweight="bold", va="center")
    w, h, xs = 2.5, 1.15, [.3, 3.27, 6.23, 9.2]
    top = [(t("三路 RealSense", "Three RealSense cameras"), [t("头部 D455 · 双腕 D405", "Head D455 · wrist D405 × 2")]),
           (t("视觉控制器", "Vision controller"), [t("点云粗定位 · 腕部精定位", "Cloud pose · wrist refinement"), t("双臂 IK · 碰撞检查", "Bimanual IK · clearance")]),
           (t("C++ 流式控制", "C++ streaming control"), [t("120 ms 余弦拼接", "120 ms cosine splice"), t("限速 · 限加速度 · 看门狗", "Rate limits · watchdog")]),
           (t("ZDL 双臂", "ZDL dual arm"), [t("14 关节 + 2 夹爪", "14 joints + 2 grippers"), t("RK3588 DDS · 100 Hz", "RK3588 DDS · 100 Hz")])]
    mid = [(t("观测打包", "Observation"), [t("三路 RGB · 指令 · 16 维状态", "3 RGB · prompt · 16-D state")]),
           (t("Thor 上的 π0.5", "π0.5 on Jetson Thor"), [t("前缀与去噪两张图", "Prefix and denoiser graphs"), t("平均 117 ms", "117 ms mean")]),
           ("FastHarness", [t("预审 · 接管 · 停滞恢复", "Review · takeover · recovery"), t("提前请求 · 块间融合", "Prefetch · chunk blending")])]
    low = [(t("150 条示范", "150 demonstrations"), [t("含 50 条主动纠偏", "50 with corrections"), "LeRobot v3 · 15 Hz"]),
           (t("A100 单卡微调", "Single A100 training"), [t("LoRA r=32 · 1 万步", "LoRA r=32 · 10k steps"), "4.82 → 2.66 s"]),
           (t("检查点选择", "Checkpoint selection"), [t("关节误差与夹爪时机", "Joint error, gripper timing"), t("8k 上机", "8k deployed")])]
    for row, (y, _, _) in zip((top, mid, low), lanes):
        for x, (a, b) in zip(xs, row):
            hot = a in (top[1][0], "FastHarness")
            box(ax, x, y, w, h, a, b, c, tone="wash" if hot else "card", edge=c["a"] if hot else None)
    for y, color, _ in lanes:
        for a, b in zip(xs[:4 if y > 4 else 3], xs[1:4 if y > 4 else 3]):
            arrow(ax, [(a+w, y+h/2), (b, y+h/2)], color)
    arrow(ax, [(xs[0]+w/2, 4.55), (xs[0]+w/2, 2.45+h)], c["b"])
    arrow(ax, [(xs[2]+w/2, 2.45+h), (xs[2]+w/2, 4.55)], c["b"], label=t("动作块", "chunks"), at=(xs[2]+w/2, 4.1), c=c)
    arrow(ax, [(xs[2]+w, .35+h/2), (xs[3]+.55, .35+h/2), (xs[3]+.55, 2.1), (xs[1]+w/2, 2.1), (xs[1]+w/2, 2.45)], c["c"], label=t("部署权重", "deploy weights"), at=(7.4, 2.1), c=c)
    arrow(ax, [(xs[3]+w-.35, 4.55), (xs[3]+w-.35, .12), (xs[0]+w/2, .12), (xs[0]+w/2, .35)], c["c"], label=t("采集验收", "accepted episodes"), at=(8.0, .12), c=c)


def control(fig, c, t):
    points = read(DATA / "splices.json")
    xy = [points[0]["old_xy"]] + [e["new_xy"] for e in points]
    ax = fig.add_axes([.065, .16, .36, .62])
    y = [1000*dist(xy[0], p) for p in xy]
    ax.plot(range(4), y, "-o", color=c["a"], lw=2.2, ms=9, mec=c["bg"], mew=1.8)
    for i, v in enumerate(y):
        ax.annotate(f"{v:.1f}", (i, v), xytext=(0, 12), textcoords="offset points", ha="center", fontsize=11, fontweight="bold" if i == 3 else "normal")
    ax.set(xticks=range(4), xlim=(-.3, 3.3), ylim=(0, 128), yticks=[0, 40, 80, 120])
    ax.set_xticklabels([t("初始", "Start")] + [t(f"更新 {i}", f"Update {i}") for i in (1, 2, 3)], color=c["ink"])
    bare(ax, c)
    title(ax, t("接近途中连续改目标", "Retargeting during the approach"), t("左杯估计位置相对初始点的位移 mm", "Estimated left-cup displacement, mm"), c)
    bx = fig.add_axes([.535, .16, .43, .62])
    from reproduce import pour_stats
    samples = rows("pour.csv")
    stats = {r: pour_stats([x for x in samples if x["run"] == r]) for r in ("baseline", *RUNS)}
    curve = [(stats[r]["duration_s"], stats[r]["peak_rad"]) for r in RUNS]
    bx.plot(*zip(*curve), color=c["line"], lw=2.2, zorder=1)
    for run, s in stats.items():
        color = c["a"] if run == "0.25" else c["b"] if run == "baseline" else c["base"]
        bx.scatter(s["duration_s"], s["peak_rad"], s=120, color=color, ec=c["bg"], lw=2, zorder=3)
        name = t("分段 S 曲线", "Segmented S-curve") if run == "baseline" else f"{run} rad/s"
        put = {"baseline": ((-10, 0), "right"), "0.25": ((12, 2), "left"), "0.29": ((12, 2), "left"), "0.22": ((-10, -8), "right"), "0.14": ((-10, -8), "right")}[run]
        bx.annotate(name + (f"\n{s['duration_s']:.2f} s" if run in ("baseline", "0.25") else ""), (s["duration_s"], s["peak_rad"]), xytext=put[0],
                    textcoords="offset points", ha=put[1], va="center", fontsize=10.5, color=c["ink"], fontweight="bold" if run == "0.25" else "normal")
    bx.set(xlim=(11, 28), ylim=(.04, .118), yticks=[.04, .06, .08, .10], xlabel=t("倒水与回正耗时（s）", "Pour and return time (s)"))
    bare(bx, c)
    title(bx, t("连续轨迹省下近 10 秒", "Continuous paths save almost 10 s"), t("峰值跟踪误差 rad · 越靠左下越好", "Peak tracking error, rad · lower left is better"), c)


def servo(fig, c, t):
    time, command, measured = load("0.25")
    lag, _ = fit(time, command, measured)
    ax = fig.add_axes([.062, .16, .40, .62])
    ax.plot(time, command, color=c["base"], lw=2.2)
    ax.plot(time, measured, color=c["a"], lw=2.2)
    i = np.searchsorted(time, 3.1)
    ax.annotate(t("指令", "command"), (time[i], command[i]), xytext=(-14, -4), textcoords="offset points", ha="right", fontsize=10.5)
    ax.annotate(t("实测", "measured"), (time[i], measured[i]), xytext=(14, 4), textcoords="offset points", ha="left", fontsize=10.5)
    ax.set(xlim=(0, 15), xticks=[0, 3, 6, 9, 12, 15], xlabel=t("时间（s）", "Time (s)"))
    ax.margins(y=.1)
    bare(ax, c)
    title(ax, t("实测轨迹整体晚到约 0.34 s", "The arm follows about 0.34 s late"), t("右臂 J5 转角 rad · 0.25 rad/s", "Right J5 angle, rad · 0.25 rad/s"), c)
    bx = fig.add_axes([.555, .16, .41, .62])
    stats, _ = table()
    for i, r in enumerate(stats):
        bx.bar(i-.17, 1000*r["raw_rms_rad"], width=.30, color=c["base"])
        bx.bar(i+.17, 1000*r["aligned_rms_rad"], width=.30, color=c["a"])
        bx.annotate(f"{1000*r['raw_rms_rad']:.0f}", (i-.17, 1000*r["raw_rms_rad"]), xytext=(0, 5), textcoords="offset points", ha="center", fontsize=10.5)
        bx.annotate(f"{1000*r['aligned_rms_rad']:.1f}", (i+.17, 1000*r["aligned_rms_rad"]), xytext=(0, 5), textcoords="offset points", ha="center", fontsize=10.5, fontweight="bold")
    bx.set(xticks=range(4), ylim=(0, 125), yticks=[0, 25, 50, 75, 100])
    bx.set_xticklabels([f"{r['speed_rad_s']:.2f} rad/s\n{r['lag_ms']} ms" for r in stats], color=c["ink"])
    bare(bx, c)
    for x, color, name in ((.0, c["base"], t("原始误差", "raw error")), (.24, c["a"], t("补偿时延后", "after time alignment"))):
        bx.text(x, .945, "■", color=color, transform=bx.transAxes, fontsize=11, va="center")
        bx.text(x+.04, .945, name, color=c["mute"], transform=bx.transAxes, fontsize=10.5, va="center")
    title(bx, t("对齐时延后误差降低九成以上", "Time alignment removes over 90% of the error"), t("右臂 J5 均方根误差 mrad · 横轴为速度与最佳时延", "Right J5 RMS error, mrad · speed and best-fit lag"), c)


def selection(fig, c, t):
    models = {r["model"]: r for r in rows("validation.csv")}
    ids = ["007000", "008000", "009000", "010000", "swa_top2"]
    panels = [("arm_mae_mean", 1000, t("关节误差，9k 最低", "Joint error favors 9k"), t("整块 MAE · mrad", "Full-chunk MAE · mrad"), "{:.2f}"),
              ("gripper_trans_mae", 1, t("夹爪时机，8k 明显更好", "Gripper timing favors 8k"), t("开合窗口 MAE · 指令单位", "Switch-window MAE · command units"), "{:.3f}")]
    for p, (key, scale, head, sub, fmt) in enumerate(panels):
        ax = fig.add_axes([.03 + p*.505, .13, .455, .62])
        values = [scale*float(models[i][key]) for i in ids]
        for i, v in enumerate(values):
            ax.bar(i, v, width=.56, color=c["a"] if i == 1 else c["base"])
            ax.annotate(fmt.format(v), (i, v), xytext=(0, 6), textcoords="offset points", ha="center", fontsize=11, fontweight="bold" if i == 1 else "normal")
        ax.set(xticks=range(5), yticks=[], ylim=(0, 1.16*max(values)))
        ax.set_xticklabels(["7k", "8k", "9k", "10k", "SWA 8k+9k"], color=c["ink"])
        ax.spines["left"].set_visible(False)
        title(ax, head, sub, c)


def training(fig, c, t):
    bench = rows("checkpoint_bench.csv")
    ax = fig.add_axes([.265, .04, .70, .74])
    for i, r in enumerate(bench):
        y, ok = -i, r["status"] == "OK"
        best = r["seconds_per_update"] == "2.662"
        name = f"{r['micro_batch']} × {r['accumulation']}　" + (t("外层 + 18 层", "outer + 18 layers") if r["outer_checkpoint"] == "1" else
               t("不重算", "no checkpoint") if r["checkpointed_layers"] == "0" else t(f"前 {r['checkpointed_layers']} 层", f"first {r['checkpointed_layers']} layers"))
        ax.text(-.06, y, name, ha="right", va="center", fontsize=11, color=c["ink"], fontweight="bold" if best else "normal")
        if ok:
            v = float(r["seconds_per_update"])
            ax.barh(y, v, height=.56, color=c["a"] if best else c["base"])
            ax.text(v+.05, y, f"{v:.2f} s", va="center", fontsize=11, fontweight="bold" if best else "normal")
        else:
            ax.text(.05, y, t("显存不足", "out of memory"), va="center", fontsize=10.5, color=c["mute"])
        ax.text(5.35, y, f"{float(r['peak_gb']):.1f} GB" if ok else "—", va="center", ha="right", fontsize=11, color=c["ink"] if ok else c["mute"])
        ax.text(6.2, y, f"{r['layer0_forwards']} / {r['layer17_forwards']}" if ok else "—", va="center", ha="right", fontsize=11, color=c["ink"] if ok else c["mute"])
    for x, name in ((5.35, t("峰值显存", "Peak memory")), (6.2, t("首层 / 末层前向", "First / last layer"))):
        ax.text(x, .85, name, ha="right", fontsize=10.5, color=c["mute"])
    ax.set(xlim=(0, 6.25), ylim=(-8.4, .6))
    ax.axis("off")
    fig.text(.03, .925, t("去掉重复前向，单步从 4.31 s 降到 2.66 s", "Removing repeated forward passes: 4.31 s to 2.66 s per update"), fontsize=15, fontweight="bold")
    fig.text(.03, .86, t("A100 40 GB · 微批量 × 累积步数，每次更新均为 32 个样本", "A100 40 GB · micro-batch × accumulation, always 32 samples per update"), fontsize=10.5, color=c["mute"])


def positions(fig, c, t):
    data = rows("cup_positions.csv")
    kinds = [("normal", c["base"], t("常规", "standard")), ("recovery_grasp", c["b"], t("抓取纠偏", "grasp correction")), ("recovery_pour_align", c["a"], t("高位对准纠偏", "pour-alignment correction"))]
    for p, (side, name) in enumerate((("l", t("左杯", "Left cup")), ("r", t("右杯", "Right cup")))):
        ax = fig.add_axes([.065 + p*.50, .15, .42, .60])
        for kind, color, _ in kinds:
            sub = [(float(r[side+"x"]), float(r[side+"y"])) for r in data if r["kind"] == kind]
            ax.scatter(*zip(*sub), s=52, color=color, ec=c["bg"], lw=1.2)
        ax.set(xlim=(-6, 130), ylim=(-6, 100), xticks=[0, 40, 80, 120], yticks=[0, 40, 80], xlabel="X (mm)", ylabel="Y (mm)")
        ax.set_aspect("equal", adjustable="box", anchor="W")
        ax.grid(color=c["grid"])
        ax.set_axisbelow(True)
        ax.spines[["left", "bottom"]].set_visible(False)
        span = {"l": "113.8 × 82.8 mm", "r": "122.6 × 92.4 mm"}[side]
        title(ax, name, t("跨度 ", "Span ") + span, c)
    for i, (_, color, name) in enumerate(kinds):
        fig.text(.065 + i*.17, .945, "●", color=color, fontsize=12, va="center")
        fig.text(.083 + i*.17, .945, name, color=c["mute"], fontsize=11, va="center")


def latency(fig, c, t):
    runs = rows("stream_runs.csv")
    ax = fig.add_axes([.062, .16, .40, .62])
    names = {"pure": t("纯 π0.5", "π0.5"), "vision": t("视觉对准", "Visual align")}
    for i, r in enumerate(runs):
        infer, rtt = float(r["mean_infer_ms"]), float(r["mean_rtt_ms"])
        ax.bar(i, infer, width=.56, color=c["a"])
        ax.bar(i, rtt-infer, bottom=infer+1.5, width=.56, color=c["b"])
    ax.axhline(400, color=c["ink"], lw=1.2)
    ax.annotate(t("执行 6 步动作的时长", "Duration of six executed steps"), (0, 400), xytext=(-10, 8), textcoords="offset points", fontsize=10.5)
    ax.set(xticks=range(len(runs)), ylim=(0, 460), yticks=[0, 100, 200, 300, 400], xlabel=t("10 次真机流式测试", "Ten robot streaming runs"))
    ax.set_xticklabels(range(1, len(runs)+1))
    for x, color, name in ((.0, c["a"], t("推理", "inference")), (.2, c["b"], t("传输与编解码", "transport and codec"))):
        ax.text(x, .60, "■", color=color, transform=ax.transAxes, fontsize=11, va="center")
        ax.text(x+.04, .60, name, color=c["mute"], transform=ax.transAxes, fontsize=10.5, va="center")
    bare(ax, c)
    title(ax, t("往返 125 ms，执行窗口 400 ms", "125 ms round trip, 400 ms window"), t("每次测试的平均往返时延 ms", "Mean round trip per run, ms"), c)
    bx = fig.add_axes([.555, .16, .41, .62])
    hist = rows("loop_histogram.csv")
    x = np.array([float(r["interval_ms"]) for r in hist])
    n = np.array([int(r["count"]) for r in hist])
    bx.bar(x+.01, 100*n/n.sum(), width=.016, color=c["a"])
    bx.set(xlim=(9.985, 10.31), xticks=[10, 10.1, 10.2, 10.3], xlabel=t("相邻两拍间隔（ms）", "Interval between ticks (ms)"))
    bx.yaxis.set_major_formatter(lambda v, _: f"{v:.0f}%")
    bare(bx, c)
    total = sum(int(r["ticks"]) for r in rows("loop_timing.csv"))
    title(bx, t("控制周期最长 10.28 ms", "The longest control tick is 10.28 ms"), t(f"9 段录制共 {total:,} 拍 · 不含段间切换", f"{total:,} ticks in nine recordings · segment gaps excluded"), c)


FIGURES = dict(system=(system, (12, 6.37)), control=(control, (12, 4.3)), servo=(servo, (12, 4.4)), selection=(selection, (12, 3.7)),
               training=(training, (12, 4.6)), positions=(positions, (12, 4.6)), latency=(latency, (12, 4.3)))

if __name__ == "__main__":
    for name in sys.argv[1:] or FIGURES:
        draw, size = FIGURES[name]
        render(name, draw, size)

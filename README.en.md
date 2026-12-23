# Bimanual Pouring

[中文](README.md) · [Interactive telemetry](https://reyuri.github.io/bimanual-pouring/?lang=en#servo) · [Dataset](https://huggingface.co/datasets/reyqiao/dual-arm-pouring-150) · [Evidence and limits](results/README.md)

**Real-world bimanual manipulation with multi-view perception and π0.5**

Two **ZDL 7-axis arms** pour in either direction between a pair of tea cups. The 14 joints and two grippers form a 16-channel interface on an RK3588 DDS controller. Three RealSense cameras cover the scene, with a D455 at the head and one D405 on each wrist. Paper balls stand in for liquid.

A vision controller collected **150 real-robot demonstrations**. We fine-tuned π0.5 with LoRA on a single A100 and deployed it on Jetson Thor for closed-loop tests.

## Robot demonstrations

**Left · Tracking a moving cup, 7–14 s　|　Right · Bimanual pouring, 26–40 s**<br>
Real-time playback. Paper balls make the transfer between the two CHAGEE cups visible.

https://github.com/user-attachments/assets/766b7c3e-765d-4c79-8981-1ea4a7362702

**Full run · 2×**　Approach, tracking, grasp, pour, return and placement. Original duration 56.8 s.

https://github.com/user-attachments/assets/c09bbe7a-5559-4283-801d-1b1412bc1779

### Six problems the hardware exposed

| Symptom | Evidence | Response |
|---|---|---|
| The arm froze halfway through a pour | The streaming watchdog was fixed at 1.8 s, shorter than a pour path | [Tie the deadline to path length. A C++ test reproduces the freeze and the fix](#c-streaming-core) |
| Tracking error grew linearly with speed | Shifting by about 0.34 s cuts RMS error from **81.7 to 5.1 mrad** | [Re-analysis shows the error is mostly lag, so budget 0.34 s × speed](#where-does-the-tracking-error-come-from) |
| Repeated stops between path segments | 24.58 s segmented against **14.92 s** continuous | [Cosine splices inside one 100 Hz session](#02mode-0--visual-control) |
| Slow training with memory to spare | Nested checkpointing ran every layer forward **three times** | [Remove the nesting, accumulate small micro-batches, +81% throughput](#single-gpu-throughput) |
| The checkpoint with the best joint error was the wrong one | 9k leads on joints, 8k is **24%** better at gripper switching | [Select on the most fragile step of the task](#04π05-fine-tuning-and-checkpoint-selection) |
| Inference slower than execution, so the arms paused | 462 ms per call against a 400 ms execution window | [Split prefix and denoiser, use four steps: **117 ms**](#jetson-thor-latency) |

## 01　System architecture

Both approaches share one control interface. The vision controller executes the task independently and generates training data for π0.5. During deployment, the desktop monitors execution and decides when to take over or hand control back to the policy.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="results/fig/system.en.dark.svg">
  <img src="results/fig/system.en.light.svg" alt="Robot loop, policy branch and training path sharing one 100 Hz streaming controller">
</picture>

| Platform | Role |
| --- | --- |
| **Control** · RTX 3080 desktop | Capture, perception, 14-DoF planning, FastHarness checks and a 100 Hz C++ control daemon |
| **Training** · A100 40 GB | LeRobot data preparation, π0.5 LoRA fine-tuning and offline validation |
| **Inference** · Jetson Thor T5000 | Receive observations over Gigabit Ethernet and return action chunks. The desktop executes a prefix and sends new observations |

## 02　Mode 0 · Visual control

**151 of [164 trials](data/attempts.csv) passed the automated acceptance checks (92.1%).**

<table>
<thead><tr><th width="160">Stage</th><th>Implementation</th></tr></thead>
<tbody>
<tr><td>Head localization</td><td>Accumulate five D455 point clouds, keep points 25–165 mm above the table and reject outliers. To correct the bias toward the visible front wall, take the 10th percentile along the viewing ray and add a 38 mm cup radius.</td></tr>
<tr><td>Wrist refinement</td><td>At pre-grasp, combine <strong>YOLO11n-seg</strong> masks with D405 depth. Use forward kinematics at the image timestamp to map the refined cup centers into the base frame.</td></tr>
<tr><td>Grasp checks</td><td>Stop each arm independently after two consecutive near readings between the fingers. Thresholds are 64 mm on the left and 65 mm on the right. Recheck at 90 mm after closure and 92 mm before pouring.</td></tr>
<tr><td>Pouring</td><td>Assign the receiving and pouring roles. Solve paired inverse kinematics and check swept clearance. Keep the receiver steady while the other cup approaches, tilts and returns upright. Place both cups together.</td></tr>
</tbody>
</table>

**Tracking in motion.** With at least 42 mm left to approach, an 8 mm target shift triggers replanning. Each correction is capped at 95 mm. The controller blends in the updated path after clearance checks and holds the other arm if it is already in position. The opening clips show this controller. [Geometry and blending](scripts/control_core.py)

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="results/fig/control.en.dark.svg">
  <img src="results/fig/control.en.light.svg" alt="Left: three target updates during the approach. Right: pour duration against peak error at each speed">
</picture>

<sub>Left: [three target updates](data/splices.json). Right: [pour and return telemetry](data/pour.csv), one recording per speed.</sub>

**Why 0.25 rad/s?** The continuous trajectory cut pour-and-return time from 24.58 to **14.92 s (−39.3%)** and reduced peak tracking error from 0.0966 to 0.0892 rad. Increasing speed to 0.29 rad/s saved another 1.89 s but raised peak error to 0.1051 rad.

### Where does the tracking error come from?

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="results/fig/servo.en.dark.svg">
  <img src="results/fig/servo.en.light.svg" alt="Left: commanded and measured J5 angle. Right: RMS error before and after time alignment">
</picture>

Across four speeds, peak error is almost proportional to speed, with a slope of 0.358 s and R² = 0.997. Shifting the command by 324 – 344 ms removes 93% – 95% of the RMS error on the right J5. The arm follows the same path and simply arrives later.

The 0.34 s is not all pure delay. A delay plus a first-order lag gives the smallest residual at all four speeds, with about **0.10 s of delay and 0.24 s of lag** at 0.25 rad/s. Once the command stops, the arm closes the remaining gap more and more slowly.

This result comes from re-analyzing the telemetry after the project and points to the next step. The path shape is already accurate, so sending commands earlier is the first thing to try. Estimate the offset as **total lag × speed** before raising the speed, and let it decay before any motion that needs precise alignment. [Script](scripts/servo_lag.py) · [Fit results, in Chinese](results/README.md#总滞后的拟合方法) · [Drag the shift on the web page](https://reyuri.github.io/bimanual-pouring/?lang=en#servo)

### C++ streaming core

[stream_core.hpp](control/stream_core.hpp) is a standalone version of the robot's streaming logic. One header, no robot SDK.

| Mechanism | Purpose |
|---|---|
| Two-path cosine blend | Old and new paths keep their own clocks and cross-fade over 120 ms. Feed-forward velocity includes the changing weight |
| Feed-forward plus proportional correction | Path velocity + 8 × position gap, limited to 0.34 rad/s and 2.2 rad/s² |
| Path-aware watchdog | Deadline of max(1.8 s, path duration + 1.5 s). The arm brakes and holds if the planner goes silent |
| Tick clamp | Each step uses 1 – 15 ms, so a late callback cannot cause a jump |

The [test program](control/stream_test.cpp) switches to a path 0.05 rad away while moving. The largest single step is 0.0034 rad. With the watchdog fixed at 1.8 s again, a 6 s pour stops at 0.47 of 1.50 rad, matching the freeze seen on the robot.

### Camera calibration

Each camera took 22 ChArUco images, three of them held out from the intrinsic fit. Hand-eye calibration was checked for consistency on held-out poses.

| Camera | Mount | Intrinsic reprojection | Held-out translation, mean / max | Held-out rotation, mean |
|---|---|---:|---:|---:|
| Head D455 | Fixed | 0.22 px | 5.42 / 8.71 mm | 0.34° |
| Left D405 | On the arm | 0.08 px | 0.78 / 0.90 mm | 0.08° |
| Right D405 | On the arm | 0.13 px | 1.00 / 1.22 mm | 0.08° |

The head extrinsics are chained through the left wrist camera and are five to seven times less consistent. The head camera therefore only provides a coarse position, and the wrists must re-estimate the cup before every grasp.

## 03　Automatic demonstration collection

Mode 0 provided a reliable way to generate data. At the end of each run, the controller samples new cup positions and checks that it can both place the cups and grasp them again. This supports consecutive trials and deliberate deviations followed by corrections.

[**Dual-Arm Pouring 150 on Hugging Face**](https://huggingface.co/datasets/reyqiao/dual-arm-pouring-150) · LeRobot v3.0 · 15 Hz · 166,755 frames · 3.09 hours

| Direction | Nominal | Grasp correction | Pour alignment correction | Total |
| --- | ---: | ---: | ---: | ---: |
| Right → Left | 50 | 12 | 13 | 75 |
| Left → Right | 50 | 12 | 13 | 75 |
| **Total** | **100** | **24** | **26** | **150** |

**Initial positions.** The observed X and Y spans were **113.8 × 82.8 mm** for the left cup and **122.6 × 92.4 mm** for the right. Each point represents one initial estimate. Each axis starts at the minimum for that cup. [Position and offset data](data/cup_positions.csv)

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="results/fig/positions.en.dark.svg">
  <img src="results/fig/positions.en.light.svg" alt="150 starting positions per cup, colored by standard, grasp correction and pour-alignment correction">
</picture>

**Deliberate corrections.** In 24 episodes the pouring arm first deviated laterally by **16.6–23.9 mm** during approach. In another 26, a **28.5–53.5 mm** spatial offset was introduced and corrected during elevated alignment.

**First episode · 1×**　Head D455, left D405 and right D405, from left to right. Each frame includes three synchronized 640 × 480 RGB views, 16-channel state and target commands. Eight English instructions cover the two directions. [Schema](dataset/README.md) · [Episode split](dataset/split.json)

https://github.com/user-attachments/assets/165a1f84-7b4d-42bc-b7c8-79126189cfda

<details>
<summary>Alternative playback · full three-view animation</summary>

![Synchronized head and wrist views for the first episode](media/three-views.webp)

</details>

## 04　π0.5 fine-tuning and checkpoint selection

**Input**　Three RGB views, an English instruction and a 16-channel state.<br>
**Output**　A 20 × 16 action chunk spanning 1.33 s. Joint targets are relative to the observation-time angles. Gripper commands are absolute.

The split holds out **10 complete episodes** and uses 140 for training and normalization. SigLIP stays frozen. LoRA (rank 32, α=64) adapts attention Q/K/V/O and the multimodal projector. The action input/output projections and time MLP train in full. Training ran for 10,000 updates with a learning rate of 1e−4 and 350 warmup steps.

<table>
<thead><tr><th width="172">Experiment</th><th>Evidence and trade-offs</th></tr></thead>
<tbody>
<tr><td><a href="data/action_space.csv">Action encoding</a></td><td>In a separate 100-episode pilot with 570 evaluation frames, relative joint targets reduced first-step MAE from 0.01185 to 0.00557 rad, about <strong>53%</strong>.</td></tr>
<tr><td><a href="data/validation.csv">Horizon</a></td><td>On the 150-episode dataset, the 30- and 20-step models each trained for 1,000 updates. The shorter horizon cut full-chunk MAE by 28.2%, partly by omitting distant targets. At the same sixth step MAE fell <strong>6.9%</strong> while gripper transition error rose 17.3%.</td></tr>
<tr><td><a href="data/validation.csv">Checkpoint</a></td><td>Compare 7k through 10k and an average of 8k and 9k (SWA) on 775 validation frames. The 9k model minimized joint MAE. <strong>8k minimized gripper transition error</strong> and was deployed.</td></tr>
</tbody>
</table>

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="results/fig/selection.en.dark.svg">
  <img src="results/fig/selection.en.light.svg" alt="Joint and gripper error of five checkpoints, with the deployed 8k in blue">
</picture>

Closing late can miss the cup. Opening early can drop it. Compared with 10k, 8k increased joint MAE by 2.9% but reduced transition-window MAE from 0.1442 to 0.1031 (**−28.5%**). [Evaluation methods](results/README.md)

### Single-GPU throughput

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="results/fig/training.en.dark.svg">
  <img src="results/fig/training.en.light.svg" alt="Update time, peak memory and forward passes for nine checkpointing configurations">
</picture>

Gradient checkpointing trades time for memory. By default the framework also wrapped the whole network, so the backward pass rebuilt all 18 layers and then rebuilt each one again, for **three forward passes** per layer. Removing the outer wrapper leaves two. A smaller micro-batch then frees enough memory to disable checkpointing altogether, leaving one. In the [minimal reproduction](training/nested_checkpoint.py), gradients agree across configurations to about 1e−16.

Together with BF16 and SDPA in the frozen vision encoder and a sequence cap of 112 instead of 200, update time fell from about 4.82 s to **2.662 s**. That is **81%** more throughput, and 10,000 updates took about eight hours. [All nine configurations](data/checkpoint_bench.csv)

### Why train π0.5 with 92% collection acceptance?

A different cup can require retuning the radius prior, depth thresholds and alignment poses. The geometric controller provides a measurable baseline and demonstrations of corrective actions. The learning experiment asks whether one policy can switch roles from language, adjust to observations and identify stages where geometric control is still necessary.

## 05　Four control modes on hardware

Mode 0 generated the demonstrations. Modes 1–3 used the same frozen 8k checkpoint with increasing execution support.

<table>
<thead><tr><th width="180">Mode</th><th>Controller</th><th>Observations</th></tr></thead>
<tbody>
<tr><td><strong>0&nbsp;·&nbsp;Visual&nbsp;control</strong></td><td>Perception, paired planning, independent grasp checks and online tracking</td><td>151/164 collection attempts accepted across both directions</td></tr>
<tr><td><strong>1&nbsp;·&nbsp;π0.5</strong></td><td>Policy actions with low-level limits and streaming</td><td>Both runs stopped on stalls. A missed grasp could go undetected through lifting</td></tr>
<tr><td><strong>2&nbsp;·&nbsp;Alignment</strong></td><td>Geometry handles pre-grasp and high alignment through 65° of tilt, then hands back to π0.5</td><td>1 return home, 2 stall stops, 1 placement planning error</td></tr>
<tr><td><strong>3&nbsp;·&nbsp;FastHarness</strong></td><td>Adds collision checks, gripper guards, stall recovery and soft placement</td><td>2 returns home and 2 stall stops across four runs including a shifted-cup trial</td></tr>
</tbody>
</table>

The [10 right-to-left development runs](data/rollouts.csv) used different settings. Returning home is a controller end state and does not establish successful transfer.

### Jetson Thor latency

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="results/fig/latency.en.dark.svg">
  <img src="results/fig/latency.en.light.svg" alt="Left: mean round trip in ten streaming runs. Right: distribution of control intervals">
</picture>

Each π0.5 call encodes images and language, then denoises the action several times. The images and language never change within a request, so the prefix runs once and every denoising step reuses its cached keys and values.

| Stage | Per call | Main changes |
|---|---:|---|
| Early deployment | 462 ms | Mean of 160 requests |
| Two compiled graphs, 10 steps | 161 ms | Prefix 79 ms + denoising 81 ms, one batched pass for the three images, merged LoRA weights, SDPA, fixed sequence length |
| Two compiled graphs, 4 steps | **117 – 118 ms** | [Ten streaming runs](data/stream_runs.csv), 125 ms mean round trip |

The first call spends about 69 s compiling and timing settles by the fourth, so the server runs [five warmup calls](data/thor_warmup.csv) before accepting requests. The fast path differs from the eager implementation by 0.0015 rad on average. [two_graph.py](inference/two_graph.py) shows the same split on a reduced model: ten prefix passes become one and the outputs are bit-identical.

Six actions at 15 Hz span about 400 ms, so the next prediction arrives while the arms are still moving.

### Removing stop-and-wait gaps

1. **Prefetch.** Thor compiles the vision-language prefix and denoising step separately and uses four denoising steps instead of ten. Execute six of 20 predicted steps. Start with 150 ms of lead time, then use the last five round trips’ mean plus 25 ms.
2. **Align predictions.** Blend the unexecuted tail with the first three steps of the next prediction for the 14 joints only. Preserve gripper timing and scale each arm’s increment vector as a whole to preserve direction. [Action adapter](scripts/policy_core.py)
3. **Stream commands.** Maintain one 100 Hz C++ session and cross-fade paths over 120 ms with a cosine weight. [Nine recordings](data/loop_timing.csv) with 45,759 ticks show a median interval of 10.06 ms and a maximum of 10.28 ms.

### Recovering from a stall

In the [shifted-cup trial](data/hybrid.json), the stall detector fired at **115.1°**. At cycle 39, FastHarness stopped the stream, sampled the joints again, planned the return to upright and handed back to π0.5. At cycle 54 the controller lowered the hovering right cup. The arms returned home with open grippers at cycle 87.

![Animated replay of the planned right cup tilt during cycle 39](media/recovery.webp)

*2× planned motion reconstructed from [49 waypoints](data/recovery.csv). After resampling, the recovery plan starts at 109.6° and returns upright in 12.88 s. This visualization shows planned angles only.*

### Generalization and robustness checks

| Test | Method and result |
| --- | --- |
| **Cup position** | Across 10 held-out episodes, joint MAE was **5.57 mrad** in the near/middle group, **5.15 mrad** in the far group and 6.17 mrad in the recovery group. |
| **Paraphrases** | Replacing the main instruction with less frequent training phrases increased joint MAE by **0.51 mrad** on matched frames. |
| **Direction swap** | Hold images, state and sampling noise fixed and reverse the instruction. The action change agreed with the demonstration reference in **24 of 40** comparisons, leaving room to improve directional control. |
| **Physical disturbance** | Mode 0 updated a moving target repeatedly. In Mode 3 the left wrist corrected its pre-grasp estimate by **52.6 mm** and execution continued. This is a visual correction magnitude. |

The first three checks use [offline 8k validation](data/robustness.json) with fixed cup geometry. The hardware tests included visual assistance. Systematic testing with new cups and larger disturbances remains open.

## 06　Code and reproduction

| File | Content |
|---|---|
| [control/](control/) | C++17 streaming core and hardware-free test |
| [scripts/control_core.py](scripts/control_core.py) · [policy_core.py](scripts/policy_core.py) | Cup localization, grasp debounce, chunk blending, stall detection |
| [inference/two_graph.py](inference/two_graph.py) | Prefix and denoiser split, KV-cache equivalence |
| [training/nested_checkpoint.py](training/nested_checkpoint.py) | Forward counts and gradient parity under nested checkpointing |
| [scripts/servo_lag.py](scripts/servo_lag.py) | Total lag from the public telemetry, split into delay and first-order lag |
| [scripts/reproduce.py](scripts/reproduce.py) | Recompute the collection, control, latency and training metrics |

~~~bash
python -m pip install -r requirements.txt
python scripts/reproduce.py                 # recompute metrics
python scripts/servo_lag.py                 # total lag, delay and first-order part
g++ -std=c++17 -O2 -o stream_test control/stream_test.cpp && ./stream_test
python inference/two_graph.py               # needs PyTorch, CPU is enough
python training/nested_checkpoint.py
~~~

## 07　Next steps

- Freeze weights and calibration. Compare all four modes on matched starts in both directions, varying cup diameter, height, starting position and displacement independently.
- Score stable grasps, paper transfer and collision-free placement. Report unassisted success, system completion, intervention stage and elapsed time separately.

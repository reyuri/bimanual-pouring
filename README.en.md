# Bimanual Pouring

**Real-world bimanual manipulation with multi-view perception and π0.5** · [中文](README.md)

Two **ZDL 7-axis arms** pour in either direction between a pair of tea cups. The 14 joints and two grippers form a 16-channel interface on an RK3588 DDS controller. Three RealSense cameras cover the scene, with a D455 at the head and one D405 on each wrist. Paper balls stand in for liquid.

A vision controller collected **150 real-robot demonstrations**. We fine-tuned π0.5 with LoRA on a single A100 and deployed it on Jetson Thor for closed-loop tests.

## Robot demonstrations

**Left · Tracking a moving cup, 7–14 s　|　Right · Bimanual pouring, 26–40 s**<br>
Real-time playback. Paper balls make the transfer between the two CHAGEE cups visible.

https://github.com/user-attachments/assets/766b7c3e-765d-4c79-8981-1ea4a7362702

**Full run · 2×**　Approach, tracking, grasp, pour, return and placement. Original duration 56.8 s.

https://github.com/user-attachments/assets/c09bbe7a-5559-4283-801d-1b1412bc1779

## 01　System architecture

Both approaches share one control interface. The vision controller executes the task independently and generates training data for π0.5. During deployment, the desktop monitors execution and decides when to take over or hand control back to the policy.

![Visual control and VLA learning share the same 100 Hz servo controller](results/system.en.png)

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

![Online target updates and the trade-off between duration and tracking error](results/control.png)

*Figure 2. Left, cup-center displacement across [three successive target updates](data/splices.json). Right, [pour and return](data/pour.csv) at different speeds. Lower and further left means less tracking error and a shorter cycle.*

**Why 0.25 rad/s?** The continuous trajectory cut pour-and-return time from 24.58 to **14.92 s (−39.3%)** and reduced peak tracking error from 0.0966 to 0.0892 rad. Increasing speed to 0.29 rad/s saved another 1.89 s but raised peak error to 0.1051 rad.

## 03　Automatic demonstration collection

Mode 0 provided a reliable way to generate data. At the end of each run, the controller samples new cup positions and checks that it can both place the cups and grasp them again. This supports consecutive trials and deliberate deviations followed by corrections.

[**Dual-Arm Pouring 150 on Hugging Face**](https://huggingface.co/datasets/reyqiao/dual-arm-pouring-150) · LeRobot v3.0 · 15 Hz · 166,755 frames · 3.09 hours

| Direction | Nominal | Grasp correction | Pour alignment correction | Total |
| --- | ---: | ---: | ---: | ---: |
| Right → Left | 50 | 12 | 13 | 75 |
| Left → Right | 50 | 12 | 13 | 75 |
| **Total** | **100** | **24** | **26** | **150** |

**Initial positions.** The observed X and Y spans were **113.8 × 82.8 mm** for the left cup and **122.6 × 92.4 mm** for the right. Each point represents one initial estimate. Each axis starts at the minimum for that cup. [Position and offset data](data/cup_positions.csv)

![150 initial positions for each cup](results/positions.png)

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
<tr><td><a href="data/throughput.csv">Throughput</a></td><td>Remove nested activation checkpointing, use BF16 and SDPA for the frozen vision encoder, and reduce the sequence cap from 200 to 112. Microbatch 8 with four accumulation steps kept the effective batch at 32. Update time fell from about 4.82 to 2.662 s, increasing throughput by <strong>81%</strong>.</td></tr>
<tr><td><a href="data/validation.csv">Checkpoint</a></td><td>Compare 7k through 10k and an average of 8k and 9k (SWA) on 775 validation frames. The 9k model minimized joint MAE. <strong>8k minimized gripper transition error</strong> and was deployed.</td></tr>
</tbody>
</table>

![Checkpoint comparison with 8k highlighted in teal](results/selection.png)

Closing late can miss the cup. Opening early can drop it. Compared with 10k, 8k increased joint MAE by 2.9% but reduced transition-window MAE from 0.1442 to 0.1031 (**−28.5%**). [Evaluation methods](results/README.md)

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

Mean inference time per run ranged from **117.0 to 118.3 ms** across [10 streaming tests](data/stream_runs.csv). The fastest run averaged **117.0 ms** for inference and **125.2 ms** round trip over 35 requests. Six actions at 15 Hz span about 400 ms, leaving time to prepare the next prediction while the arms are moving.

### Removing stop-and-wait gaps

1. **Prefetch.** Thor compiles the vision-language prefix and denoising step separately and uses four denoising steps instead of ten. Execute six of 20 predicted steps. Start with 150 ms of lead time, then use the last five round trips’ mean plus 25 ms.
2. **Align predictions.** Blend the unexecuted tail with the first three steps of the next prediction for the 14 joints only. Preserve gripper timing and scale each arm’s increment vector as a whole to preserve direction. [Action adapter](scripts/policy_core.py)
3. **Stream commands.** Maintain one 100 Hz C++ session and cross-fade paths over 120 ms with a cosine weight. [Approach telemetry](data/approach.csv) measured 99.4 Hz with a maximum interval of 10.275 ms.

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

## 06　Next steps

- Freeze weights and calibration. Compare all four modes on matched starts in both directions, varying cup diameter, height, starting position and displacement independently.
- Score stable grasps, paper transfer and collision-free placement. Report unassisted success, system completion, intervention stage and elapsed time separately.

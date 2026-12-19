# Bimanual Pouring

**Real-world bimanual manipulation with multi-view perception and π0.5** · [中文](README.md)

A vision controller collected **150 real-robot demonstrations** for LoRA fine-tuning on one A100. The resulting policy ran on Jetson Thor in a closed loop with two 7-axis arms. The task spans tracking, grasping, pouring in either direction and putting both cups down. Two events shaped the design. A cup can move after the reach starts, and a learned policy can stall while holding a tilted cup.

### The red cup moves during the reach

The left arm updates its grasp target in motion as the right arm grasps the blue cup. The arms bring the rims together and pour from blue to red. This recording shows **Mode 4+**, the visual servo controller. Paper balls stand in for water in two thin-walled CHAGEE cups.

**Left · tracking, 7–14 s**　|　**Right · pouring, 26–40 s**<br>
Both clips use the full frame of the same recording at 1×. The left clip plays twice to match the right.

https://github.com/user-attachments/assets/766b7c3e-765d-4c79-8981-1ea4a7362702

**Full run · 2×**　The complete 56.8-second recording, from the initial reach to placement.

https://github.com/user-attachments/assets/c09bbe7a-5559-4283-801d-1b1412bc1779

<details>
<summary>Reverse direction · red into blue, a separate collection run at 2×</summary>

https://github.com/user-attachments/assets/eb5f56d8-f1d8-4670-9f12-b948241dad3f

</details>

## 01　Task and architecture

Each arm holds a deformable cup. The receiving arm must keep its cup steady while the other tilts around the rim, leaving clearance between wrists, fingers and cups. Two approaches share the same platform.

- **Visual control and collection.** Estimate global cup positions, refine each grasp at the wrist, plan both arms together and automatically check and save demonstrations.
- **Policy learning and deployment.** Predict actions from three images, an instruction and proprioception. Introduce visual alignment, action checks and recovery progressively, logging when control changes hands.

![Visual demonstrations, training and closed-loop execution on Jetson Thor and the desktop](results/system.svg)

| Platform | Role |
| --- | --- |
| ZDL dual arm · RK3588 DDS controller | 7 joints and a gripper per arm, 16 control channels. One RealSense D455 at the head and a D405 on each wrist |
| Control · RTX 3080 desktop | Camera capture, perception, 14-DoF planning, FastHarness checks and a 100 Hz C++ control daemon |
| Training · A100 40 GB | LeRobot data preparation, π0.5 LoRA fine-tuning and offline validation |
| Inference · Jetson Thor T5000 | Receives observations over Gigabit Ethernet and returns action chunks. The desktop executes a prefix and sends fresh observations |

## 02　Mode 4 · Automatic demonstrations with visual control

**151 of [164 collection attempts](data/attempts.csv) passed the automated checks (92.1%).** Retries count toward the denominator. Pairing the directions retained 150 demonstrations. The checks did not measure transferred volume. Mode 4+ added online tracking and continuous pouring after the collection baseline.

| Stage | Implementation |
| --- | --- |
| Global localization | Accumulate five D455 depth frames. Keep points 25–165 mm above the tabletop and remove outliers on each side. The visible surface is biased toward the camera. Estimate the front wall at the 10th percentile along the viewing ray and add a 38 mm radius to recover the center. |
| Wrist refinement | At pre-grasp, combine local masks with D405 depth near each estimate. Forward kinematics at the image timestamp maps each estimate into the robot base frame. |
| Independent stops | Measure depth between the fingers. Stop each arm on two consecutive near readings, with thresholds of 64 mm on the left and 65 mm on the right. Recheck at 90 mm after closure and 92 mm before pouring to detect missed grasps. |
| Coordinated pouring | Assign pouring and receiving roles by direction. Solve for both arms and check swept clearance through lifting, alignment, tilting, return and placement. |

**Tracking a moving cup.** While an arm is still approaching and at least 42 mm from its target, an 8 mm shift can trigger replanning. Each update is capped at 95 mm. After workspace and clearance checks, the controller blends in the new path while a seated arm holds position. [Geometry and trajectory code](scripts/control_core.py)

In a [separate instrumented run](data/splices.json), three consecutive updates were accepted. The estimated cup center ended **103.7 mm** from its initial position. This measurement belongs to that log alone.

![Left cup displacement in a separate tracking run and the speed versus tracking error trade-off](results/control.png)

**Speed versus tracking error.** A continuous trajectory with a revised speed profile at 0.25 rad/s shortened the pour-and-return segment from **24.58 to 14.92 s (−39.3%)**. Peak joint tracking error fell from 0.0966 to 0.0892 rad. At 0.29 rad/s the segment took 13.03 s, but peak error rose to 0.1051 rad. [One trace per setting](data/pour.csv) covers this segment only.

### Why train π0.5 with 92% collection acceptance?

A different cup can require retuning the radius prior, depth thresholds and alignment poses. The geometric controller provides both a measurable baseline and demonstrations of corrective actions. The learning experiment asks whether one policy can switch roles from language, adjust to observations and reduce the need for task-specific control. Transfer to unfamiliar cup geometries remains untested.

## 03　Demonstration dataset

[**Dual-Arm Pouring 150 on Hugging Face**](https://huggingface.co/datasets/reyqiao/dual-arm-pouring-150) · LeRobot v3.0 · 15 Hz · 166,755 frames · 3.09 hours · 73.1 s median duration

| Direction | Nominal | Grasp correction | Pour alignment correction | Total |
| --- | ---: | ---: | ---: | ---: |
| Right blue → left red | 50 | 12 | 13 | 75 |
| Left red → right blue | 50 | 12 | 13 | 75 |
| **Total** | **100** | **24** | **26** | **150** |

One third of the episodes include deliberate offsets followed by corrections. Each frame contains three 640 × 480 RGB views, a 16-channel measured state and target commands in the same order. Eight English instructions describe the two directions. See the [schema](dataset/README.md) and [episode split](dataset/split.json).

**First episode · 1×**　Head D455, left D405 and right D405, from left to right. The head view captures relative cup positions while the wrist views show the cup walls entering the grippers.

https://github.com/user-attachments/assets/74c2fcee-b0d1-41a2-9931-de2b91f76eb6

## 04　π0.5 fine-tuning and checkpoint selection

**Input**　Three RGB views (320 × 240 training copy), an English instruction and a 16-channel state.<br>
**Output**　A 20 × 16 action chunk spanning 1.33 s. Each joint target is relative to the observation-time angle. Both grippers use absolute commands.

The split holds out **10 complete episodes** and uses the other 140 for training and normalization statistics. SigLIP stays frozen. LoRA (rank 32, α=64) adapts attention Q/K/V/O and the multimodal projector. The action input/output projections and time MLP train in full. Training ran for 10,000 updates with a learning rate of 1e−4 and 350 warmup steps.

| Decision | Evidence and trade-off |
| --- | --- |
| [Action representation](data/action_space.csv) | In a separate 100-episode pilot with 570 evaluation frames, relative joint targets reduced first-step MAE from 0.01185 to 0.00557 rad, about **53%**. |
| [Prediction horizon](data/validation.csv) | On the 150-episode dataset, the 30- and 20-step models each trained for 1,000 updates. The shorter horizon reduced full-chunk MAE by 28.2%, partly because it omits distant targets. At the same sixth step MAE fell **6.9%** while gripper transition error rose 17.3%. |
| [Single-GPU throughput](data/throughput.csv) | Remove nested activation checkpointing, run the frozen vision branch with BF16 and SDPA, and cap sequence length at 112 instead of 200. Microbatch 8 with four accumulation steps kept the effective batch at 32. Update time fell from about 4.82 to 2.662 s, increasing throughput by **81%**. |
| [Checkpoint selection](data/validation.csv) | Compare 7k through 10k and a weight average of 8k and 9k (SWA) on 775 validation frames. The 9k model minimized joint MAE. **8k minimized gripper transition error** and was deployed. |

![Joint and gripper errors across checkpoints. Teal marks the deployed 8k checkpoint.](results/selection.png)

Closing late can miss the cup. Opening early can drop it. Compared with 10k, 8k increased joint MAE by 2.9% but reduced transition-window MAE from 0.1442 to 0.1031 (**−28.5%**). These [offline metrics](results/README.md) were used for model selection. Weights and per-frame predictions are unavailable.

## 05　Four control modes on hardware

Mode 4 generated the demonstrations. Modes 1–3 used the same frozen 8k checkpoint with increasing execution support.

| Mode | Controller | Observations |
| --- | --- | --- |
| **4 · Visual control** | Perception, paired planning and grasp checks. Mode 4+ adds online tracking and continuous pouring | 151/164 attempts accepted. Tracking tested separately |
| **1 · π0.5** | Policy actions with low-level motion limits and streaming | Both runs stopped on stalls. A missed grasp could go undetected through lifting |
| **2 · π0.5 + alignment** | Geometry handles pre-grasp and high alignment through 65° of tilt, then hands back to the policy while anchoring the receiver | 1 return home, 2 stall stops, 1 placement planning error |
| **3 · π0.5 + FastHarness** | Adds swept collision checks, gripper guards, stall recovery and soft placement | 2 returns home, 2 stall stops, including one shifted-cup trial across the four runs |

The [10 right-to-left development runs](data/rollouts.csv) varied in configuration and disturbance. Returning home is a controller end state. Successful transfer requires separate observation.

### Removing stop-and-wait gaps

The original controller braked at every chunk boundary while waiting for inference. The revised loop keeps the servo running and prepares the next chunk concurrently.

1. **Prefetch.** Thor compiles the vision-language prefix and denoising step separately and uses four denoising steps instead of ten. Execute six of the 20 predicted steps and request the next chunk ahead of the planned splice. The lead time starts at 150 ms and then uses the last five round trips’ mean plus 25 ms.
2. **Align predictions.** Blend the unexecuted tail with the first three steps of the next prediction for the 14 joints only. Preserve gripper timing and scale each arm’s increment vector as a whole to preserve direction. [Action adapter](scripts/policy_core.py)
3. **Stream commands.** Maintain one 100 Hz C++ session and cross-fade paths over 120 ms with a cosine weight. [Approach telemetry](data/approach.csv) measured 99.4 Hz with a maximum interval of 10.275 ms.

[Timing logs](data/latency.csv) show 461.7 ms mean inference across 160 early requests. In one shifted-cup hybrid run, 83 requests averaged **117.9 ms** of inference and **125.8 ms** round trip. P95 round trip was **127.5 ms**. Multiple settings changed between runs.

### Recovering from a stall

In the [shifted-cup trial](data/hybrid.json), the left wrist corrected the pre-grasp estimate by 52.6 mm. At cycle 18, the clearance check selected a slower candidate. Vision took over alignment at cycle 22. When the right cup stalled at **115.1°** at cycle 39, the recovery controller returned it upright. The arms prepared for placement, lowered the right cup and returned home with open grippers at cycle 87.

## 06　Next steps

The current evidence covers fixed cups, bidirectional collection, visual tracking and closed-loop policy runs. Correction examples contributed to training and the shifted-cup recovery used geometric assistance. **Systematic generalization tests with new cups and larger disturbances remain open.**

- Freeze weights and calibration. Compare all four modes in both directions on matched starts, varying cup diameter, height, starting position and displacement independently.
- Score stable grasps, paper transfer and collision-free placement. Report unassisted success, system completion, intervention stage and elapsed time separately.

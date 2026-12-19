# Bimanual Pouring: Visual Servoing and VLA Control

Real-world bimanual pouring with online visual servoing, π0.5 fine-tuning, and closed-loop control.

**The operator moves the red cup during approach (estimated displacement >6 cm).** The left arm adjusts its path on the fly. Both arms grasp, pour, return upright and place the cups.

[Full trial](media/tracking.mp4) · [Reverse direction](media/reverse.mp4) · [Three-camera replay](media/three-views.mp4) · [Hugging Face · 150 episodes](https://huggingface.co/datasets/reyqiao/dual-arm-pouring-150) · [中文](README.md)

[![Online tracking at 1× and subsequent pouring at 2×](media/track-and-pour.gif)](media/tracking.mp4)

*Two excerpts from the same geometry-controlled run, 7–14 s at 1× and 26–40 s at 2×. The footage is cropped with some background details blurred. Paper balls stand in for liquid.*

| Experiment | Observation |
|---|---|
| [Online visual servoing](data/splices.json) | Three acknowledged trajectory updates in a separate trial with **103.7 mm** estimated net cup displacement. |
| [Pour and return](data/pour.csv) | **24.58 → 14.92 s** at 0.25 rad/s, with peak joint tracking error down from 0.0966 to 0.0892 rad. |
| [Demonstrations](data/attempts.csv) | **150 episodes** selected from 151 accepted attempts out of 164. Half in each direction, 50 with scripted corrections. |
| [Hybrid π0.5 rollout](data/hybrid.json) | **117.9 ms** mean inference, 125.8 ms round trip over 83 requests on Thor. |

## Tracking a moving cup

A head-mounted D455 estimates both cup centers. Two wrist D405 cameras refine the estimates during approach. Updated paths are checked for clearance and blended over 120 ms in a 100 Hz controller. Each gripper stops independently using local depth.

![Net cup displacement and time versus tracking error](results/control.png)

Each speed setting represents one recorded pour-and-return segment. The fastest setting took 13.03 s but increased peak error to 0.1051 rad.

## From demonstrations to closed-loop control

[![D455 head and two D405 wrist views](media/three-views.jpg)](media/three-views.mp4)

- **Train.** 140 episodes for training, 10 for validation. π0.5 LoRA predicts relative joint targets and absolute gripper commands. At the same sixth prediction step, shortening the horizon from 30 to 20 reduced joint MAE by 6.9% while increasing gripper transition error by 17.3%. Checkpoint 8k traded slightly higher joint error for better gripper transitions. [Validation metrics](data/validation.csv)
- **Deploy.** Both recorded pure streaming trials stopped on stalls. The hybrid controller added pregrasp and elevated alignment, action checks and recovery. One right-to-left rollout logged a 52.6 mm wrist correction and a stall recovery near 115° before soft placement. Across [ten development runs](data/rollouts.csv), three returned home, six stopped on stalls and one failed during placement planning. Configurations varied. Exit status does not measure successful transfer.
- **Evaluate next.** Vary cup geometry, starting pose and disturbance magnitude separately. Report unassisted success, assisted completion, interventions and cycle time. Unseen cups and liquid transfer remain untested.

## Reproduce the figures

~~~bash
python -m pip install -r requirements.txt
python scripts/reproduce.py
python -m unittest discover -s scripts -v
~~~

Tested on Python 3.9. [Summary](results/summary.json) · [Action adapter](scripts/policy_core.py) · [Tracking logic](scripts/control_core.py). Model errors are archived aggregates. For an independent state-hold baseline on the same 775 sampled frames, install requirements-data.txt and run `python scripts/validation_baseline.py --download` (13 MB, in memory). No GPU or robot is required. Hardware drivers, training weights and full training data are excluded.

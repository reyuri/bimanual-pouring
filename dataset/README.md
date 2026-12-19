---
pretty_name: Dual-Arm Pouring 150
language:
- en
tags:
- robotics
- lerobot
- imitation-learning
- bimanual-manipulation
size_categories:
- 100K<n<1M
---

# Dual-Arm Pouring 150

150 real-robot demonstrations of two 7-DoF arms grasping, transferring contents between cups and placing both cups back on a table. Red and blue cups have fixed geometry. Paper balls serve as a visible proxy for liquid.

| Field | Description |
|---|---|
| Format | LeRobot v3.0 · 15 Hz · 166,755 frames · 3.09 hours |
| Cameras | Head D455, left and right D405 wrists · RGB 640 × 480 each |
| State | Measured left joints 1–7, left gripper, right joints 1–7, right gripper |
| Action | Command targets in the same 16-channel order, joint angles in radians |
| Instructions | 8 English task strings · 75 demonstrations per direction |
| Demonstrations | 100 nominal, 24 grasp corrections, 26 pour-alignment corrections |

Example instruction: *Pick up the blue cup and the red cup, and pour from the blue cup into the red cup.*

## Collection and scope

A geometry-based controller generated the demonstrations. Recovery sequences introduce controlled deviations and corrections. These are training examples, not held-out policy evaluations. Program acceptance does not measure transferred volume. Geometry, appearance and workspace diversity are limited.

The recorded v3 export lists all 150 episodes under train. The project separately held out 10 complete episodes for model selection. Training used a 320 × 240 copy. Use training episodes alone to compute normalization statistics.

[Download the full LeRobot v3 dataset on Hugging Face](https://huggingface.co/datasets/reyqiao/dual-arm-pouring-150) · [SHA-256 manifest](SHA256SUMS)

## Check a download

From the repository root, install the optional data dependencies. Replace DATASET_ROOT with the local LeRobot directory.

~~~bash
python -m pip install -r requirements-data.txt
python scripts/check_dataset.py DATASET_ROOT
python scripts/validation_baseline.py --root DATASET_ROOT
~~~

The first script verifies the 36 published data files against the release manifest and checks the structure. It does not decode video. The second runs an offline state-hold baseline with no model weights.

**Local repository contents** · [Schema](info.json) · [140/10 split](split.json) · [Three-view sample](../media/three-views.mp4). Full training shards are not distributed here.

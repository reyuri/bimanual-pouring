"""Rebuild the validation sample and evaluate a state-hold baseline on public data."""
import argparse
import hashlib
import json
from pathlib import Path
from urllib.request import urlopen

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SHARD = "data/chunk-000/file-000.parquet"
URL = "https://huggingface.co/datasets/reyqiao/dual-arm-pouring-150/resolve/main/" + SHARD
ARMS = [*range(7), *range(8, 15)]


def sample_indices(episodes, actions, stride=20):
    """Use one global stride over sorted validation rows and ±5 around gripper changes."""
    edges = np.flatnonzero(
        (episodes[1:] == episodes[:-1])
        & (np.abs(np.diff(actions[:, [7, 15]], axis=0)) > .1).any(axis=1)
    ) + 1
    window = {j for i in edges for j in range(max(0, i-5), min(len(actions), i+6))
              if episodes[j] == episodes[i]}
    return np.array(sorted(window.union(range(0, len(actions), stride)))), len(window)


def hold_errors(episodes, state, actions, selected, offset):
    """Hold the current measured joint angles. Never take a target from the next episode."""
    target = selected + offset
    inside = target < len(actions)
    idx, target = selected[inside], target[inside]
    same = episodes[idx] == episodes[target]
    return np.abs(state[idx[same]][:, ARMS] - actions[target[same]][:, ARMS])


def evaluate(payload):
    import pyarrow as pa
    import pyarrow.parquet as pq

    manifest = (ROOT / "dataset/SHA256SUMS").read_text().splitlines()
    expected = next(row.split()[0] for row in manifest if row.split()[1] == SHARD)
    if hashlib.sha256(payload).hexdigest() != expected:
        raise ValueError("Unexpected Parquet revision or incomplete download")
    split = json.loads((ROOT / "dataset/split.json").read_text())
    table = pq.read_table(pa.BufferReader(payload), columns=[
        "episode_index", "frame_index", "action", "observation.state"
    ])
    ep = table["episode_index"].to_numpy()
    frame = table["frame_index"].to_numpy()
    keep = np.flatnonzero(np.isin(ep, split["val_episodes"]))
    keep = keep[np.lexsort((frame[keep], ep[keep]))]
    ep = ep[keep]
    if not np.array_equal(np.unique(ep), sorted(split["val_episodes"])):
        raise ValueError("Missing validation episode")
    if np.any((ep[1:] == ep[:-1]) & (np.diff(frame[keep]) != 1)):
        raise ValueError("Non-contiguous validation sequence")
    state, action = [np.asarray(table[k].take(keep).to_pylist()) for k in ("observation.state", "action")]
    ids, window = sample_indices(ep, action)
    print(f"Validation rows {len(ep)} | transition window {window} | sampled {len(ids)}")
    if len(ids) != 775:
        raise ValueError("Selection differs from archived evaluation")
    for k in (0, 5, 14):
        errors = hold_errors(ep, state, action, ids, k)
        print(f"k={k:2d}  valid={len(errors)}  state-hold MAE={errors.mean():.6f} rad")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--root", type=Path, help="Downloaded LeRobot directory")
    source.add_argument("--download", action="store_true", help="Fetch only the 13 MB Parquet in memory")
    args = parser.parse_args()
    if args.download:
        with urlopen(URL, timeout=90) as response:
            payload = response.read(14_000_000)
    else:
        payload = (args.root / SHARD).read_bytes()
    evaluate(payload)

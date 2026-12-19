"""Preflight for the full data release. Never authenticates or uploads."""
from pathlib import Path
import hashlib
import argparse
import json

parser = argparse.ArgumentParser()
parser.add_argument("root", type=Path)
root = parser.parse_args().root
manifest = Path(__file__).resolve().parents[1] / "dataset/SHA256SUMS"
entries = [line.split() for line in manifest.read_text(encoding="ascii").splitlines()]
if len(entries) != 36 or len({name for _, name in entries}) != 36:
    raise SystemExit("Invalid release manifest")
for digest, name in entries:
    target = root / name
    if not target.is_file():
        raise SystemExit(f"Missing release file: {name}")
    checksum = hashlib.sha256()
    with target.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            checksum.update(block)
    if checksum.hexdigest() != digest:
        raise SystemExit(f"Checksum mismatch: {name}")
print("36 data file checksums verified")
info = json.loads((root/"meta/info.json").read_text(encoding="utf8"))
if (info["total_episodes"], info["total_frames"], info["fps"]) != (150, 166755, 15):
    raise SystemExit("Unexpected dataset size or fps")
files = sorted((root/"data").glob("chunk-*/*.parquet"))
episodes = sorted((root/"meta/episodes").glob("chunk-*/*.parquet"))
tasks = root/"meta/tasks.parquet"
videos = list((root/"videos").glob("*/*/*.mp4"))
print(f"Data shards: {len(files)}, episode shards: {len(episodes)}, tasks: {tasks.exists()}, videos: {len(videos)}")
if not files or not episodes or not tasks.is_file() or not (root/"meta/stats.json").is_file():
    raise SystemExit("Incomplete LeRobot v3 export. Do not release.")
import pyarrow.parquet as pq
import numpy as np

def require(test, reason):
    if not test:
        raise SystemExit(reason)

lens = np.zeros(150, dtype=int)
for path in files:
    table = pq.read_table(path, columns=["episode_index", "frame_index", "observation.state", "action"])
    for key in ["observation.state", "action"]:
        array = np.asarray(table[key].to_pylist(), dtype=float)
        require(array.shape == (len(table), 16) and np.isfinite(array).all(), key)
    for ep, frame in zip(table["episode_index"].to_pylist(), table["frame_index"].to_pylist()):
        require(0 <= ep < 150 and frame == lens[ep], "Frame sequence mismatch")
        lens[ep] += 1
require(lens.sum() == 166755 and min(lens) > 0, "Frame count mismatch")
meta = [r for f in episodes for r in pq.read_table(f).to_pylist()]
require(sorted(r["episode_index"] for r in meta) == list(range(150)), "Episode index mismatch")
keys = [k for k, v in info["features"].items() if v["dtype"] == "video"]
require(len(keys) == 3 and pq.read_metadata(tasks).num_rows == 8, "Camera or task count mismatch")
ends = {}
for r in sorted(meta, key=lambda x: x["episode_index"]):
    require(r["length"] == lens[r["episode_index"]], "Episode length mismatch")
    for key in keys:
        prefix = "videos/" + key + "/"
        video = root / info["video_path"].format(video_key=key, chunk_index=r[prefix+"chunk_index"],
                                                file_index=r[prefix+"file_index"])
        start = round(r[prefix+"from_timestamp"] * info["fps"])
        end = round(r[prefix+"to_timestamp"] * info["fps"])
        require(start == ends.get(video, 0) and end-start == r["length"], "Video timestamp mismatch")
        ends[video] = end
        require(video.is_file() and video.stat().st_size > 0, str(video))
require(set(ends) == set(videos), "Mismatch between referenced and present video files")
print("Metadata, state/action and video references passed. Video decoding not checked.")

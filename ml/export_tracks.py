"""Convert the cached GolfDB poses into files the TypeScript engine can read from Node.

Output (git-ignored):
  data/tracks/<id>.f32      little-endian float32, shape (T, 33, 7):
                            x, y, z, visibility (image landmarks) then wx, wy, wz (world landmarks)
  data/tracks/manifest.json [{id, frames, events[8], view, slow, split, sex, club, detected}]

`events` are the eight labelled frame indices relative to the start of the 160x160 clip
(GolfDB stores ten numbers: clip start, the eight events, clip end).
"""
import json
import os

import numpy as np
from scipy.io import loadmat

HERE = os.path.dirname(os.path.abspath(__file__))
POSES = os.path.join(HERE, "data", "poses")
OUT = os.path.join(HERE, "data", "tracks")

if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    db = loadmat(os.path.join(HERE, "data", "golfDB.mat"))["golfDB"][0]
    manifest = []
    for row in db:
        vid = int(row["id"][0][0])
        path = os.path.join(POSES, f"{vid}.npz")
        if not os.path.exists(path):
            continue
        z = np.load(path)
        img, world, ok = z["img"], z["world"], z["ok"]
        arr = np.concatenate([img, world], axis=2).astype("<f4")
        arr.tofile(os.path.join(OUT, f"{vid}.f32"))
        ev = np.asarray(row["events"][0], dtype=int)
        manifest.append(
            {
                "id": vid,
                "frames": int(arr.shape[0]),
                "events": [int(e - ev[0]) for e in ev[1:9]],
                "view": str(row["view"][0]),
                "slow": int(row["slow"][0][0]),
                "split": int(row["split"][0][0]),
                "sex": str(row["sex"][0]),
                "club": str(row["club"][0]),
                "detected": float(ok.mean()),
            }
        )
    with open(os.path.join(OUT, "manifest.json"), "w") as f:
        json.dump(manifest, f)
    print(f"wrote {len(manifest)} tracks to {OUT}")

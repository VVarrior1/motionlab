"""GolfDB pose clips with the augmentations the phone app needs.

Each clip is the MediaPipe output for one GolfDB sample (ml/data/poses/<id>.npz) plus its
eight event frames. Augmentation acts on the raw landmarks, then features.clip_features runs,
so the network only ever sees inputs the TypeScript feature code could also produce.
"""
import os

import numpy as np
import torch
from scipy.io import loadmat
from torch.utils.data import Dataset

from features import FLIP_33, NUM_FEATURES, clip_features

HERE = os.path.dirname(os.path.abspath(__file__))
POSES = os.path.join(HERE, "data", "poses")
MAX_LEN = 1600  # longest stretched clip we train on; GolfDB's longest raw clip is 1276 frames


def load_golfdb() -> list[dict]:
    """All annotated clips whose poses have been extracted."""
    db = loadmat(os.path.join(HERE, "data", "golfDB.mat"))["golfDB"][0]
    clips = []
    for row in db:
        vid = int(row["id"][0][0])
        path = os.path.join(POSES, f"{vid}.npz")
        if not os.path.exists(path):
            continue
        z = np.load(path)
        ev = np.asarray(row["events"][0], dtype=int)
        clips.append({
            "id": vid,
            "img": z["img"], "world": z["world"], "ok": z["ok"].astype(bool),
            "events": ev[1:9] - ev[0],
            "split": int(row["split"][0][0]),
            "view": str(row["view"][0]),
            "slow": int(row["slow"][0][0]),
        })
    return clips


def _resample(arr: np.ndarray, src_t: np.ndarray) -> np.ndarray:
    """Linear interpolation of arr (T, ...) at fractional frame positions src_t."""
    i0 = np.floor(src_t).astype(int)
    i1 = np.minimum(i0 + 1, len(arr) - 1)
    a = (src_t - i0).reshape(-1, *([1] * (arr.ndim - 1)))
    return arr[i0] * (1 - a) + arr[i1] * a


def augment(c: dict, rng: np.random.Generator) -> tuple:
    """Return augmented (img, world, ok, events) for one clip."""
    img, world, ok = c["img"].astype(np.float64), c["world"].astype(np.float64), c["ok"].copy()
    ev = c["events"].astype(np.float64)
    T = len(img)

    # Time stretch: phone video arrives at 24-60 fps, GolfDB mixes real time and slow motion.
    if rng.random() < 0.8:
        s = float(np.exp(rng.uniform(np.log(0.5), np.log(2.0))))
        newT = int(np.clip(round(T * s), 16, MAX_LEN))
        s = newT / T
        src = np.clip(np.arange(newT) / s, 0, T - 1)
        img, world = _resample(img, src), _resample(world, src)
        ok = ok[np.clip(np.round(src).astype(int), 0, T - 1)]
        ev = np.clip(ev * s, 0, newT - 1)
        T = newT
    ev = np.round(ev).astype(int)

    # Crop before address / after finish, then optionally pad with a still stance, so the model
    # sees both GolfDB's long lead-ins and the app's motion-detector windows.
    start, end = 0, T
    if rng.random() < 0.5 and ev[0] > 2:
        start = int(rng.integers(0, ev[0] - 1))
    if rng.random() < 0.5 and T - 1 - ev[7] > 2:
        end = int(rng.integers(ev[7] + 2, T))
    img, world, ok, ev = img[start:end], world[start:end], ok[start:end], ev - start
    if rng.random() < 0.3:
        k = int(rng.integers(5, 60))
        img = np.concatenate([np.repeat(img[:1], k, 0), img])
        world = np.concatenate([np.repeat(world[:1], k, 0), world])
        ok = np.concatenate([np.repeat(ok[:1], k), ok])
        ev = ev + k
    T = len(img)

    # Left-handed golfers: mirror the image and swap left/right landmarks.
    if rng.random() < 0.5:
        img = img[:, FLIP_33].copy()
        world = world[:, FLIP_33].copy()
        img[:, :, 0] = 1.0 - img[:, :, 0]
        world[:, :, 0] = -world[:, :, 0]

    # Camera roll and a slight non-uniform stretch, applied about the frame centre.
    ang = np.deg2rad(rng.uniform(-12, 12))
    sx = float(np.exp(rng.uniform(-0.1, 0.1)))
    rot = np.array([[np.cos(ang), -np.sin(ang)], [np.sin(ang), np.cos(ang)]])
    xy = (img[:, :, :2] - 0.5) @ rot.T
    xy[:, :, 0] *= sx
    img[:, :, :2] = xy + 0.5
    world[:, :, :2] = world[:, :, :2] @ rot.T

    # Landmark jitter, independent per frame (MediaPipe's own frame-to-frame noise).
    sig = rng.uniform(0.0, 0.006)
    img[:, :, :2] += rng.normal(0, sig, img[:, :, :2].shape)
    world += rng.normal(0, sig * 2, world.shape)

    # Dropped detections: short runs of frames where MediaPipe found nobody.
    if rng.random() < 0.3:
        for _ in range(int(rng.integers(1, 4))):
            a = int(rng.integers(0, T))
            ok[a:a + int(rng.integers(1, 8))] = False
    img[~ok] = 0.0
    world[~ok] = 0.0

    return img, world, ok, ev


class SwingDataset(Dataset):
    def __init__(self, clips: list[dict], train: bool, seed: int = 0):
        self.clips, self.train = clips, train
        self.rng = np.random.default_rng(seed)

    def __len__(self) -> int:
        return len(self.clips)

    def __getitem__(self, i: int) -> tuple:
        c = self.clips[i]
        if self.train:
            img, world, ok, ev = augment(c, self.rng)
        else:
            img, world, ok, ev = c["img"], c["world"], c["ok"], c["events"]
        # GolfDB clips are square crops, so aspect = 1; phone video passes width / height.
        x = clip_features(img, world, ok, 1.0)
        return torch.from_numpy(x), torch.from_numpy(np.asarray(ev, dtype=np.int64))


class LengthBuckets(torch.utils.data.Sampler):
    """Batches of clips with similar raw length, in random order.

    GolfDB lengths run from 70 to 1276 frames; random batches would spend most of their time
    on padding.
    """

    def __init__(self, lengths: list[int], batch: int, seed: int):
        self.lengths, self.batch = np.asarray(lengths), batch
        self.rng = np.random.default_rng(seed)

    def __iter__(self):
        idx = self.rng.permutation(len(self.lengths))
        pool = self.batch * 8
        batches = []
        for s in range(0, len(idx), pool):
            chunk = idx[s:s + pool]
            chunk = chunk[np.argsort(self.lengths[chunk], kind="stable")]
            batches += [chunk[b:b + self.batch].tolist() for b in range(0, len(chunk), self.batch)]
        for b in self.rng.permutation(len(batches)):
            yield batches[b]

    def __len__(self) -> int:
        pool = self.batch * 8
        n = len(self.lengths)
        return sum(-(-min(pool, n - s) // self.batch) for s in range(0, n, pool))


PAD_TO = 64  # padded lengths are multiples of this: few distinct shapes, few MPS kernel compiles


def collate(batch: list) -> tuple:
    """Pad to the longest clip (rounded up to PAD_TO); mask marks real frames."""
    T = -(-max(len(x) for x, _ in batch) // PAD_TO) * PAD_TO
    xs = torch.zeros(len(batch), NUM_FEATURES, T)
    mask = torch.zeros(len(batch), T, dtype=torch.bool)
    ev = torch.stack([e for _, e in batch])
    for b, (x, _) in enumerate(batch):
        n = len(x)
        xs[b, :, :n] = x.T
        mask[b, :n] = True
    return xs, mask, ev

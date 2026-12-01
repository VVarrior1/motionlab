"""Per-frame swing features computed from MediaPipe pose landmarks only.

This is the single definition of the model input. src/engine/swing/model/features.ts
re-implements it line for line, and the parity test (export.py writes the fixture) checks
that both produce the same numbers. Change one, change the other.

Feature layout per frame (F = 125):
   0..29   joint positions relative to the hip centre, (x, y) for the 15 JOINTS,
           in units of the clip's median torso length
  30..31   hip centre relative to the clip's median hip centre, same unit
  32..63   frame-to-frame velocity of features 0..31, divided by the clip's speed scale
           (90th percentile of wrist speed), so a slow-motion swing and a real-time swing
           give the same magnitudes
  64..108  world landmarks (metres, hip-centred) for the 15 JOINTS, (x, y, z)
 109..123  landmark visibility for the 15 JOINTS
 124       1 if the pose was detected in this frame, 0 if it was filled in
"""
import numpy as np

# Nose, shoulders, elbows, wrists, index fingers, hips, knees, ankles (BlazePose indices).
# Hands carry most of the swing signal; the face and feet beyond the ankle add little.
JOINTS = [0, 11, 12, 13, 14, 15, 16, 19, 20, 23, 24, 25, 26, 27, 28]
NUM_FEATURES = 125

L_SHOULDER, R_SHOULDER, L_HIP, R_HIP = 11, 12, 23, 24
L_WRIST, R_WRIST = 15, 16

# Left/right swap of all 33 BlazePose landmarks, used for the horizontal-flip augmentation.
FLIP_33 = [0, 4, 5, 6, 1, 2, 3, 8, 7, 10, 9, 12, 11, 14, 13, 16, 15, 18, 17, 20, 19, 22, 21,
           24, 23, 26, 25, 28, 27, 30, 29, 32, 31]

# Velocities beyond this many speed-scale units are tracking glitches, not motion.
VEL_CLIP = 8.0
# Torso length below this (in frame heights) means a degenerate pose; avoid dividing by ~0.
MIN_SCALE = 1e-3


def fill_missing(arr: np.ndarray, ok: np.ndarray) -> np.ndarray:
    """Linearly interpolate frames with ok=False from the nearest detected frames.

    Frames before the first (after the last) detection hold the first (last) detected value.
    If nothing was detected the array is returned unchanged (all zeros from MediaPipe).
    """
    good = np.flatnonzero(ok)
    if len(good) == 0 or len(good) == len(ok):
        return arr.copy()
    out = arr.copy()
    flat = out.reshape(len(ok), -1)
    t = np.arange(len(ok))
    for k in range(flat.shape[1]):
        flat[:, k] = np.interp(t, good, flat[good, k])
    return out


def clip_features(img: np.ndarray, world: np.ndarray, ok: np.ndarray, aspect: float) -> np.ndarray:
    """img (T,33,4), world (T,33,3), ok (T,) bool, aspect = frame width / height -> (T,125) float32."""
    T = img.shape[0]
    img = fill_missing(img.astype(np.float64), ok)
    world = fill_missing(world.astype(np.float64), ok)

    # Aspect-correct: express x in frame heights so x and y share a unit.
    xy = img[:, :, :2].copy()
    xy[:, :, 0] *= aspect

    hip = 0.5 * (xy[:, L_HIP] + xy[:, R_HIP])
    shoulder = 0.5 * (xy[:, L_SHOULDER] + xy[:, R_SHOULDER])
    torso = np.sqrt(((shoulder - hip) ** 2).sum(axis=1))
    scale = max(float(np.median(torso)), MIN_SCALE)

    rel = (xy[:, JOINTS] - hip[:, None, :]) / scale
    root = (hip - np.median(hip, axis=0)) / scale
    pos = np.concatenate([rel.reshape(T, -1), root], axis=1)

    vel = np.zeros_like(pos)
    vel[1:] = pos[1:] - pos[:-1]
    # Speed scale: 90th percentile (nearest-rank, no interpolation, so TS can match it exactly)
    # of the mean wrist speed. Dividing by it makes the velocity features frame-rate invariant.
    wrist = [JOINTS.index(L_WRIST), JOINTS.index(R_WRIST)]
    if T >= 2:
        sp = np.zeros(T - 1)
        for j in wrist:
            sp += np.sqrt(vel[1:, 2 * j] ** 2 + vel[1:, 2 * j + 1] ** 2)
        sp = np.sort(sp / len(wrist))
        vscale = float(sp[int(np.floor(0.9 * (len(sp) - 1)))])
    else:
        vscale = 0.0
    vel = np.clip(vel / max(vscale, 1e-6), -VEL_CLIP, VEL_CLIP)

    w = world[:, JOINTS, :3].reshape(T, -1)
    vis = img[:, JOINTS, 3]
    det = ok.astype(np.float64)[:, None]
    return np.concatenate([pos, vel, w, vis, det], axis=1).astype(np.float32)

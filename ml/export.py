"""Export a trained run to the JSON weights the TypeScript engine loads, and the parity fixture.

  python export.py --run runs/fold1                    # -> runs/fold1/weights.json (+ PCE check)
  python export.py --run runs/all --out ../src/engine/swing/model/weights.json --fixtures

BatchNorm is folded into the preceding conv. Weights are stored as float16 by default; for a
fold run the held-out PCE is recomputed with the stored (rounded) weights so any change from
quantisation is visible. forward_numpy below is the reference the TypeScript net.ts mirrors.
"""
import argparse
import base64
import json
import os

import numpy as np
import torch

from dataset import load_golfdb
from evaluate import decode_argmax, decode_ordered, tolerance
from features import NUM_FEATURES, clip_features
from model import NUM_EVENTS, SwingEventNet, num_params

HERE = os.path.dirname(os.path.abspath(__file__))
FIXTURE = os.path.join(HERE, "..", "src", "engine", "swing", "model", "__fixtures__", "parity.json")


def fold_bn(conv: torch.nn.Conv1d, bn: torch.nn.BatchNorm1d) -> tuple[np.ndarray, np.ndarray]:
    s = (bn.weight / torch.sqrt(bn.running_var + bn.eps)).detach()
    w = conv.weight.detach() * s[:, None, None]
    b = (conv.bias.detach() - bn.running_mean) * s + bn.bias.detach()
    return w.numpy().astype(np.float64), b.numpy().astype(np.float64)


def folded_layers(model: SwingEventNet) -> dict:
    """Plain arrays: input (C,F,1), blocks [(dilation, (C,C,3), (C,))], head (8,C,1)."""
    return {
        "input": fold_bn(model.inp, model.inp_bn),
        "blocks": [(b.conv.dilation[0], *fold_bn(b.conv, b.bn)) for b in model.blocks],
        "head": (model.head.weight.detach().numpy().astype(np.float64),
                 model.head.bias.detach().numpy().astype(np.float64)),
    }


def quantise(layers: dict, dtype: str) -> dict:
    """Round every tensor through the storage dtype, so Python evaluates what TS will load."""
    q = (lambda a: a.astype(np.float16).astype(np.float64)) if dtype == "float16" else \
        (lambda a: a.astype(np.float32).astype(np.float64))
    return {
        "input": tuple(q(a) for a in layers["input"]),
        "blocks": [(d, q(w), q(b)) for d, w, b in layers["blocks"]],
        "head": tuple(q(a) for a in layers["head"]),
    }


def _conv(x: np.ndarray, w: np.ndarray, b: np.ndarray, dilation: int) -> np.ndarray:
    """x (C_in, T) -> (C_out, T), zero 'same' padding like torch Conv1d(padding=dilation)."""
    k = w.shape[2]
    half = (k - 1) // 2
    T = x.shape[1]
    out = np.repeat(b[:, None], T, axis=1)
    for j in range(k):
        shift = (j - half) * dilation
        if abs(shift) >= T:
            continue  # the tap lies entirely in the zero padding
        xs = np.zeros_like(x)
        if shift >= 0:
            xs[:, :T - shift] = x[:, shift:]
        else:
            xs[:, -shift:] = x[:, :T + shift]
        out += w[:, :, j] @ xs
    return out


def forward_numpy(layers: dict, feats: np.ndarray) -> np.ndarray:
    """feats (T, F) -> logits (8, T). The reference for src/engine/swing/model/net.ts."""
    h = np.maximum(_conv(feats.T.astype(np.float64), *layers["input"], 1), 0)
    for d, w, b in layers["blocks"]:
        h = h + np.maximum(_conv(h, w, b, d), 0)
    return _conv(h, *layers["head"], 1)


def log_softmax(z: np.ndarray) -> np.ndarray:
    m = z.max(axis=1, keepdims=True)
    return z - m - np.log(np.exp(z - m).sum(axis=1, keepdims=True))


def b64(a: np.ndarray, dtype: str) -> str:
    """Conv weights (out, in, tap) are written as (out, tap, in): net.ts reads each tap's
    input channels as one contiguous row."""
    if a.ndim == 3:
        a = np.ascontiguousarray(a.transpose(0, 2, 1))
    return base64.b64encode(a.astype("<f2" if dtype == "float16" else "<f4").tobytes()).decode()


def serialise(layers: dict, dtype: str, ch: int) -> dict:
    return {
        "format": "motionlab-swing-tcn-v1",
        "dtype": dtype,
        "numFeatures": NUM_FEATURES,
        "numEvents": NUM_EVENTS,
        "channels": ch,
        "input": {"w": b64(layers["input"][0], dtype), "b": b64(layers["input"][1], dtype)},
        "blocks": [{"dilation": int(d), "w": b64(w, dtype), "b": b64(b, dtype)} for d, w, b in layers["blocks"]],
        "head": {"w": b64(layers["head"][0], dtype), "b": b64(layers["head"][1], dtype)},
    }


def load_run(run: str) -> SwingEventNet:
    ck = torch.load(os.path.join(run, "model.pt"), weights_only=False)
    cfg = ck["config"]
    model = SwingEventNet(ch=cfg["ch"], dilations=tuple(cfg["dilations"]))
    model.load_state_dict(ck["state_dict"])
    return model.eval()


def write_fixtures(layers: dict, clips: list[dict]) -> None:
    """Two real clips (one with dropped detections) with expected features and logits.

    Landmarks are rounded to 5 decimals to keep the file small, and the expected values are
    computed from the rounded landmarks, so the comparison stays exact up to float error.
    """
    by_len = sorted(clips, key=lambda c: len(c["img"]))
    full = next(c for c in by_len if c["ok"].all() and len(c["img"]) >= 90)
    gappy = next(c for c in by_len if 0.5 < c["ok"].mean() < 1.0 and len(c["img"]) >= 90)
    cases = []
    for c in (full, gappy):
        img = np.round(c["img"].astype(np.float64), 5)
        world = np.round(c["world"].astype(np.float64), 5)
        feats = clip_features(img, world, c["ok"], 1.0)
        logits = forward_numpy(layers, feats)
        logp = log_softmax(logits)
        cases.append({
            "id": c["id"],
            # Flat frame-major arrays: img (T,33,4) x,y,z,visibility; world (T,33,3).
            "img": img.reshape(-1).tolist(),
            "world": world.reshape(-1).tolist(),
            "ok": c["ok"].tolist(),
            "featureRows": list(range(0, len(feats), 7)),
            "features": [[round(float(v), 6) for v in feats[t]] for t in range(0, len(feats), 7)],
            "logits": [[round(float(v), 5) for v in row] for row in logits],
            "argmax": decode_argmax(logp).tolist(),
            "ordered": decode_ordered(logp).tolist(),
            "labels": c["events"].tolist(),
        })
    os.makedirs(os.path.dirname(FIXTURE), exist_ok=True)
    with open(FIXTURE, "w") as f:
        json.dump({"note": "written by ml/export.py; regenerate after retraining", "cases": cases}, f)
    print(f"fixtures: clips {[c['id'] for c in cases]} -> {FIXTURE}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--out", default="")
    ap.add_argument("--dtype", default="float16", choices=["float16", "float32"])
    ap.add_argument("--fixtures", action="store_true")
    a = ap.parse_args()

    model = load_run(a.run)
    layers = folded_layers(model)
    stored = quantise(layers, a.dtype)
    clips = load_golfdb()

    # Folding must not change the function: compare against torch on one clip.
    c = clips[0]
    feats = clip_features(c["img"], c["world"], c["ok"], 1.0)
    with torch.no_grad():
        ref = model(torch.from_numpy(feats).T.unsqueeze(0))[0].numpy()
    print(f"max |torch - folded float64| = {np.abs(ref - forward_numpy(layers, feats)).max():.2e}")
    print(f"max |torch - stored {a.dtype}| = {np.abs(ref - forward_numpy(stored, feats)).max():.2e}")

    metrics_path = os.path.join(a.run, "metrics.json")
    if os.path.exists(metrics_path):
        with open(metrics_path) as f:
            m = json.load(f)
        test = [c for c in clips if c["split"] == m["split"]]
        corr = {"argmax": [], "ordered": []}
        for c in test:
            logp = log_softmax(forward_numpy(stored, clip_features(c["img"], c["world"], c["ok"], 1.0)))
            tol = tolerance(c["events"])
            corr["argmax"].append(np.abs(decode_argmax(logp) - c["events"]) <= tol)
            corr["ordered"].append(np.abs(decode_ordered(logp) - c["events"]) <= tol)
        q = {k: float(np.mean(v)) for k, v in corr.items()}
        m["stored_weights"] = {"dtype": a.dtype, "pce_argmax": q["argmax"], "pce_ordered": q["ordered"]}
        with open(metrics_path, "w") as f:
            json.dump(m, f)
        print(f"split {m['split']} PCE torch argmax {m['argmax']['pce']:.4f} ordered {m['ordered']['pce']:.4f}"
              f" | stored {a.dtype} argmax {q['argmax']:.4f} ordered {q['ordered']:.4f}")

    out = a.out or os.path.join(a.run, "weights.json")
    with open(out, "w") as f:
        json.dump(serialise(layers, a.dtype, model.inp.out_channels), f)
    info = {"weights": os.path.relpath(out, HERE), "weights_bytes": os.path.getsize(out), "dtype": a.dtype,
            "parameters": num_params(model)}
    with open(os.path.join(a.run, "export.json"), "w") as f:
        json.dump(info, f)
    print(f"wrote {out} ({info['weights_bytes']} bytes, {info['parameters']} parameters)")
    if a.fixtures:
        write_fixtures(stored, clips)


if __name__ == "__main__":
    main()

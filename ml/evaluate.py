"""GolfDB evaluation: the official SwingNet protocol plus order-constrained decoding.

Official protocol (McNally et al. 2019, reference code ml/data/util_ref.py::correct_preds):
for each event the predicted frame is the argmax over the clip of that event's score; it is
correct if |pred - label| <= tol, tol = max(round((impact - address) / 30), 1).
PCE = mean over clips and events. 4-fold: each split is held out once, PCE is averaged.

Usage:
  python evaluate.py --results   # merge ml/runs/fold*/ (+ TS evals, benchmark) into ml/results.json
"""
import argparse
import json
import os

import numpy as np
import torch

from dataset import SwingDataset

HERE = os.path.dirname(os.path.abspath(__file__))
EVENT_NAMES = ["address", "toe-up", "mid-backswing", "top", "mid-downswing", "impact",
               "mid-follow-through", "finish"]


def tolerance(events: np.ndarray) -> int:
    # np.round is round-half-to-even, exactly as in the reference implementation.
    return int(max(np.round((events[5] - events[0]) / 30), 1))


def decode_argmax(logp: np.ndarray) -> np.ndarray:
    """Official protocol: independent argmax over time per event. logp (8, T)."""
    return logp.argmax(axis=1)


def decode_ordered(logp: np.ndarray, min_gap: int = 1) -> np.ndarray:
    """Maximise sum_e logp[e, t_e] subject to t_{e+1} >= t_e + min_gap (Viterbi over 8 steps).

    logp (8, T) per-event log-probabilities over time. O(8 T). If the clip is too short to fit
    eight ordered events it falls back to the argmax decoder.
    """
    E, T = logp.shape
    if T < 1 + (E - 1) * min_gap:
        return decode_argmax(logp)
    score = logp[0].astype(np.float64).copy()
    back = np.zeros((E, T), dtype=np.int64)
    for e in range(1, E):
        # best[t] = max over s <= t - min_gap of score[s]; prefix max with its argmax.
        pm = np.full(T, -np.inf)
        pa = np.zeros(T, dtype=np.int64)
        run, arg = -np.inf, 0
        for t in range(T):
            s = t - min_gap
            if s >= 0 and score[s] > run:
                run, arg = score[s], s
            pm[t], pa[t] = run, arg
        score = pm + logp[e]
        back[e] = pa
    t = int(np.argmax(score))
    out = np.zeros(E, dtype=np.int64)
    for e in range(E - 1, -1, -1):
        out[e] = t
        t = int(back[e, t])
    return out


@torch.no_grad()
def predict_logp(model: torch.nn.Module, x: torch.Tensor) -> np.ndarray:
    """x (T, F) features for one clip -> (8, T) log-softmax over time."""
    logits = model(x.T.unsqueeze(0))[0]
    return torch.log_softmax(logits, dim=1).cpu().numpy()


def evaluate_clips(model: torch.nn.Module, clips: list[dict]) -> dict:
    """Run the model over clips (no augmentation) and score both decoders."""
    model.eval()
    ds = SwingDataset(clips, train=False)
    rows = []
    for i, c in enumerate(clips):
        x, ev = ds[i]
        logp = predict_logp(model, x)
        ev = ev.numpy()
        tol = tolerance(ev)
        row = {"id": c["id"], "view": c["view"], "slow": c["slow"], "tol": tol,
               "events": ev.tolist()}
        for name, dec in (("argmax", decode_argmax), ("ordered", decode_ordered)):
            pred = dec(logp)
            row[name] = pred.tolist()
            row[name + "_correct"] = (np.abs(pred - ev) <= tol).astype(int).tolist()
        rows.append(row)
    return {"clips": rows, **summarise(rows)}


def summarise(rows: list[dict]) -> dict:
    """PCE overall, per event, by view and by slow/real-time; mean |error| in frames."""
    out = {}
    for name in ("argmax", "ordered"):
        corr = np.array([r[name + "_correct"] for r in rows], dtype=float)
        err = np.abs(np.array([r[name] for r in rows]) - np.array([r["events"] for r in rows]))
        groups = {}
        for key, sel in (("view", lambda r, v: r["view"] == v), ("slow", lambda r, v: r["slow"] == v)):
            for v in sorted({r[key] for r in rows}):
                idx = [i for i, r in enumerate(rows) if sel(r, v)]
                label = v if key == "view" else ("slow-motion" if v == 1 else "real-time")
                groups[label] = {"clips": len(idx), "pce": float(corr[idx].mean())}
        out[name] = {
            "pce": float(corr.mean()),
            "per_event_pce": dict(zip(EVENT_NAMES, corr.mean(0).tolist())),
            "per_event_mae_frames": dict(zip(EVENT_NAMES, err.mean(0).tolist())),
            "per_event_median_err_frames": dict(zip(EVENT_NAMES, np.median(err, 0).tolist())),
            "groups": groups,
        }
    return out


def merge_folds(runs_dir: str) -> dict:
    """Pool the four held-out splits: per-split PCE, their mean, and pooled breakdowns."""
    per_split, rows = {}, []
    for k in range(1, 5):
        with open(os.path.join(runs_dir, f"fold{k}", "metrics.json")) as f:
            m = json.load(f)
        per_split[k] = {d: m[d]["pce"] for d in ("argmax", "ordered")}
        rows += m["clips"]
    pooled = summarise(rows)
    for d in ("argmax", "ordered"):
        pooled[d]["mean_of_splits_pce"] = float(np.mean([per_split[k][d] for k in per_split]))
    return {"per_split": per_split, "pooled": pooled, "num_clips": len(rows)}


# Read from the paper (arXiv 1903.06528, Table 2 and Section 6.3) and the repo README.
SWINGNET = {
    "name": "SwingNet-160 (McNally et al., CVPRW 2019)",
    "input": "RGB frames, 160x160, sequence length 64; MobileNetV2 + bidirectional LSTM (1 layer, 256 hidden)",
    "parameters": 5.38e6,
    "flops_per_frame_sequence_64": 10.92e9,
    "pce_mean_of_4_splits": 0.761,
    "per_event_pce": {"address": 0.317, "toe-up": 0.842, "mid-backswing": 0.887, "top": 0.839,
                      "mid-downswing": 0.981, "impact": 0.984, "mid-follow-through": 0.976, "finish": 0.265},
    "pce_slow_motion": 0.725,
    "pce_real_time": 0.792,
    "released_weights_split1_pce": 0.715,
    "sources": [
        "https://arxiv.org/abs/1903.06528 (Table 2: event-wise PCE averaged over the 4 splits; "
        "5.38e6 parameters, 10.92e9 FLOPs)",
        "https://github.com/wmcnally/golfdb (README: released weights trained on split 1 without "
        "augmentation give PCE 0.715; the paper's 76.1% used data augmentation)",
    ],
}


def write_results(runs: str, out: str) -> dict:
    """Assemble ml/results.json from the fold runs, the TypeScript evaluations and the benchmark."""
    folds = merge_folds(runs)
    ts, stored = {}, {}
    for k in range(1, 5):
        with open(os.path.join(runs, f"fold{k}", "ts_eval.json")) as f:
            t = json.load(f)
        ts[k] = {"official_argmax": t["official"]["pce"], "ordered": t["ordered"]["pce"]}
        with open(os.path.join(runs, f"fold{k}", "metrics.json")) as f:
            stored[k] = json.load(f)["stored_weights"]
    with open(os.path.join(runs, "bench.json")) as f:
        bench = json.load(f)
    with open(os.path.join(runs, "all", "export.json")) as f:
        export = json.load(f)
    p = folds["pooled"]
    mean = lambda xs: float(np.mean(xs))
    res = {
        "task": "Locate the 8 GolfDB swing events in a pose sequence of one swing",
        "dataset": "GolfDB (McNally et al., CVPRW 2019, arXiv 1903.06528, CC BY-NC 4.0): 1400 clips, "
                   "160x160; MediaPipe Pose Landmarker (full) run on every frame",
        "protocol": "GolfDB/SwingNet: per event, predicted frame = argmax over the clip of that event's "
                    "score; correct if |pred - label| <= max(round((impact - address) / 30), 1); "
                    "PCE = mean over clips and the 8 events. 4-fold: train on 3 splits, test on the "
                    "held-out split; the final epoch is evaluated (no checkpoint picked on test data).",
        "model": {
            "architecture": "per-frame pose features (125) -> 1x1 conv -> 8 residual dilated conv "
                            "blocks (k=3, dilation 1..128, 64 channels, BatchNorm folded at export) "
                            "-> 1x1 conv; per-event softmax over time",
            "parameters": export["parameters"],
            "weights_file_bytes": export["weights_bytes"],
            "weights_dtype": export["dtype"],
            "receptive_field_frames": 511,
        },
        "official_argmax": {
            "per_split_pce": {k: v["argmax"] for k, v in folds["per_split"].items()},
            "mean_of_splits_pce": p["argmax"]["mean_of_splits_pce"],
            "per_event_pce": p["argmax"]["per_event_pce"],
            "per_event_mae_frames": p["argmax"]["per_event_mae_frames"],
            "groups": p["argmax"]["groups"],
        },
        "ordered_decoding": {
            "note": "dynamic programming: the 8 events must occur in order, >= 1 frame apart. "
                    "Shipped as the app default (predictEvents) because the SwingEvents contract "
                    "requires ordered frames; the headline benchmark number is official_argmax.",
            "per_split_pce": {k: v["ordered"] for k, v in folds["per_split"].items()},
            "mean_of_splits_pce": p["ordered"]["mean_of_splits_pce"],
            "per_event_pce": p["ordered"]["per_event_pce"],
            "per_event_mae_frames": p["ordered"]["per_event_mae_frames"],
            "groups": p["ordered"]["groups"],
        },
        "typescript_path": {
            "note": "scripts/eval-golfdb.ts: TS features + TS forward pass with each fold's float16 weights",
            "per_split_pce": ts,
            "mean_official_argmax": mean([v["official_argmax"] for v in ts.values()]),
            "mean_ordered": mean([v["ordered"] for v in ts.values()]),
        },
        "python_float16_weights": {
            "per_split": stored,
            "mean_official_argmax": mean([v["pce_argmax"] for v in stored.values()]),
            "mean_ordered": mean([v["pce_ordered"] for v in stored.values()]),
        },
        "inference": bench,
        "baselines": {"swingnet": SWINGNET},
        "commands": [
            "ml/.venv/bin/python ml/extract_poses.py 5 && ml/.venv/bin/python ml/export_tracks.py",
            "cd ml && .venv/bin/python train.py --fold K --device mps   # K = 1..4, then --fold all",
            "cd ml && .venv/bin/python export.py --run runs/foldK",
            "cd ml && .venv/bin/python export.py --run runs/all --out ../src/engine/swing/model/weights.json --fixtures",
            "npx tsx scripts/eval-golfdb.ts --split K --weights ml/runs/foldK/weights.json --json > ml/runs/foldK/ts_eval.json",
            "npx tsx scripts/eval-golfdb.ts --split 1 --bench --json > ml/runs/bench.json",
            "cd ml && .venv/bin/python evaluate.py --results",
        ],
        "caveats": [
            "SwingNet sees RGB frames (it can see the club); this model sees only MediaPipe body landmarks.",
            "Training length (80 epochs) and learning rate (1e-3) were chosen from 3 short runs scored on "
            "split 1 while poses were still being extracted, so split 1 is not perfectly untouched.",
            "GolfDB slow-motion clips have unknown native frame rates; tolerance scales with address-to-impact length.",
        ],
    }
    with open(out, "w") as f:
        json.dump(res, f, indent=1)
    return res


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", action="store_true", help="write ml/results.json")
    ap.add_argument("--runs", default=os.path.join(HERE, "runs"))
    a = ap.parse_args()
    if a.results:
        r = write_results(a.runs, os.path.join(HERE, "results.json"))
        print(json.dumps({k: r[k]["per_split_pce"] for k in ("official_argmax", "ordered_decoding")}, indent=1))
        print("mean official", r["official_argmax"]["mean_of_splits_pce"],
              "ordered", r["ordered_decoding"]["mean_of_splits_pce"])

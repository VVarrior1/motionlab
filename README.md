# Motionlab

Camera-only motion analysis that runs entirely in the browser. One phone video in, measurements out. No upload, no server.

**Live:** https://motionlab-app.vercel.app

![Swing analysis](docs/swing.png)

## What it does

**Swing.** Give it one golf swing (a sample clip, your own video, or the camera). It finds the eight swing events (address, toe-up, mid-backswing, top, mid-downswing, impact, mid-follow-through, finish), then measures tempo and body positions at address, top and impact, and shows each next to the range measured on tour swings.

**Range.** Pick a movement (shoulder abduction, shoulder flexion, elbow flexion, squat, hip abduction). It measures the joint angle live, counts reps per side, and reports range of motion, left/right symmetry and tempo against normal adult ranges.

**Benchmark.** The accuracy tables below, plus pose and model timings measured live on your device.

## Results

Swing event detection on [GolfDB](https://github.com/wmcnally/golfdb) (1,400 labelled swings), using the dataset's own protocol and its four splits: train on three, test on the fourth, average.

| Model | PCE | Parameters | Input |
|---|---|---|---|
| **Event model (this repo)** | **81.0%** | 108,552 | Pose landmarks only |
| SwingNet-160, as published ([paper](https://arxiv.org/abs/1903.06528), Table 2) | 76.1% | 5,380,000 | RGB frames |
| Rule-based fallback (this repo) | 53.6% | none | Pose landmarks only |

PCE is the share of events placed within tolerance of the hand label; the tolerance is one frame for a real-time 30 fps clip. Per split: 81.9, 81.4, 79.7, 81.2. On the six events other than address and finish it scores 93.5%, against 91.8% published for SwingNet.

| Event | PCE | Mean error (frames) |
|---|---|---|
| Address | 41.4% | 7.70 |
| Toe-up | 83.4% | 3.52 |
| Mid-backswing | 92.0% | 2.68 |
| Top | 93.6% | 2.21 |
| Mid-downswing | 97.6% | 1.38 |
| Impact | 97.9% | 1.31 |
| Mid-follow-through | 96.6% | 1.85 |
| Finish | 45.6% | 5.84 |

Read this honestly:

- **It is not a like-for-like win over SwingNet.** SwingNet learns from pixels end to end. This model sits on top of a pretrained pose network (MediaPipe) and never sees the club. The fair claim is that a 109K-parameter model on body landmarks alone matches or beats the published pixel baseline on this benchmark.
- **Address and finish are weak** for both models (SwingNet: 31.7% and 26.5%). They are loosely defined and here must be read from the body alone.
- **Split 1 is not perfectly untouched.** Training length and learning rate were chosen from three short runs scored on split 1.
- **Phone video has not been measured.** Accuracy is on GolfDB footage. Real phone clips are covered by augmentation only.

Other measured numbers:

| What | Result |
|---|---|
| TypeScript inference vs Python, same weights | Identical PCE on all four splits |
| Camera view classifier (face-on vs down-the-line) vs GolfDB labels | 98.2% (1,027 of 1,046); 98.1% on the split not used to set thresholds |
| Tour tempo, 556 real-time GolfDB swings | Median backswing:downswing 3.56:1, median downswing 0.27 s |
| Pose inference in Chrome, M2 Pro, WebGL | 10 ms median, 15 ms p95 per frame |
| Event model, one clip | 17.5 ms in Node (300 frames); 15 ms in Chrome (236 frames) |
| Joint angle error on synthetic poses with 2 px image noise and 1 cm depth noise | 1.6° to 3.2° depending on the joint |
| Rep counter on synthetic reps with 3° noise | Exact (6 of 6 reps) on 20 of 20 seeds |

## How it works

```
video frame ──> MediaPipe Pose Landmarker (WebGL/WASM, 33 landmarks)
                    │
                    ▼
              One-Euro smoothing ──> quality gate (visibility, in frame)
                    │
        ┌───────────┴────────────┐
        ▼                        ▼
  SWING                        RANGE
  features (125 per frame)     joint angle (image plane or 3D)
  dilated 1D conv net          rep state machine with hysteresis
  ordered decoding (DP)        ROM, symmetry, tempo, compensation flags
  view + handedness
  tempo and positions vs tour reference ranges
```

- **Event model.** Eight residual dilated 1D conv blocks over per-frame pose features, with a softmax over time per event. Trained in PyTorch (`ml/`), exported as float16 weights (287 KB), and run by a dependency-free TypeScript forward pass (`src/engine/swing/model/`). A parity test checks the TypeScript features and outputs against fixtures exported from Python.
- **Ordered decoding.** The eight events of one swing cannot swap places, so the app decodes them jointly with dynamic programming rather than taking eight independent maxima. The benchmark headline uses the dataset's independent-argmax protocol; the two differ by 0.03 points.
- **Reference ranges** are not typed in by hand. `scripts/build-reference.ts` runs the same metric code over GolfDB's labelled tour swings and stores the 10th to 90th percentile per camera view.
- **Deterministic video analysis.** An uploaded file is stepped frame by frame by seeking, so the same clip always gives the same result.
- **The engine is pure TypeScript** (`src/engine/`): no DOM, no React. It runs the same in the browser and in Node tests.

## Limits

- Rotation metrics (shoulder turn, hip turn, X-factor) come from a single camera and are estimates. They depend strongly on camera view, which is why reference ranges are stored per view.
- Tempo from 30 fps video is resolved to one frame (33 ms). A typical downswing is about 8 frames, so the app shows the ± on it.
- The live swing finder triggers on hand speed, so it will not trigger on slow-motion footage played to the camera.
- Range angles are measured in the camera image for in-plane movements; standing at the wrong angle to the camera changes the reading.
- Slow-motion clips stretch the seconds. The tempo ratio is unaffected; the app flags it.

## Run it

```bash
npm install
npm run dev          # http://localhost:3000
npm test             # 96 unit tests (vitest)
npm run typecheck && npm run lint
```

End-to-end checks drive the real app in headless Chrome and assert on the results (pose detection rate, eight ordered events, exact rep counts):

```bash
npx next dev -p 3610
node scripts/shots/swing.mjs
node scripts/shots/range.mjs
node scripts/shots/benchmark.mjs
node scripts/shots/upload.mjs path/to/your-swing.mp4
```

## Reproduce the benchmark

```bash
cd ml
python3.12 -m venv .venv && .venv/bin/pip install -r requirements.txt
mkdir -p data models
# GolfDB clips (699 MB, link from the GolfDB README) and annotations
.venv/bin/gdown 1uBwRxFxW04EqG87VCoX3l6vXeV5T5JYJ -O data/videos_160.zip && unzip -q data/videos_160.zip -d data
curl -L -o data/golfDB.mat https://github.com/wmcnally/golfdb/raw/master/data/golfDB.mat
curl -L -o models/pose_landmarker_full.task https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_full/float16/latest/pose_landmarker_full.task

.venv/bin/python extract_poses.py 5        # pose for all 394,177 frames, about 20 minutes
.venv/bin/python export_tracks.py          # tracks for the TypeScript path
for k in 1 2 3 4; do .venv/bin/python train.py --fold $k && .venv/bin/python export.py --run runs/fold$k; done
cd ..
for k in 1 2 3 4; do npx tsx scripts/eval-golfdb.ts --split $k --weights ml/runs/fold$k/weights.json; done
```

`ml/results.json` holds every number above with the command that produced it.

## Credits and licences

- Code: MIT.
- [GolfDB](https://github.com/wmcnally/golfdb): McNally et al., "GolfDB: A Video Database for Golf Swing Sequencing", CVPR Workshops 2019. CC BY-NC 4.0. The shipped event-model weights and the tour reference ranges are derived from it, so they are for non-commercial use.
- [MediaPipe Pose Landmarker](https://ai.google.dev/edge/mediapipe/solutions/vision/pose_landmarker): Google, Apache 2.0.
- One-Euro filter: Casiez, Roussel and Vogel, CHI 2012.
- Sample clips are CC BY; see [public/samples/CREDITS.md](public/samples/CREDITS.md).
- Normal joint ranges: AAOS (Greene and Heckman, 1994).

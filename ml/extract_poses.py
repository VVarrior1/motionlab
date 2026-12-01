"""Run MediaPipe Pose Landmarker (full) over every GolfDB clip and cache the landmarks.

Output: data/poses/<id>.npz with
  img   float32 (T, 33, 4)  x, y (normalised image coords), z, visibility
  world float32 (T, 33, 3)  metric hip-centred coordinates
  ok    bool    (T,)        pose detected in this frame

Usage: python extract_poses.py [workers]
"""
import glob
import os
import sys
from multiprocessing import Pool

import cv2
import numpy as np

MODEL = os.path.join(os.path.dirname(os.path.abspath(__file__)), "models", "pose_landmarker_full.task")
SRC = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "videos_160")
DST = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "poses")


def run(path):
    import mediapipe as mp
    from mediapipe.tasks import python as mpp
    from mediapipe.tasks.python import vision

    vid = os.path.splitext(os.path.basename(path))[0]
    out = os.path.join(DST, vid + ".npz")
    if os.path.exists(out):
        return vid, -1, -1
    opts = vision.PoseLandmarkerOptions(
        base_options=mpp.BaseOptions(model_asset_path=MODEL),
        running_mode=vision.RunningMode.VIDEO,
        num_poses=1,
        min_pose_detection_confidence=0.3,
        min_pose_presence_confidence=0.3,
        min_tracking_confidence=0.3,
    )
    lm = vision.PoseLandmarker.create_from_options(opts)
    cap = cv2.VideoCapture(path)
    img, world, ok = [], [], []
    i = 0
    while True:
        good, frame = cap.read()
        if not good:
            break
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        res = lm.detect_for_video(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb), int(round(i * 1000 / 30)))
        if res.pose_landmarks:
            p = res.pose_landmarks[0]
            w = res.pose_world_landmarks[0]
            img.append([[q.x, q.y, q.z, q.visibility] for q in p])
            world.append([[q.x, q.y, q.z] for q in w])
            ok.append(True)
        else:
            img.append(np.zeros((33, 4)).tolist())
            world.append(np.zeros((33, 3)).tolist())
            ok.append(False)
        i += 1
    lm.close()
    cap.release()
    np.savez_compressed(
        out,
        img=np.asarray(img, dtype=np.float32),
        world=np.asarray(world, dtype=np.float32),
        ok=np.asarray(ok, dtype=bool),
    )
    return vid, i, int(sum(ok))


if __name__ == "__main__":
    workers = int(sys.argv[1]) if len(sys.argv) > 1 else 5
    os.makedirs(DST, exist_ok=True)
    files = sorted(glob.glob(os.path.join(SRC, "*.mp4")), key=lambda p: int(os.path.splitext(os.path.basename(p))[0]))
    done = frames = det = 0
    with Pool(workers) as pool:
        for vid, n, d in pool.imap_unordered(run, files):
            done += 1
            if n > 0:
                frames += n
                det += d
            if done % 50 == 0:
                print(f"{done}/{len(files)} clips, {frames} frames, detected {det / max(frames, 1):.4f}", flush=True)
    print(f"DONE {done} clips, {frames} frames, detected {det / max(frames, 1):.4f}", flush=True)

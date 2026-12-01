"""Train SwingEventNet on GolfDB poses.

  python train.py --fold 1          # train on splits 2,3,4; evaluate on held-out split 1
  python train.py --fold all        # the shipped model: same recipe on all 1400 clips

Writes ml/runs/<name>/model.pt (+ metrics.json for a fold). The final epoch's model is the
one evaluated: the held-out split is never used to pick a checkpoint.
"""
import argparse
import json
import os
import random
import time

import numpy as np
import torch
from torch.utils.data import DataLoader

from dataset import LengthBuckets, SwingDataset, collate, load_golfdb
from evaluate import evaluate_clips
from model import SwingEventNet, num_params

HERE = os.path.dirname(os.path.abspath(__file__))


def soft_targets(ev: torch.Tensor, T: int) -> torch.Tensor:
    """(B, 8) event frames -> (B, 8, T) Gaussian target distributions over time.

    Width follows the evaluation tolerance, so a slow-motion clip (wide tolerance) is not
    punished for being two frames off while a real-time clip is trained to be frame-exact.
    """
    tol = torch.clamp(torch.round((ev[:, 5] - ev[:, 0]).float() / 30), min=1)
    sigma = torch.clamp(0.5 * tol, min=1.0)[:, None, None]
    t = torch.arange(T, device=ev.device).float()[None, None, :]
    g = torch.exp(-0.5 * ((t - ev[:, :, None].float()) / sigma) ** 2)
    return g / g.sum(dim=2, keepdim=True)


def train(args: argparse.Namespace) -> None:
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    random.seed(args.seed)
    torch.set_num_threads(args.threads)
    dev = torch.device(args.device)

    clips = load_golfdb()
    if args.fold == "all":
        tr, te = clips, []
    else:
        k = int(args.fold)
        tr = [c for c in clips if c["split"] != k]
        te = [c for c in clips if c["split"] == k]
    print(f"train {len(tr)} clips, test {len(te)} clips", flush=True)

    dil = tuple(2 ** i for i in range(args.depth))
    model = SwingEventNet(ch=args.ch, dilations=dil, dropout=args.dropout).to(dev)
    print(f"params {num_params(model)}", flush=True)
    sampler = LengthBuckets([len(c["img"]) for c in tr], args.batch, args.seed)
    loader = DataLoader(SwingDataset(tr, train=True, seed=args.seed), batch_sampler=sampler,
                        collate_fn=collate, num_workers=0)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    steps = args.epochs * len(loader)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=args.lr, total_steps=steps, pct_start=0.1)

    t0 = time.time()
    for epoch in range(args.epochs):
        model.train()
        tot = 0.0
        for x, mask, ev in loader:
            x, mask, ev = x.to(dev), mask.to(dev), ev.to(dev)
            logits = model(x, mask).masked_fill(~mask[:, None, :], -1e4)
            loss = -(soft_targets(ev, x.shape[2]) * torch.log_softmax(logits, dim=2)).sum(2).mean()
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            tot += loss.item()
        if epoch % 5 == 0 or epoch == args.epochs - 1:
            print(f"epoch {epoch} loss {tot / len(loader):.4f} {time.time() - t0:.0f}s", flush=True)

    out = os.path.join(HERE, "runs", args.name or ("all" if args.fold == "all" else f"fold{args.fold}"))
    os.makedirs(out, exist_ok=True)
    model = model.cpu()
    cfg = {"ch": args.ch, "dilations": list(dil), "dropout": args.dropout}
    torch.save({"state_dict": model.state_dict(), "config": cfg, "args": vars(args)},
               os.path.join(out, "model.pt"))
    if te:
        m = evaluate_clips(model, te)
        m["split"] = int(args.fold)
        m["train_seconds"] = time.time() - t0
        with open(os.path.join(out, "metrics.json"), "w") as f:
            json.dump(m, f)
        print(f"split {args.fold}: PCE argmax {m['argmax']['pce']:.4f} ordered {m['ordered']['pce']:.4f}",
              flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--fold", default="1", help="1-4 to hold that split out, or 'all'")
    ap.add_argument("--name", default="")
    ap.add_argument("--epochs", type=int, default=80)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--ch", type=int, default=64)
    ap.add_argument("--depth", type=int, default=8, help="residual blocks, dilations 1..2^(depth-1)")
    ap.add_argument("--dropout", type=float, default=0.1)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--device", default="cpu")
    train(ap.parse_args())

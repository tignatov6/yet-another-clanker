"""Run a saved checkpoint over a prepared dataset and dump predictions.

This is the no-server way to try the model: record a demo in offline
practice (console `record practice1` in CS2), extract + build it with
src/extract.py / src/build_dataset.py, then run this script to see, for
every sampled tick, what the model predicted vs what the player
actually did.  Output CSV columns:

    tick, pid, step, pred_d_pitch, pred_d_yaw, pred_forward_move,
    pred_left_move, pred_FIRE, act_d_pitch, act_d_yaw,
    act_forward_move, act_left_move, act_FIRE, valid

Buttons other than FIRE are in the metrics JSON; the CSV keeps the
numeric actions (de-normalised) plus FIRE prob/actual for readability.

Usage:
    python -m src.extract --demo practice1.dem --out data/raw/practice1
    python -m src.build_dataset --raw data/raw/practice1 \\
        --out data/ds_practice1 --stride 6 --layout legacy
    python -m src.predict_demo --data data/ds_practice1 \\
        --model runs/final_gru_h20_full/model.pt \\
        --out results/predict_practice1.csv

Or build the dataset in one go with --raw (writes under --data if that
path does not exist yet).

LAYOUT: the shipped checkpoint (runs/final_gru_h20_full/model.pt) was
trained on historical "legacy" features (see docs/AUDIT_RU.md), while
src.build_dataset now defaults to corrected "fixed" features.  For the
shipped checkpoint build the dataset with --layout legacy:
"""
import argparse
import csv
import json
import os

import numpy as np
import torch

from .train import NUMERIC, Normalizer, evaluate, load_dataset, metrics
from .models import build_model


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True,
                    help="dataset dir (with dataset.npz) or the .npz itself")
    ap.add_argument("--model", default="runs/final_gru_h20_full/model.pt")
    ap.add_argument("--raw", default=None,
                    help="raw extract dir; builds --data first if missing")
    ap.add_argument("--out", default=None, help="predictions CSV path")
    ap.add_argument("--metrics-out", default=None)
    ap.add_argument("--max-samples", type=int, default=None)
    args = ap.parse_args()

    npz = args.data if args.data.endswith(".npz") else os.path.join(
        args.data, "dataset.npz")
    if not os.path.exists(npz):
        if not args.raw:
            raise SystemExit(
                f"{npz} not found; pass --raw <extract dir> to build it, "
                "or run src.build_dataset first")
        from .build_dataset import build
        build(args.raw, args.data)

    # weights_only=False: own checkpoint (config + norm dict). Do not feed
    # untrusted .pt files to this script.
    ckpt = torch.load(args.model, map_location="cpu", weights_only=False)
    cfg = ckpt["config"]
    # The shipped checkpoint predates layout recording: it was trained on
    # legacy features. Datasets built by current build_dataset default to
    # fixed features -- warn loudly on mismatch (predictions would be
    # off-distribution). Rebuild with --layout legacy for this checkpoint.
    want_layout = cfg.get("layout", "legacy")
    meta_path = (os.path.join(args.data, "meta.json")
                 if not args.data.endswith(".npz") else None)
    if meta_path and os.path.exists(meta_path):
        ds_layout = json.load(open(meta_path)).get("layout", "legacy")
        if ds_layout != want_layout:
            print(f"WARNING: dataset layout={ds_layout} but checkpoint "
                  f"expects layout={want_layout}. Predictions will be "
                  "meaningless. Rebuild the dataset with "
                  f"--layout {want_layout} (src.build_dataset).",
                  flush=True)
    norm = Normalizer.from_dict(ckpt["norm"])
    data = load_dataset(args.data)
    ctx, hist, act = data["ctx"], data["hist"], data["act"]
    pid, tick = data["pid"], data["tick"]
    if args.max_samples:
        sel = np.arange(min(args.max_samples, len(ctx)))
        ctx, hist, pid, tick = ctx[sel], hist[sel], pid[sel], tick[sel]
    horizon = int(cfg["horizon"])
    model = build_model(cfg["arch"], horizon, hist.shape[1],
                        hidden=cfg.get("hidden", 128),
                        layers=cfg.get("layers", 1), dropout=0.0,
                        heads=cfg.get("heads", 4))
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    pred, tgt, valid = evaluate(model, ctx, hist, act, pid, tick,
                                horizon, norm)
    met = metrics(pred, tgt, valid, norm, hist[:, -1, :], horizon,
                  bool(cfg.get("residual_num", False)))
    met["n_samples"] = int(len(ctx))
    met["model"] = args.model
    met["data"] = args.data
    print(json.dumps(met, indent=2))
    if args.metrics_out:
        d = os.path.dirname(args.metrics_out)
        if d:
            os.makedirs(d, exist_ok=True)
        with open(args.metrics_out, "w") as fh:
            json.dump(met, fh, indent=2)

    if args.out:
        # de-normalise numeric predictions (buttons stay raw logits here:
        # convert FIRE logit to a probability for the CSV)
        pn = pred[..., NUMERIC] * norm.act_std[NUMERIC] + norm.act_mean[NUMERIC]
        if cfg.get("residual_num"):
            pn = pn + hist[:, -1][:, None, NUMERIC]
        fire_logit = pred[..., 4]
        fire_prob = 1.0 / (1.0 + np.exp(-np.clip(fire_logit, -30, 30)))
        d = os.path.dirname(args.out)
        if d:
            os.makedirs(d, exist_ok=True)
        with open(args.out, "w", newline="") as fh:
            w = csv.writer(fh)
            w.writerow(["tick", "pid", "step", "pred_d_pitch", "pred_d_yaw",
                        "pred_forward_move", "pred_left_move", "pred_FIRE",
                        "act_d_pitch", "act_d_yaw", "act_forward_move",
                        "act_left_move", "act_FIRE", "valid"])
            for i in range(len(ctx)):
                for s in range(horizon):
                    w.writerow([
                        int(tick[i]), int(pid[i]), s + 1,
                        f"{pn[i, s, 0]:.6f}", f"{pn[i, s, 1]:.6f}",
                        f"{pn[i, s, 2]:.6f}", f"{pn[i, s, 3]:.6f}",
                        f"{fire_prob[i, s]:.6f}",
                        f"{tgt[i, s, 0]:.6f}", f"{tgt[i, s, 1]:.6f}",
                        f"{tgt[i, s, 2]:.6f}", f"{tgt[i, s, 3]:.6f}",
                        f"{tgt[i, s, 4]:.6f}", int(bool(valid[i, s]))])
        print(f"wrote {args.out} ({len(ctx) * horizon} rows)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

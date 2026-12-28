"""Evaluate a saved checkpoint on a different demo (external generalisation).

Usage:
    python -m src.eval_demo --model runs/final_gru_h20_full/model.pt \
        --data data/ds_mirage --out results/eval_mirage.json
"""
import argparse
import json
import os

import numpy as np
import torch

from .train import evaluate, load_dataset, metrics
from .train import Normalizer
from .models import build_model


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    ckpt = torch.load(args.model, map_location="cpu", weights_only=False)
    cfg, norm = ckpt["config"], Normalizer.from_dict(ckpt["norm"])
    data = load_dataset(args.data)
    ctx, hist, tick, pid, act = (data["ctx"], data["hist"], data["tick"],
                                 data["pid"], data["act"])
    model = build_model(cfg["arch"], cfg["horizon"], hist.shape[1],
                        hidden=cfg.get("hidden", 128),
                        layers=cfg.get("layers", 1),
                        dropout=cfg.get("dropout", 0.1),
                        heads=cfg.get("heads", 4))
    model.load_state_dict(ckpt["state_dict"])
    pred, tgt, valid = evaluate(model, ctx, hist, act, pid, tick,
                                cfg["horizon"], norm)
    met = metrics(pred, tgt, valid, norm, hist[:, -1, :], cfg["horizon"],
                  bool(cfg.get("residual_num", False)))
    met["n_samples"] = int(len(ctx))
    met["model"] = args.model
    met["data"] = args.data
    print(json.dumps(met, indent=2))
    if args.out:
        d = os.path.dirname(args.out)
        if d:
            os.makedirs(d, exist_ok=True)
        with open(args.out, "w") as fh:
            json.dump(met, fh, indent=2)


if __name__ == "__main__":
    main()

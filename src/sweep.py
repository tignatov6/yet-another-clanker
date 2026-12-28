"""Run the configuration grid in configs/sweep.json sequentially.

Each run writes runs/<tag>/results.json; a one-line summary is appended to
results/summary.jsonl so the sweep can be resumed after an interruption
(configs whose summary line already exists are skipped).

Usage:
    python -m src.sweep --config configs/sweep.json --stages 1_arch 2_horizon
    python -m src.sweep --config configs/sweep.json --stages all
"""
import argparse
import json
import os
import time

from .train import load_dataset, train


def run_stage(cfgs, base, data_path, out_root, summary_path, verbose=True):
    data = load_dataset(data_path)
    done = set()
    if os.path.exists(summary_path):
        with open(summary_path) as fh:
            for line in fh:
                try:
                    done.add(json.loads(line)["tag"])
                except Exception:
                    pass
    for c in cfgs:
        tag = c["tag"]
        if tag in done:
            print(f"[sweep] skip {tag} (already done)", flush=True)
            continue
        cfg = dict(base)
        cfg.update({k: v for k, v in c.items() if k != "tag"})
        cfg["threads"] = 2
        cfg.setdefault("progress", False)
        out_dir = os.path.join(out_root, tag)
        t0 = time.time()
        print(f"[sweep] === {tag}: {cfg}", flush=True)
        try:
            res = train(cfg, data, out_dir, verbose=verbose)
        except Exception as e:  # keep the sweep alive
            import traceback
            traceback.print_exc()
            print(f"[sweep] FAILED {tag}: {e}", flush=True)
            continue
        row = {"tag": tag, "arch": cfg["arch"], "horizon": cfg["horizon"],
               "hidden": cfg.get("hidden"), "layers": cfg.get("layers"),
               "epochs": cfg["epochs"], "params": res["params"],
               "seconds": round(res["seconds"], 1),
               "mae_num": res["test"]["mae_num"],
               "persist_mae_num": res["test"]["persist_mae_num"],
               "acc_btn": res["test"]["acc_btn"],
               "persist_acc_btn": res["test"]["persist_acc_btn"],
               "f1_btn": res["test"]["f1_btn"],
               "mae_d_yaw": res["test"]["mae_d_yaw"],
               "mae_forward_move": res["test"]["mae_forward_move"],
               "val_mae_num": res["val"]["mae_num"],
               "residual_num": bool(cfg.get("residual_num", False)),
               "dropout": cfg.get("dropout"), "lr": cfg.get("lr"),
               "w_btn": cfg.get("w_btn")}
        with open(summary_path, "a") as fh:
            fh.write(json.dumps(row) + "\n")
        print(f"[sweep] {tag} done in {time.time()-t0:.0f}s "
              f"mae_num={row['mae_num']:.4f} persist={row['persist_mae_num']:.4f} "
              f"acc_btn={row['acc_btn']:.4f}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/sweep.json")
    ap.add_argument("--stages", nargs="+", default=["all"])
    ap.add_argument("--out-root", default="runs")
    ap.add_argument("--summary", default="results/summary.jsonl")
    ap.add_argument("--quiet", action="store_true")
    args = ap.parse_args()
    with open(args.config) as fh:
        spec = json.load(fh)
    base = spec["base"]
    d = os.path.dirname(args.summary)
    if d:
        os.makedirs(d, exist_ok=True)
    stages = list(spec["stages"]) if "all" in args.stages else args.stages
    for st in stages:
        print(f"[sweep] ##### stage {st}", flush=True)
        run_stage(spec["stages"][st], base, base["data"], args.out_root,
                  args.summary, verbose=not args.quiet)


if __name__ == "__main__":
    main()

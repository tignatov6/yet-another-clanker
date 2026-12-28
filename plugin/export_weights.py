"""Export a trained checkpoint to a plain .npz for the NumPy backend.

    python plugin/export_weights.py runs/final_gru_h20_full/model.pt \
        --out plugin/clanker_gru.npz

The .npz contains every state_dict tensor (float32) plus the normalisation
statistics and arch scalars -- no pickle, no torch needed at inference
time on the game server.  Supports gru/lstm/mlp checkpoints; other
architectures must use the torch backend in inference_server.py.

With --verify (default) the exported NumPy forward pass is compared
against the PyTorch model on realistic random inputs and the max abs
difference is printed; export fails if it exceeds 1e-4.
"""
import argparse
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))


def export(ckpt_path, out_path):
    import torch  # exporter runs where torch is available (training box)
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    cfg = ck["config"]
    arch = cfg["arch"]
    if arch not in ("gru", "lstm", "mlp"):
        raise SystemExit(
            f"arch {arch!r} has no NumPy backend; "
            "serve the .pt directly with inference_server.py (torch backend)")
    arrays = {
        "layout": np.array(cfg.get("layout", "legacy")),
        "arch": np.array(arch),
        "horizon": np.array(int(cfg["horizon"])),
        "hidden": np.array(int(cfg.get("hidden", 128))),
        "layers": np.array(int(cfg.get("layers", 1))),
        "heads": np.array(int(cfg.get("heads", 4))),
        "ctx_mean": np.array(ck["norm"]["ctx_mean"], dtype=np.float32),
        "ctx_std": np.array(ck["norm"]["ctx_std"], dtype=np.float32),
        "act_mean": np.array(ck["norm"]["act_mean"], dtype=np.float32),
        "act_std": np.array(ck["norm"]["act_std"], dtype=np.float32),
    }
    for k, v in ck["state_dict"].items():
        arrays[k] = v.detach().cpu().numpy().astype(np.float32)
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    np.savez(out_path, **arrays)
    print(f"exported {arch} H={cfg['horizon']} "
          f"layout={cfg.get('layout', 'legacy')} -> {out_path} "
          f"({os.path.getsize(out_path) / 1024:.0f} KB, "
          f"{len(arrays)} arrays)")
    return arrays


def verify(ckpt_path, npz_path):
    import torch
    sys.path.insert(0, os.path.dirname(os.path.dirname(
        os.path.abspath(__file__))))
    from src.models import build_model
    from src.train import Normalizer
    import inference_server as IS

    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    cfg = ck["config"]
    norm = Normalizer.from_dict(ck["norm"])
    model = build_model(cfg["arch"], cfg["horizon"], 8,
                        hidden=cfg.get("hidden", 128),
                        layers=cfg.get("layers", 1), dropout=0.0,
                        heads=cfg.get("heads", 4))
    model.load_state_dict(ck["state_dict"])
    model.eval()
    backend = IS.NumpyBackend(npz_path)

    rng = np.random.default_rng(0)
    B = 16
    ctx = (norm.ctx_mean + norm.ctx_std * rng.standard_normal((B, 91))
           ).astype(np.float32)
    hist = np.empty((B, 8, 15), dtype=np.float32)
    hist[..., :4] = (norm.act_mean[:4]
                     + norm.act_std[:4] * rng.standard_normal((B, 8, 4))
                     ).astype(np.float32)
    p_btn = np.clip(norm.act_mean[4:], 0.001, 0.999)
    hist[..., 4:] = (rng.random((B, 8, 11)) < p_btn).astype(np.float32)
    ctx_n = ((ctx - norm.ctx_mean) / norm.ctx_std).astype(np.float32)
    hist_n = hist.copy()
    hist_n[..., :4] = ((hist[..., :4] - norm.act_mean[:4])
                       / norm.act_std[:4]).astype(np.float32)
    with torch.no_grad():
        ref = model(torch.from_numpy(ctx_n),
                    torch.from_numpy(hist_n)).numpy()
    got = backend.forward_std(ctx_n, hist_n)
    diff = float(np.abs(ref - got).max())
    print(f"verify: max|torch-numpy| = {diff:.3e} over {ref.size} values")
    if diff > 1e-4:
        raise SystemExit(f"PARITY FAIL: {diff} > 1e-4")
    print("verify: PARITY OK")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("checkpoint",
                    default="runs/final_gru_h20_full/model.pt", nargs="?")
    ap.add_argument("--out", default=None)
    ap.add_argument("--no-verify", action="store_true")
    args = ap.parse_args()
    here = os.path.dirname(os.path.abspath(__file__))
    out = args.out or os.path.join(here, "clanker_gru.npz")
    export(args.checkpoint, out)
    if not args.no_verify:
        verify(args.checkpoint, out)


if __name__ == "__main__":
    main()

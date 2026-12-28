"""Inference sidecar for the CS2 server plugin.

Loads the trained checkpoint (exported .npz for the zero-dependency NumPy
backend, or model.pt for the PyTorch backend), keeps per-player action
history, builds the exact training features (plugin/features.py) and
answers prediction requests over UDP (binary, used by clanker.sp) and
TCP/JSON (used by sim_client.py and manual debugging).

Usage:
    # NumPy backend from exported weights (recommended on a game server):
    python plugin/export_weights.py runs/final_gru_h20_full/model.pt
    python plugin/inference_server.py --weights plugin/clanker_gru.npz

    # PyTorch backend straight from the checkpoint:
    python plugin/inference_server.py --weights runs/final_gru_h20_full/model.pt

    python plugin/inference_server.py --selftest     # synthetic smoke test

Default layout is "legacy" (matches the shipped checkpoint's training
bugs -- see features.py).  Use --layout fixed only with a model retrained
on corrected src/build_dataset.py output.

Only stdlib + numpy are required for the .npz backend.  Bind addresses
default to loopback: the plugin and the sidecar are expected to run on
the same machine (dedicated server + local python process).
"""
import argparse
import json
import os
import socket
import sys
import threading

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import features as F
import protocol as P

NUMERIC_IDX = [0, 1, 2, 3]
# generous guardrails against off-distribution explosions (the trained
# net can emit huge values on garbage inputs; real d_yaw per tick at
# 64 tick/s stays far inside these bounds)
CLIP_NUMERIC = [(-45.0, 45.0), (-120.0, 120.0), (-1.0, 1.0), (-1.0, 1.0)]


def _sigmoid(x):
    return 1.0 / (1.0 + np.exp(-np.clip(x, -30.0, 30.0)))


def _linear(x, w, b):
    return x @ w.T + b


class NumpyBackend:
    """Pure-NumPy forward pass for gru/lstm/mlp checkpoints (.npz)."""

    def __init__(self, path):
        d = np.load(path, allow_pickle=False)
        self.arch = str(d["arch"])
        # checkpoints exported before layout recording are legacy-trained
        self.layout = str(d["layout"]) if "layout" in d.files else "legacy"
        self.horizon = int(d["horizon"])
        self.hidden = int(d["hidden"])
        self.layers = int(d["layers"])
        self.ctx_mean = d["ctx_mean"].astype(np.float64)
        self.ctx_std = d["ctx_std"].astype(np.float64)
        self.act_mean = d["act_mean"].astype(np.float64)
        self.act_std = d["act_std"].astype(np.float64)
        self.w = {k: d[k].astype(np.float64) for k in d.files
                  if k not in ("arch", "layout", "horizon", "hidden",
                               "layers", "heads", "ctx_mean", "ctx_std",
                               "act_mean", "act_std")}
        if self.arch not in ("gru", "lstm", "mlp"):
            raise ValueError(
                f"numpy backend supports gru/lstm/mlp, got {self.arch!r}; "
                "use the .pt (torch) backend for this checkpoint")

    def _head(self, prefix, x):
        idx = sorted({int(k.split(".")[1]) for k in self.w
                      if k.startswith(prefix + ".") and k.endswith(".weight")})
        for j, i in enumerate(idx):
            x = _linear(x, self.w[f"{prefix}.{i}.weight"],
                        self.w[f"{prefix}.{i}.bias"])
            if j < len(idx) - 1:
                x = np.maximum(x, 0.0)  # ReLU between head layers
        return x

    def _rnn_layer(self, layer, x):
        """x: [B, T, in] -> [B, T, hidden] for one GRU/LSTM layer."""
        wih = self.w[f"rnn.weight_ih_l{layer}"]
        whh = self.w[f"rnn.weight_hh_l{layer}"]
        bih = self.w[f"rnn.bias_ih_l{layer}"]
        bhh = self.w[f"rnn.bias_hh_l{layer}"]
        B, T, _ = x.shape
        H = whh.shape[1]
        h = np.zeros((B, H))
        c = np.zeros((B, H))
        outs = []
        gi = x @ wih.T + bih  # input projections, vectorised over time
        for t in range(T):
            gh = h @ whh.T + bhh
            if self.arch == "gru":
                r = _sigmoid(gi[:, t, 0:H] + gh[:, 0:H])
                z = _sigmoid(gi[:, t, H:2 * H] + gh[:, H:2 * H])
                n = np.tanh(gi[:, t, 2 * H:H * 3] + r * gh[:, 2 * H:H * 3])
                h = (1.0 - z) * n + z * h
            else:  # lstm, gate order i, f, g, o (PyTorch convention)
                i = _sigmoid(gi[:, t, 0:H] + gh[:, 0:H])
                f = _sigmoid(gi[:, t, H:2 * H] + gh[:, H:2 * H])
                g = np.tanh(gi[:, t, 2 * H:3 * H] + gh[:, 2 * H:3 * H])
                o = _sigmoid(gi[:, t, 3 * H:4 * H] + gh[:, 3 * H:4 * H])
                c = f * c + i * g
                h = o * np.tanh(c)
            outs.append(h)
        return np.stack(outs, axis=1)

    def forward_std(self, ctx_n, hist_n):
        """Standardised inputs -> standardised raw outputs [B, H, 15]."""
        ctx = np.asarray(ctx_n, dtype=np.float64)
        hist = np.asarray(hist_n, dtype=np.float64)
        B = ctx.shape[0]
        if self.arch == "mlp":
            x = np.concatenate([ctx, hist.reshape(B, -1)], axis=1)
            y = self._head("net", x)
            return y.reshape(B, self.horizon, F.ACTION_DIM).astype(np.float32)
        seq = hist
        for layer in range(self.layers):
            seq = self._rnn_layer(layer, seq)
        x = np.concatenate([ctx, seq[:, -1]], axis=1)
        y = self._head("head", x)
        return y.reshape(B, self.horizon, F.ACTION_DIM).astype(np.float32)


class TorchBackend:
    """PyTorch forward pass straight from a model.pt checkpoint."""

    def __init__(self, path):
        import torch  # lazy: numpy-only installs never import torch
        root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        sys.path.insert(0, root)
        from src.models import build_model
        from src.train import Normalizer
        # weights_only=False: our own checkpoint (contains norm dict);
        # never load untrusted .pt files with this backend.
        ck = torch.load(path, map_location="cpu", weights_only=False)
        cfg = ck["config"]
        self.arch = cfg["arch"]
        self.layout = cfg.get("layout", "legacy")
        self.horizon = int(cfg["horizon"])
        norm = Normalizer.from_dict(ck["norm"])
        self.ctx_mean = norm.ctx_mean.astype(np.float64)
        self.ctx_std = norm.ctx_std.astype(np.float64)
        self.act_mean = norm.act_mean.astype(np.float64)
        self.act_std = norm.act_std.astype(np.float64)
        hist_len = 8
        self.model = build_model(
            self.arch, self.horizon, hist_len,
            hidden=cfg.get("hidden", 128), layers=cfg.get("layers", 1),
            dropout=0.0, heads=cfg.get("heads", 4))
        self.model.load_state_dict(ck["state_dict"])
        self.model.eval()
        self._torch = torch

    def forward_std(self, ctx_n, hist_n):
        torch = self._torch
        with torch.no_grad():
            y = self.model(torch.from_numpy(np.asarray(ctx_n, dtype=np.float32)),
                           torch.from_numpy(np.asarray(hist_n, dtype=np.float32)))
        return y.numpy().astype(np.float32)


def load_backend(weights_path):
    if weights_path.endswith(".npz"):
        return NumpyBackend(weights_path)
    if weights_path.endswith(".pt"):
        return TorchBackend(weights_path)
    raise ValueError(f"unknown weights format: {weights_path}")


class Predictor:
    """Stateful per-player history + feature building + post-processing."""

    def __init__(self, backend, layout=None, clip=True):
        """layout=None means: use the layout recorded in the checkpoint
        (legacy for the shipped final model)."""
        self.backend = backend
        self.layout = layout or getattr(backend, "layout", "legacy")
        self.clip = clip
        self.tracker = F.HistoryTracker(self.layout)
        self._snaps = {}  # tick -> states (only recent ticks are kept)
        self.lock = threading.Lock()

    def predict(self, tick, states):
        """Feed one tick; returns {slot: pred[H,15] post-processed}."""
        with self.lock:
            self._snaps[tick] = states
            for t in list(self._snaps):
                if t < tick - 2:
                    del self._snaps[t]
            ready = self.tracker.feed(tick, states)
            if not ready:
                return {}
            slots, ctx_rows, hists = [], [], []
            b = self.backend
            ctx_cache = {}  # ctx_tick -> (snapshot, ctx matrix); one build/tick
            for slot, (ctx_tick, hist) in ready.items():
                if ctx_tick not in ctx_cache:
                    snap = self._snaps.get(ctx_tick)
                    if snap is None:
                        continue
                    ctx_cache[ctx_tick] = (
                        snap, F.build_ctx(snap, self.layout))
                snap, ctx_all = ctx_cache[ctx_tick]
                idx = next((i for i, s in enumerate(snap)
                            if int(s["slot"]) == slot), None)
                if idx is None:
                    continue
                slots.append(slot)
                ctx_rows.append(ctx_all[idx])
                hists.append(hist)
            if not slots:
                return {}
            ctx = np.stack(ctx_rows).astype(np.float32)
            hist = np.stack(hists).astype(np.float32)
            # guard against NaN/inf in live data (training dropped such rows)
            ctx = np.nan_to_num(ctx, nan=0.0, posinf=0.0, neginf=0.0)
            hist = np.nan_to_num(hist, nan=0.0, posinf=0.0, neginf=0.0)
            ctx_n = (ctx - b.ctx_mean) / b.ctx_std
            hist_n = hist.copy()
            hist_n[..., NUMERIC_IDX] = (
                (hist[..., NUMERIC_IDX] - b.act_mean[NUMERIC_IDX])
                / b.act_std[NUMERIC_IDX])
            raw = b.forward_std(ctx_n.astype(np.float32),
                                hist_n.astype(np.float32))
            out = np.asarray(raw, dtype=np.float64).copy()
            out[..., NUMERIC_IDX] = (out[..., NUMERIC_IDX]
                                     * b.act_std[NUMERIC_IDX]
                                     + b.act_mean[NUMERIC_IDX])
            out[..., 4:] = _sigmoid(out[..., 4:])
            if self.clip:
                for j, (lo, hi) in enumerate(CLIP_NUMERIC):
                    out[..., j] = np.clip(out[..., j], lo, hi)
            return {slot: out[i].astype(np.float32)
                    for i, slot in enumerate(slots)}


def _selftest_states(tick, n=10):
    rng_states = []
    for i in range(n):
        team = 2 if i < n // 2 else 3
        rng_states.append({
            "slot": i, "alive": True, "team": team, "weapon_cat": 1,
            "helmet": True, "defuser": False, "walking": False,
            "airborne": False, "scoped": False,
            "grenades": [True, False, True, False, False],
            "pos": (100.0 * i + tick, 50.0 * i, 0.0),
            "vel": (10.0, 0.0, 0.0),
            "ang": (0.1 * tick, 1.0 * tick + 5.0 * i),
            "health": 100.0, "armor": 100.0, "duck": 0.0,
            "fwd": 1.0, "left": 0.0,
            "buttons": F.IN_FORWARD | (F.IN_ATTACK if tick % 17 == 0 else 0),
        })
    return rng_states


def run_selftest(backend, layout):
    pred = Predictor(backend, layout=layout)
    last = {}
    for tick in range(12):
        last = pred.predict(tick, _selftest_states(tick))
    if not last:
        print("SELFTEST FAIL: no predictions after 12 ticks")
        return 1
    slot = sorted(last)[0]
    arr = last[slot]
    print(f"SELFTEST OK: {len(last)} players predicted, slot={slot} "
          f"horizon={arr.shape[0]}")
    print("t+1 numeric [d_pitch d_yaw fwd left]:",
          np.round(arr[0, :4], 4).tolist())
    print("t+1 FIRE prob:", round(float(arr[0, 4]), 4),
          " FORWARD prob:", round(float(arr[0, 7]), 4))
    return 0


def _udp_loop(pred, host, port):
    s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    s.bind((host, port))
    print(f"[clanker] UDP listening on {host}:{port}", flush=True)
    while True:
        data, addr = s.recvfrom(65536)
        try:
            tick, states = P.unpack_request(data)
            preds = pred.predict(tick, states)
        except Exception as e:
            print(f"[clanker] bad UDP packet from {addr}: {e}", flush=True)
            continue
        s.sendto(P.pack_reply(tick, pred.backend.horizon, preds), addr)


def _tcp_loop(pred, host, port):
    srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    srv.bind((host, port))
    srv.listen(8)
    print(f"[clanker] TCP/JSON listening on {host}:{port}", flush=True)
    while True:
        conn, addr = srv.accept()
        with conn:
            buf = b""
            while True:
                chunk = conn.recv(65536)
                if not chunk:
                    break
                buf += chunk
                while b"\n" in buf:
                    line, buf = buf.split(b"\n", 1)
                    if not line.strip():
                        continue
                    try:
                        req = json.loads(line)
                        states = [P.player_from_json(p)
                                  for p in req["players"]]
                        preds = pred.predict(int(req["tick"]), states)
                        resp = {"tick": int(req["tick"]),
                                "players": [{"slot": int(slot),
                                             "pred": arr.tolist()}
                                            for slot, arr in
                                            sorted(preds.items())]}
                    except Exception as e:
                        resp = {"error": str(e)}
                    conn.sendall((json.dumps(resp) + "\n").encode())


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--weights", default=None,
                    help=".npz (numpy backend) or .pt (torch backend)")
    ap.add_argument("--layout", default="auto",
                    choices=("auto", "legacy", "fixed"),
                    help="auto (default): layout recorded in the checkpoint")
    ap.add_argument("--udp", default="127.0.0.1:27077")
    ap.add_argument("--tcp", default="127.0.0.1:27078")
    ap.add_argument("--no-udp", action="store_true")
    ap.add_argument("--no-tcp", action="store_true")
    ap.add_argument("--no-clip", action="store_true",
                    help="disable numeric output clipping guardrails")
    ap.add_argument("--selftest", action="store_true")
    args = ap.parse_args()

    weights = args.weights
    if weights is None:
        here = os.path.dirname(os.path.abspath(__file__))
        cand = os.path.join(here, "clanker_gru.npz")
        root = os.path.dirname(here)
        alt = os.path.join(root, "runs", "final_gru_h20_full", "model.pt")
        weights = cand if os.path.exists(cand) else alt
    if not os.path.exists(weights):
        print(f"weights not found: {weights}\n"
              "run: python plugin/export_weights.py "
              "runs/final_gru_h20_full/model.pt", file=sys.stderr)
        return 2
    backend = load_backend(weights)
    layout = (args.layout if args.layout != "auto"
              else getattr(backend, "layout", "legacy"))
    print(f"[clanker] backend={type(backend).__name__} arch={backend.arch} "
          f"horizon={backend.horizon} layout={layout} "
          f"weights={weights}", flush=True)
    pred = Predictor(backend, layout=layout, clip=not args.no_clip)
    if args.selftest:
        return run_selftest(backend, layout)

    threads = []
    if not args.no_udp:
        host, port = args.udp.rsplit(":", 1)
        t = threading.Thread(target=_udp_loop,
                             args=(pred, host, int(port)), daemon=True)
        t.start()
        threads.append(t)
    if not args.no_tcp:
        host, port = args.tcp.rsplit(":", 1)
        t = threading.Thread(target=_tcp_loop,
                             args=(pred, host, int(port)), daemon=True)
        t.start()
        threads.append(t)
    print("[clanker] running (Ctrl+C to stop)", flush=True)
    try:
        for t in threads:
            t.join()
    except KeyboardInterrupt:
        print("\n[clanker] stopped")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

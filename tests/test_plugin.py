"""Plugin tests: NumPy/Torch parity, protocol round-trip, live UDP server."""
import os
import socket
import sys
import threading
import time

import numpy as np
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "plugin"))

import features as F
import protocol as P
import inference_server as IS

CKPT = os.path.join(ROOT, "runs", "final_gru_h20_full", "model.pt")
NPZ = os.path.join(ROOT, "plugin", "clanker_gru.npz")


@pytest.mark.skipif(not os.path.exists(NPZ), reason="run export_weights.py")
def test_numpy_matches_torch_on_realistic_inputs():
    torch = pytest.importorskip("torch")
    sys.path.insert(0, ROOT)
    from src.models import build_model
    from src.train import Normalizer
    ck = torch.load(CKPT, map_location="cpu", weights_only=False)
    cfg = ck["config"]
    norm = Normalizer.from_dict(ck["norm"])
    model = build_model(cfg["arch"], cfg["horizon"], 8,
                        hidden=cfg["hidden"], layers=cfg["layers"],
                        dropout=0.0)
    model.load_state_dict(ck["state_dict"])
    model.eval()
    backend = IS.NumpyBackend(NPZ)
    rng = np.random.default_rng(0)
    B = 16
    ctx = (norm.ctx_mean + norm.ctx_std * rng.standard_normal((B, 91))
           ).astype(np.float32)
    hist = np.empty((B, 8, 15), dtype=np.float32)
    hist[..., :4] = (norm.act_mean[:4]
                     + norm.act_std[:4] * rng.standard_normal((B, 8, 4))
                     ).astype(np.float32)
    pb = np.clip(norm.act_mean[4:], 0.001, 0.999)
    hist[..., 4:] = (rng.random((B, 8, 11)) < pb).astype(np.float32)
    ctx_n = ((ctx - norm.ctx_mean) / norm.ctx_std).astype(np.float32)
    hist_n = hist.copy()
    hist_n[..., :4] = ((hist[..., :4] - norm.act_mean[:4])
                       / norm.act_std[:4]).astype(np.float32)
    with torch.no_grad():
        ref = model(torch.from_numpy(ctx_n), torch.from_numpy(hist_n)).numpy()
    got = backend.forward_std(ctx_n, hist_n)
    assert np.abs(ref - got).max() < 1e-4
    assert backend.layout == "legacy"  # shipped checkpoint predates recording


def _state(slot, yaw):
    return {"slot": slot, "alive": True, "team": 2 if slot < 5 else 3,
            "weapon_cat": 1, "helmet": True, "defuser": False,
            "walking": False, "airborne": False, "scoped": False,
            "grenades": [1, 0, 1, 0, 0], "pos": (10.0 * slot, 0.0, 0.0),
            "vel": (0.0, 0.0, 0.0), "ang": (0.0, yaw),
            "health": 100.0, "armor": 100.0, "duck": 0.0,
            "fwd": 1.0, "left": 0.0, "buttons": F.IN_FORWARD}


def test_protocol_roundtrip():
    states = [_state(i, float(i)) for i in range(10)]
    tick, got = P.unpack_request(P.pack_request(12345, states))
    assert tick == 12345 and len(got) == 10
    assert got[3]["pos"] == states[3]["pos"]
    assert got[3]["grenades"] == [True, False, True, False, False]
    assert got[3]["buttons"] == F.IN_FORWARD
    arr = np.zeros((20, 15), dtype=np.float32)
    etick, horizon, preds = P.unpack_reply(P.pack_reply(7, 20, {3: arr}))
    assert etick == 7 and horizon == 20 and 3 in preds


@pytest.mark.skipif(not os.path.exists(NPZ), reason="run export_weights.py")
def test_predictor_end_to_end():
    backend = IS.NumpyBackend(NPZ)
    pred = IS.Predictor(backend)
    assert pred.layout == "legacy"
    out = {}
    for t in range(12):
        out = pred.predict(t, [_state(i, float(t + i)) for i in range(10)])
    assert len(out) == 10
    a = out[0]
    assert a.shape == (20, 15)
    assert np.isfinite(a).all()
    assert (a[:, 4:] >= 0).all() and (a[:, 4:] <= 1).all()  # probabilities
    assert np.abs(a[:, 2]).max() <= 1.0                     # clipped moves


def _free_port():
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    port = s.getsockname()[1]
    s.close()
    return port


@pytest.mark.skipif(not os.path.exists(NPZ), reason="run export_weights.py")
def test_udp_server_roundtrip():
    backend = IS.NumpyBackend(NPZ)
    pred = IS.Predictor(backend)
    port = _free_port()
    th = threading.Thread(target=IS._udp_loop, args=(pred, "127.0.0.1", port),
                          daemon=True)
    th.start()
    time.sleep(0.3)
    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    sock.settimeout(3.0)
    last = {}
    for t in range(12):
        sock.sendto(P.pack_request(t, [_state(i, float(t + i))
                                       for i in range(10)]),
                    ("127.0.0.1", port))
        data, _ = sock.recvfrom(65536)
        etick, horizon, preds = P.unpack_reply(data)
        assert etick == t
        last = preds
    assert len(last) == 10
    arr = np.asarray(last[0], dtype=np.float32).reshape(20, 15)
    assert np.isfinite(arr).all()

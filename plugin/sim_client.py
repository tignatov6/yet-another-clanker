"""Synthetic client for the inference sidecar -- no CS2 required.

Simulates a 5v5 tick stream (positions, view angles, movement buttons)
and feeds it to inference_server.py over UDP (default, same binary
protocol as clanker.sp) or TCP/JSON, then prints the predictions for
player 0 and round-trip latency.  Use it to verify the install before
starting a game server:

    python plugin/inference_server.py --weights plugin/clanker_gru.npz &
    python plugin/sim_client.py --ticks 60

With --direct the Predictor is imported in-process instead of using the
network (handy in CI).
"""
import argparse
import json
import os
import socket
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import features as F
import protocol as P


def gen_states(tick, rng, players):
    """Advance the synthetic world one tick; players is mutable state."""
    states = []
    for p in players:
        p["yaw"] += rng.normal(0.0, 1.5)
        p["pitch"] = float(np.clip(p["pitch"] + rng.normal(0.0, 0.3),
                                   -40.0, 40.0))
        p["x"] += rng.normal(0.0, 20.0)
        p["y"] += rng.normal(0.0, 20.0)
        buttons = F.IN_FORWARD
        if rng.random() < 0.3:
            buttons |= F.IN_MOVELEFT
        if rng.random() < 0.2:
            buttons |= F.IN_MOVERIGHT
        if rng.random() < 0.05:
            buttons |= F.IN_ATTACK
        states.append({
            "slot": p["slot"], "alive": True, "team": p["team"],
            "weapon_cat": 1, "helmet": True, "defuser": False,
            "walking": False, "airborne": False, "scoped": False,
            "grenades": [True, False, True, False, False],
            "pos": (p["x"], p["y"], 0.0), "vel": (15.0, 0.0, 0.0),
            "ang": (p["pitch"], p["yaw"]),
            "health": 100.0, "armor": 100.0, "duck": 0.0,
            "fwd": 1.0, "left": 0.0, "buttons": buttons,
        })
    return states


def new_players(n=10):
    return [{"slot": i, "team": 2 if i < n // 2 else 3,
             "x": 200.0 * i, "y": 100.0 * i, "yaw": 10.0 * i, "pitch": 0.0}
            for i in range(n)]


def run_direct(weights, ticks):
    import inference_server as IS
    backend = IS.load_backend(weights)
    pred = IS.Predictor(backend)  # layout from checkpoint (legacy)
    rng = np.random.default_rng(1)
    players = new_players()
    last, lat = {}, []
    for tick in range(ticks):
        t0 = time.perf_counter()
        last = pred.predict(tick, gen_states(tick, rng, players))
        lat.append((time.perf_counter() - t0) * 1000.0)
    return last, lat


def run_udp(host, port, ticks):
    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    sock.settimeout(2.0)
    rng = np.random.default_rng(1)
    players = new_players()
    last, lat = {}, []
    for tick in range(ticks):
        states = gen_states(tick, rng, players)
        t0 = time.perf_counter()
        sock.sendto(P.pack_request(tick, states), (host, port))
        data, _ = sock.recvfrom(65536)
        lat.append((time.perf_counter() - t0) * 1000.0)
        etick, horizon, preds = P.unpack_reply(data)
        assert etick == tick, (etick, tick)
        last = {slot: np.asarray(v, dtype=np.float32).reshape(horizon, 15)
                for slot, v in preds.items()}
    return last, lat


def run_tcp(host, port, ticks):
    rng = np.random.default_rng(1)
    players = new_players()
    last, lat = {}, []
    with socket.create_connection((host, port), timeout=5.0) as conn:
        f = conn.makefile("rwb")
        for tick in range(ticks):
            states = gen_states(tick, rng, players)
            req = {"tick": tick, "players": []}
            for s in states:
                flags = (1 if s["helmet"] else 0)
                req["players"].append({
                    "slot": s["slot"], "alive": 1, "team": s["team"],
                    "weapon_cat": s["weapon_cat"], "flags": flags,
                    "grenade_mask": 0b00101,
                    "pos": list(s["pos"]), "vel": list(s["vel"]),
                    "ang": list(s["ang"]), "health": s["health"],
                    "armor": s["armor"], "duck": s["duck"],
                    "fwd": s["fwd"], "left": s["left"],
                    "buttons": s["buttons"]})
            t0 = time.perf_counter()
            f.write((json.dumps(req) + "\n").encode())
            f.flush()
            resp = json.loads(f.readline())
            lat.append((time.perf_counter() - t0) * 1000.0)
            if "error" in resp:
                raise RuntimeError(resp["error"])
            last = {int(p["slot"]): np.array(p["pred"], dtype=np.float32)
                    for p in resp["players"]}
    return last, lat


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ticks", type=int, default=40)
    ap.add_argument("--transport", choices=("udp", "tcp", "direct"),
                    default="udp")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=27077)
    ap.add_argument("--weights", default=None,
                    help="required for --transport direct")
    args = ap.parse_args()
    if args.transport == "direct":
        w = args.weights or os.path.join(
            os.path.dirname(os.path.abspath(__file__)), "clanker_gru.npz")
        last, lat = run_direct(w, args.ticks)
    elif args.transport == "tcp":
        last, lat = run_tcp(args.host, args.port + 1, args.ticks)
    else:
        last, lat = run_udp(args.host, args.port, args.ticks)
    if not last:
        print(f"FAIL: no predictions ({args.transport}). Is "
              "inference_server.py running with the same transport?")
        return 1
    arr = np.asarray(last[sorted(last)[0]], dtype=np.float64)
    print(f"OK transport={args.transport} players={[int(k) for k in sorted(last)]} "
          f"pred shape={arr.shape} latency mean={np.mean(lat):.2f}ms "
          f"max={np.max(lat):.2f}ms")
    print("slot0 t+1 numeric [d_pitch d_yaw fwd left]:",
          np.round(arr[0, :4], 4).tolist())
    print("slot0 t+1 button probs:",
          {b: round(float(arr[0, 4 + i]), 3)
           for i, b in enumerate(F.BUTTONS)})
    print("slot0 cum d_yaw over horizon (deg):",
          round(float(arr[:, 1].sum()), 3))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

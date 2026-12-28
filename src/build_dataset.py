"""Build a windowed action-prediction dataset from raw extracted parts.

Memory-frugal by design (the sandbox has ~2 GB RAM): the raw demo is read
once, the per-(player,tick) action matrix is filled, and state features are
computed only for the sampled ticks.

Output (data/ds_<name>/dataset.npz):
    ctx  : float32 [N, STATE_DIM]            state of the player at tick t
    hist : float32 [N, HIST_LEN, ACTION_DIM]  actions at t-HIST_LEN+1 .. t
    tick : int32    [N]                       absolute tick of the sample
    pid  : int8     [N]                       player index
    act  : float32  [P, T, ACTION_DIM]        full per-player action matrix
                                               (targets sliced on the fly)

Usage:
    python -m src.build_dataset --raw data/raw/inferno --out data/ds_inferno
"""
import argparse
import glob
import json
import os
import time

import numpy as np
import pandas as pd

from .common import (ACTION_DIM, BUTTONS, FOV_DEG, GRENADE_KEYWORDS, HIST_LEN,
                     MAX_ENEMIES, STATE_DIM, WEAPON_CATS, weapon_cat, wrap_deg)

# --- compact per-tick state fields (used for state features) --------------
S_X, S_Y, S_Z = 0, 1, 2
S_VX, S_VY, S_VZ = 3, 4, 5
S_VX_ANG, S_VY_ANG = 6, 7
S_HEALTH, S_ARMOR, S_HELMET, S_DEFUSER = 8, 9, 10, 11
S_DUCK, S_WALK, S_AIR, S_ALIVE, S_TEAM, S_SCOPED = 12, 13, 14, 15, 16, 17
S_WEAPON, S_HE, S_FLASH, S_SMOKE, S_MOLOTOV, S_DECOY = 18, 19, 20, 21, 22, 23
S_NF = 24

RAW_COLS = [
    "tick", "steamid", "X", "Y", "Z", "velocity_X", "velocity_Y",
    "velocity_Z", "pitch", "yaw", "health", "armor_value", "has_helmet",
    "has_defuser", "duck_amount", "is_walking", "is_airborne", "is_alive",
    "team_num", "active_weapon_name", "inventory", "is_scoped",
    "usercmd_viewangle_x", "usercmd_viewangle_y", "usercmd_forward_move",
    "usercmd_left_move", "FIRE", "JUMP", "DUCK", "FORWARD", "BACK",
    "LEFT", "RIGHT", "RIGHTCLICK", "RELOAD", "SCOREBOARD",
]


def _parts(raw_dir: str) -> list[str]:
    files = sorted(glob.glob(os.path.join(raw_dir, "*.parquet")))
    if not files:
        raise FileNotFoundError(f"no parquet parts in {raw_dir}")
    return files


def load_meta(raw_dir: str):
    players: dict[int, int] = {}
    tmax = 0
    for f in _parts(raw_dir):
        df = pd.read_parquet(f, columns=["tick", "steamid"])
        if len(df):
            tmax = max(tmax, int(df["tick"].max()))
            for sid in df["steamid"].unique():
                sid = int(sid)
                if sid not in players:
                    players[sid] = len(players)
    return players, tmax


def fill_arrays(raw_dir: str, players: dict, tmax: int,
                sample_ticks: np.ndarray):
    """One pass over the raw parts.

    Returns
      act : float32 [P, T, ACTION_DIM]
      st  : float32 [P, Ns, S_NF]  compact state, only at sample ticks
    """
    P, T = len(players), tmax + 1
    Ns = len(sample_ticks)
    act = np.full((P, T, ACTION_DIM), np.nan, dtype=np.float32)
    alive_arr = np.zeros((P, T), dtype=bool)
    st = np.full((P, Ns, S_NF), np.nan, dtype=np.float32)
    srow = np.full(T, -1, dtype=np.int32)
    srow[sample_ticks] = np.arange(Ns, dtype=np.int32)

    wmap = {c: i for i, c in enumerate(WEAPON_CATS)}
    files = _parts(raw_dir)
    t0 = time.time()
    for k, f in enumerate(files):
        df = pd.read_parquet(f, columns=RAW_COLS)
        tick = df["tick"].to_numpy(dtype=np.int64)
        pid = df["steamid"].map(players).to_numpy(dtype=np.int64)
        vx = df["usercmd_viewangle_x"].to_numpy("float32")
        vy = df["usercmd_viewangle_y"].to_numpy("float32")
        act[pid, tick, 0] = vx          # temporary: view angle, diffed below
        act[pid, tick, 1] = vy
        act[pid, tick, 2] = df["usercmd_forward_move"].to_numpy("float32")
        act[pid, tick, 3] = df["usercmd_left_move"].to_numpy("float32")
        for j, b in enumerate(BUTTONS[:10]):
            act[pid, tick, 4 + j] = df[b].to_numpy("float32")
        act[pid, tick, 14] = df["is_walking"].to_numpy("float32")
        alive_arr[pid, tick] = df["is_alive"].to_numpy("bool")

        sr = srow[tick]
        sel = sr >= 0
        if sel.any():
            p_s, t_s = pid[sel], sr[sel]
            g = lambda c: df[c].to_numpy("float32")[sel]
            st[p_s, t_s, S_X] = g("X")
            st[p_s, t_s, S_Y] = g("Y")
            st[p_s, t_s, S_Z] = g("Z")
            st[p_s, t_s, S_VX] = g("velocity_X")
            st[p_s, t_s, S_VY] = g("velocity_Y")
            st[p_s, t_s, S_VZ] = g("velocity_Z")
            st[p_s, t_s, S_VX_ANG] = vx[sel]
            st[p_s, t_s, S_VY_ANG] = vy[sel]
            st[p_s, t_s, S_HEALTH] = g("health")
            st[p_s, t_s, S_ARMOR] = g("armor_value")
            st[p_s, t_s, S_HELMET] = g("has_helmet")
            st[p_s, t_s, S_DEFUSER] = g("has_defuser")
            st[p_s, t_s, S_DUCK] = g("duck_amount")
            st[p_s, t_s, S_WALK] = g("is_walking")
            st[p_s, t_s, S_AIR] = g("is_airborne")
            st[p_s, t_s, S_ALIVE] = g("is_alive")
            st[p_s, t_s, S_TEAM] = g("team_num")
            st[p_s, t_s, S_SCOPED] = g("is_scoped")
            wcat = df["active_weapon_name"].fillna("").map(weapon_cat)
            st[p_s, t_s, S_WEAPON] = wcat.map(wmap).fillna(7.0).to_numpy("float32")[sel]
            inv = df["inventory"].fillna("").astype(str).str.lower()
            for j, key in enumerate(GRENADE_KEYWORDS):
                mask = np.zeros(len(df), dtype=bool)
                for kwx in GRENADE_KEYWORDS[key]:
                    mask |= inv.str.contains(kwx.lower(), regex=False).to_numpy()
                st[p_s, t_s, S_HE + j] = mask.astype("float32")[sel]
        if k % 10 == 0:
            print(f"[build] {k+1}/{len(files)} parts, {time.time()-t0:.0f}s",
                  flush=True)

    # realised view-angle deltas -> d_pitch / d_yaw
    vx, vy = act[:, :, 0], act[:, :, 1]
    dpx = np.full((P, T), np.nan, dtype=np.float32)
    dpy = np.full((P, T), np.nan, dtype=np.float32)
    dpx[:, :-1] = wrap_deg(vx[:, 1:] - vx[:, :-1])
    dpy[:, :-1] = wrap_deg(vy[:, 1:] - vy[:, :-1])
    good = np.isfinite(vx[:, :-1]) & np.isfinite(vx[:, 1:])
    dpx[:, :-1] = np.where(good, dpx[:, :-1], np.nan)
    good = np.isfinite(vy[:, :-1]) & np.isfinite(vy[:, 1:])
    dpy[:, :-1] = np.where(good, dpy[:, :-1], np.nan)
    act[:, :, 0] = dpx
    act[:, :, 1] = dpy
    # a tick is usable only if the player was alive and had a view angle
    # (dead players and spectators also carry usercmd data in GOTV demos)
    valid = alive_arr & np.isfinite(vx) & np.isfinite(vy)
    for k in range(ACTION_DIM):
        act[:, :, k] = np.where(valid, act[:, :, k], np.nan)
    return act, st


def state_features_one(a: np.ndarray) -> np.ndarray:
    """a: float32 [P, S_NF] state at one tick -> [P, STATE_DIM]."""
    P = a.shape[0]
    out = np.zeros((P, STATE_DIM), dtype=np.float32)
    alive = a[:, S_ALIVE] > 0.5
    pos = a[:, [S_X, S_Y, S_Z]]
    vel = a[:, [S_VX, S_VY, S_VZ]]
    yaw_deg = a[:, S_VY_ANG]
    team = a[:, S_TEAM]
    out[:, 0:3] = np.nan_to_num(pos)
    out[:, 3:6] = np.nan_to_num(vel)
    pitch = np.radians(np.nan_to_num(a[:, S_VX_ANG]))
    yaw = np.radians(np.nan_to_num(yaw_deg))
    out[:, 6] = np.sin(pitch)
    out[:, 7] = np.cos(pitch)
    out[:, 8] = np.sin(yaw)
    out[:, 9] = np.cos(yaw)
    out[:, 10] = np.nan_to_num(a[:, S_HEALTH])
    out[:, 11] = np.nan_to_num(a[:, S_ARMOR])
    out[:, 12] = np.nan_to_num(a[:, S_HELMET])
    out[:, 13] = np.nan_to_num(a[:, S_DEFUSER])
    out[:, 14] = np.nan_to_num(a[:, S_DUCK])
    out[:, 15] = np.nan_to_num(a[:, S_WALK])
    out[:, 16] = np.nan_to_num(a[:, S_AIR])
    out[:, 17] = np.nan_to_num(a[:, S_SCOPED])
    w = np.nan_to_num(a[:, S_WEAPON], nan=7.0).astype(np.int64)
    for c in range(len(WEAPON_CATS)):
        out[:, 18 + c] = (w == c).astype("float32")
    out[:, 23:28] = np.nan_to_num(
        a[:, [S_HE, S_FLASH, S_SMOKE, S_MOLOTOV, S_DECOY]])
    e0 = 28
    idx = np.where(alive)[0]
    n = len(idx)
    if n < 2:
        return out
    p, v, tm, yw = pos[idx], vel[idx], team[idx], yaw_deg[idx]
    d = p[:, None, :] - p[None, :, :]
    dist = np.sqrt((d ** 2).sum(-1))
    dist = np.where(tm[:, None] == tm[None, :], np.inf, dist)
    np.fill_diagonal(dist, np.inf)
    k = min(MAX_ENEMIES, n - 1)
    nearest = np.argsort(dist, axis=1)[:, :k]
    for slot in range(k):
        j = nearest[:, slot]
        has = np.isfinite(dist[np.arange(n), j])
        dxyz = d[np.arange(n), j, :]
        dd = dist[np.arange(n), j]
        brg = np.radians(wrap_deg(
            np.degrees(np.arctan2(dxyz[:, 1], dxyz[:, 0])) - yw))
        vals = [dxyz[:, 0], dxyz[:, 1], dxyz[:, 2], dd,
                np.sin(brg), np.cos(brg),
                np.nan_to_num(a[idx[j], S_HEALTH]), np.ones(n),
                (tm[j] == 3).astype("float32"),
                (np.abs(np.degrees(brg)) < FOV_DEG / 2).astype("float32"),
                v[j, 0] - v[:, 0], v[j, 1] - v[:, 1]]
        for c, val in enumerate(vals):
            out[idx, e0 + slot * 12 + c] = np.where(has, val, 0.0)
    return out


def build(raw_dir: str, out_dir: str, stride: int = 6, hist_len: int = HIST_LEN,
          max_samples: int | None = None, seed: int = 0) -> dict:
    os.makedirs(out_dir, exist_ok=True)
    players, tmax = load_meta(raw_dir)
    P, T = len(players), tmax + 1
    sample_ticks = np.arange(hist_len, T - 1, stride, dtype=np.int64)
    print(f"[build] players={P} ticks={T} sample_ticks={len(sample_ticks)} "
          f"raw={raw_dir}", flush=True)
    act, st = fill_arrays(raw_dir, players, tmax, sample_ticks)
    print(f"[build] act {act.shape} st {st.shape}", flush=True)

    rng = np.random.default_rng(seed)
    ctx_parts, hist_parts, tick_parts, pid_parts = [], [], [], []
    n_kept = 0
    for si, t in enumerate(sample_ticks):
        hist = act[:, t - hist_len + 1:t + 1, :]
        ok = np.isfinite(hist).all(axis=(1, 2))
        if not ok.any():
            continue
        s = state_features_one(st[:, si, :])
        ok &= np.isfinite(s).all(axis=1) & (st[:, si, S_ALIVE] > 0.5)
        idx = np.where(ok)[0]
        if len(idx) == 0:
            continue
        ctx_parts.append(s[idx])
        hist_parts.append(hist[idx])
        tick_parts.append(np.full(len(idx), t, dtype=np.int32))
        pid_parts.append(idx.astype(np.int8))
        n_kept += len(idx)
        if max_samples and n_kept >= max_samples:
            break
        if si % 5000 == 0:
            print(f"[build] {si}/{len(sample_ticks)} ticks, {n_kept} samples",
                  flush=True)
    ctx = np.concatenate(ctx_parts).astype("float32")
    hist = np.concatenate(hist_parts).astype("float32")
    tick = np.concatenate(tick_parts).astype(np.int32)
    pid = np.concatenate(pid_parts).astype(np.int8)
    if max_samples and len(ctx) > max_samples:
        sel = rng.choice(len(ctx), max_samples, replace=False)
        ctx, hist, tick, pid = ctx[sel], hist[sel], tick[sel], pid[sel]
    print(f"[build] samples: {len(ctx)}", flush=True)

    np.savez(os.path.join(out_dir, "dataset.npz"),
             ctx=ctx, hist=hist, tick=tick, pid=pid, act=act)
    meta = {"players": players, "tmax": int(tmax), "stride": stride,
            "hist_len": hist_len, "n_samples": int(len(ctx)),
            "state_dim": STATE_DIM, "action_dim": ACTION_DIM}
    with open(os.path.join(out_dir, "meta.json"), "w") as fh:
        json.dump(meta, fh, indent=2)
    print(f"[build] saved -> {out_dir}/dataset.npz", flush=True)
    return meta


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--stride", type=int, default=6)
    ap.add_argument("--max-samples", type=int, default=None)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    build(args.raw, args.out, args.stride, max_samples=args.max_samples,
          seed=args.seed)


if __name__ == "__main__":
    main()

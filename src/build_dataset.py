"""Build a windowed action-prediction dataset from raw extracted parts.

Memory-frugal by design (the sandbox has ~2 GB RAM): the raw demo is read
once, the per-(player,tick) action matrix is filled, and state features are
computed only for the sampled ticks.

CORRECTED SEMANTICS (audit 2026-12-28, docs/AUDIT_RU.md): datasets/results
in this repo predate these fixes, so retraining on a freshly built dataset
is NOT bit-identical to the historical runs -- that is intentional:

* action deltas are causal: act[t] holds view[t]-view[t-1] (the old code
  stored view[t+1]-view[t] at t, leaking one future tick into hist);
* state layout matches common.state_feature_names(): grenade flags live at
  indices 26..30 and the enemy block starts at 31 (the old code wrote
  grenades at 23..27, overwriting wpn_knife/grnade/other one-hot slots and
  shifting every enemy feature by 3, leaving indices 88..90 always zero);
* enemy relative features are other-minus-self (the old code used
  self-minus-other, flipping dx/dy/dz, the bearing and in_fov).

plugin/features.py reproduces the old ("legacy") layout on purpose so the
shipped checkpoint keeps working; use layout="fixed" with retrained models.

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
    "tick", "steamid", "name", "X", "Y", "Z", "velocity_X", "velocity_Y",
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


def _player_keys(df) -> list:
    """Player identity per row.

    Humans are keyed by steamid. Bots in GOTV/practice demos share
    steamid 0 (keying by steamid would collapse all bots into one player),
    so they are keyed by name instead: ("bot", <name>).
    """
    sid = df["steamid"].to_numpy()
    if "name" in df.columns:
        nm = df["name"].fillna("").astype(str).to_numpy()
    else:
        nm = np.full(len(df), "", dtype=object)
    return [int(s) if int(s) != 0 else ("bot", str(n))
            for s, n in zip(sid, nm)]


def _pid_array(df, players: dict) -> np.ndarray:
    """Vectorized row -> player-index lookup (humans by steamid via
    searchsorted over the sorted human keys, bots (steamid 0) by name).
    Bit-identical to mapping _player_keys(df) through `players`,
    without a Python loop over rows or a full sort of the column."""
    sid = df["steamid"].to_numpy()
    human_keys = sorted(k for k in players if not isinstance(k, tuple))
    if human_keys:
        human_sids = np.array([int(k) for k in human_keys], dtype=np.int64)
        lut = np.array([players[k] for k in human_keys], dtype=np.int64)
        pos = np.searchsorted(human_sids, sid)
        pos_clip = np.minimum(pos, len(human_sids) - 1)
        hit = (pos < len(human_sids)) & (human_sids[pos_clip] == sid)
        pid = np.where(hit, lut[pos_clip], -1).astype(np.int64)
    else:
        pid = np.full(len(df), -1, dtype=np.int64)
    bot_mask = sid == 0
    if bot_mask.any():
        if "name" in df.columns:
            nm = df["name"].fillna("").astype(str).to_numpy()
        else:
            nm = np.full(len(df), "", dtype=object)
        uniq_nm, inv_nm = np.unique(nm[bot_mask], return_inverse=True)
        bot_lut = np.array([players[("bot", str(n))] for n in uniq_nm],
                           dtype=np.int64)
        pid[bot_mask] = bot_lut[inv_nm]
    return pid


def load_meta(raw_dir: str):
    # Player indices follow first-appearance order across parts (as the
    # historical row-by-row scan did), computed from per-part uniques.
    players: dict = {}
    tmax = 0
    for f in _parts(raw_dir):
        cols = ["tick", "steamid"] + (["name"] if _has_col(f, "name") else [])
        df = pd.read_parquet(f, columns=cols)
        if not len(df):
            continue
        tmax = max(tmax, int(df["tick"].max()))
        sid = df["steamid"].to_numpy()
        cand = []  # (first row index, player key)
        nz = sid != 0
        if nz.any():
            idxs = np.flatnonzero(nz)
            u, first = np.unique(sid[nz], return_index=True)
            cand += [(int(idxs[i]), int(v)) for v, i in zip(u, first)]
        if (~nz).any():
            idxs = np.flatnonzero(~nz)
            if "name" in df.columns:
                nm = df["name"].fillna("").astype(str).to_numpy()
            else:
                nm = np.full(len(df), "", dtype=object)
            u, first = np.unique(nm[~nz], return_index=True)
            cand += [(int(idxs[i]), ("bot", str(v))) for v, i in zip(u, first)]
        for _, key in sorted(cand):
            if key not in players:
                players[key] = len(players)
    return players, tmax


_CAT_ID_CACHE: dict = {}
_INV_FLAG_CACHE: dict = {}


def _cat_id_for(name, wmap) -> int:
    v = _CAT_ID_CACHE.get(name)
    if v is None:
        v = wmap.get(weapon_cat(name), 7)
        _CAT_ID_CACHE[name] = v
    return v


def _weapon_cat_ids(series, sel, wmap) -> np.ndarray:
    """weapon_cat category indices for the selected rows only, via a
    per-unique-name lookup (identical mapping to .map(weapon_cat).map(wmap))."""
    names = series.fillna("").astype(str).to_numpy()[sel]
    uniq, codes = np.unique(names, return_inverse=True)
    lut = np.array([_cat_id_for(str(u), wmap) for u in uniq], dtype=np.float32)
    return lut[codes]


def _inv_flags(series, sel, st, p_s, t_s) -> None:
    """Grenade-possession flags for selected rows, via unique-string cache
    (identical booleans to per-row str.contains over the substring lists)."""
    inv = series.fillna("").astype(str).str.lower().to_numpy()[sel]
    uniq, codes = np.unique(inv, return_inverse=True)
    table = np.zeros((len(uniq), len(GRENADE_KEYWORDS)), dtype=bool)
    for i, u in enumerate(uniq):
        got = _INV_FLAG_CACHE.get(u)
        if got is None:
            got = tuple(any(kw.lower() in u for kw in GRENADE_KEYWORDS[key])
                        for key in GRENADE_KEYWORDS)
            _INV_FLAG_CACHE[u] = got
        table[i] = got
    flags = table[codes]
    for j in range(len(GRENADE_KEYWORDS)):
        st[p_s, t_s, S_HE + j] = flags[:, j].astype("float32")

def _schema_names(path: str) -> list:
    import pyarrow.parquet as pq
    return pq.read_schema(path).names


def _has_col(path: str, col: str) -> bool:
    return col in _schema_names(path)


def fill_arrays(raw_dir: str, players: dict, tmax: int,
                sample_ticks: np.ndarray, layout: str = "fixed"):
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
        avail = [c for c in RAW_COLS if _has_col(f, c)]
        df = pd.read_parquet(f, columns=avail)
        for c in RAW_COLS:
            if c not in df.columns:
                df[c] = np.nan
        tick = df["tick"].to_numpy(dtype=np.int64)
        pid = _pid_array(df, players)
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
            st[p_s, t_s, S_WEAPON] = _weapon_cat_ids(df["active_weapon_name"], sel, wmap)
            _inv_flags(df["inventory"], sel, st, p_s, t_s)
        print(f"[build] part {k+1}/{len(files)}, {time.time()-t0:.0f}s",
              flush=True)

    # realised view-angle deltas -> d_pitch / d_yaw.
    # layout="fixed": causal -- act[t] = view[t] - view[t-1] (delta INTO
    #   tick t), so a history ending at t uses only data available at t.
    # layout="legacy": historical -- act[t] = view[t+1] - view[t], stored
    #   at t (leaks one future tick into hist; reproduced only so datasets
    #   for the shipped checkpoint can be rebuilt bit-identically).
    # Copies are required either way: act[:, :, 0] is a view, assigning
    # deltas into it would mutate the source angles.
    vx = act[:, :, 0].copy()
    vy = act[:, :, 1].copy()
    dpx = np.full((P, T), np.nan, dtype=np.float32)
    dpy = np.full((P, T), np.nan, dtype=np.float32)
    if layout == "legacy":
        if T > 1:
            dpx[:, :-1] = wrap_deg(vx[:, 1:] - vx[:, :-1])
            dpy[:, :-1] = wrap_deg(vy[:, 1:] - vy[:, :-1])
            good = np.isfinite(vx[:, :-1]) & np.isfinite(vx[:, 1:])
            dpx[:, :-1] = np.where(good, dpx[:, :-1], np.nan)
            good = np.isfinite(vy[:, :-1]) & np.isfinite(vy[:, 1:])
            dpy[:, :-1] = np.where(good, dpy[:, :-1], np.nan)
        act[:, :, 0] = dpx
        act[:, :, 1] = dpy
        # historical validity mask (computed on the overwritten views,
        # i.e. delta-finite) -- reproduced for bit-identical legacy sets
        valid = alive_arr & np.isfinite(dpx) & np.isfinite(dpy)
    elif layout == "fixed":
        if T > 1:
            dpx[:, 1:] = wrap_deg(vx[:, 1:] - vx[:, :-1])
            dpy[:, 1:] = wrap_deg(vy[:, 1:] - vy[:, :-1])
            good = np.isfinite(vx[:, 1:]) & np.isfinite(vx[:, :-1])
            dpx[:, 1:] = np.where(good, dpx[:, 1:], np.nan)
            good = np.isfinite(vy[:, 1:]) & np.isfinite(vy[:, :-1])
            dpy[:, 1:] = np.where(good, dpy[:, 1:], np.nan)
        act[:, :, 0] = dpx
        act[:, :, 1] = dpy
        # usable only if alive and both view[t] and view[t-1] exist
        # (dead players/spectators also carry usercmd data in GOTV demos)
        prev_ok_x = np.concatenate([np.zeros((P, 1), bool),
                                    np.isfinite(vx[:, :-1])], axis=1)
        prev_ok_y = np.concatenate([np.zeros((P, 1), bool),
                                    np.isfinite(vy[:, :-1])], axis=1)
        valid = (alive_arr & np.isfinite(vx) & np.isfinite(vy)
                 & prev_ok_x & prev_ok_y)
    else:
        raise ValueError(f"unknown layout {layout!r}")
    for k in range(ACTION_DIM):
        act[:, :, k] = np.where(valid, act[:, :, k], np.nan)
    return act, st


def state_features_one(a: np.ndarray, layout: str = "fixed") -> np.ndarray:
    """a: float32 [P, S_NF] state at one tick -> [P, STATE_DIM].

    layout="fixed" (default) matches common.state_feature_names().
    layout="legacy" reproduces the historical shifted/flipped layout so
    datasets for the shipped checkpoint can be rebuilt bit-identically.
    """
    if layout not in ("fixed", "legacy"):
        raise ValueError(f"unknown layout {layout!r}")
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
    # grenade flags follow the weapon one-hot (indices 26..30 in
    # state_feature_names). The historical code wrote them at 23:28,
    # overwriting wpn_knife/wpn_grenade/wpn_other and shifting the whole
    # enemy block by 3 -- layout="fixed" writes 26:31; layout="legacy"
    # reproduces the historical writes exactly (including the overwrite).
    gren0 = 23 if layout == "legacy" else 26
    out[:, gren0:gren0 + 5] = np.nan_to_num(
        a[:, [S_HE, S_FLASH, S_SMOKE, S_MOLOTOV, S_DECOY]])
    e0 = 28 if layout == "legacy" else 31
    idx = np.where(alive)[0]
    n = len(idx)
    if n < 2:
        return out
    p, v, tm, yw = pos[idx], vel[idx], team[idx], yaw_deg[idx]
    # d[i, j]: fixed = p[j]-p[i] (other minus self); legacy = p[i]-p[j]
    # (historical sign flip of dx/dy/dz, bearing and in_fov)
    if layout == "legacy":
        d = p[:, None, :] - p[None, :, :]
    else:
        d = p[None, :, :] - p[:, None, :]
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


def _state_features_batch(a: np.ndarray, layout: str = "fixed") -> np.ndarray:
    """a: float32 [B, P, S_NF] -> [B, P, STATE_DIM].

    Vectorized twin of state_features_one (bit-identical output; the
    per-tick loop called it ~7x per 10k sample ticks on tiny [10, 24]
    arrays, which dominated build time). Dead self rows keep zero enemy
    features via the alive mask, matching the compacted per-tick code.
    """
    if layout not in ("fixed", "legacy"):
        raise ValueError(f"unknown layout {layout!r}")
    B, P, _ = a.shape
    out = np.zeros((B, P, STATE_DIM), dtype=np.float32)
    alive = a[:, :, S_ALIVE] > 0.5
    pos = a[:, :, [S_X, S_Y, S_Z]]
    vel = a[:, :, [S_VX, S_VY, S_VZ]]
    yaw_deg = a[:, :, S_VY_ANG]
    team = a[:, :, S_TEAM]
    out[:, :, 0:3] = np.nan_to_num(pos)
    out[:, :, 3:6] = np.nan_to_num(vel)
    pitch = np.radians(np.nan_to_num(a[:, :, S_VX_ANG]))
    yaw = np.radians(np.nan_to_num(yaw_deg))
    out[:, :, 6] = np.sin(pitch)
    out[:, :, 7] = np.cos(pitch)
    out[:, :, 8] = np.sin(yaw)
    out[:, :, 9] = np.cos(yaw)
    out[:, :, 10] = np.nan_to_num(a[:, :, S_HEALTH])
    out[:, :, 11] = np.nan_to_num(a[:, :, S_ARMOR])
    out[:, :, 12] = np.nan_to_num(a[:, :, S_HELMET])
    out[:, :, 13] = np.nan_to_num(a[:, :, S_DEFUSER])
    out[:, :, 14] = np.nan_to_num(a[:, :, S_DUCK])
    out[:, :, 15] = np.nan_to_num(a[:, :, S_WALK])
    out[:, :, 16] = np.nan_to_num(a[:, :, S_AIR])
    out[:, :, 17] = np.nan_to_num(a[:, :, S_SCOPED])
    w = np.nan_to_num(a[:, :, S_WEAPON], nan=7.0).astype(np.int64)
    for c in range(len(WEAPON_CATS)):
        out[:, :, 18 + c] = (w == c).astype("float32")
    gren0 = 23 if layout == "legacy" else 26
    out[:, :, gren0:gren0 + 5] = np.nan_to_num(
        a[:, :, [S_HE, S_FLASH, S_SMOKE, S_MOLOTOV, S_DECOY]])
    e0 = 28 if layout == "legacy" else 31
    k = min(MAX_ENEMIES, P - 1)
    if k <= 0:
        return out
    if layout == "legacy":
        d = pos[:, :, None, :] - pos[:, None, :, :]
    else:
        d = pos[:, None, :, :] - pos[:, :, None, :]
    dist = np.sqrt((d ** 2).sum(-1))
    same_team = team[:, :, None] == team[:, None, :]
    dist = np.where(same_team, np.inf, dist)
    _ip = np.arange(P)
    dist[:, _ip, _ip] = np.inf
    dist = np.where(alive[:, None, :], dist, np.inf)  # dead targets excluded
    nearest = np.argsort(dist, axis=2)[:, :, :k]
    health_all = a[:, :, S_HEALTH]
    for slot in range(k):
        j = nearest[:, :, slot]
        dd = np.take_along_axis(dist, j[:, :, None], axis=2)[:, :, 0]
        has = np.isfinite(dd) & alive
        dxyz = np.take_along_axis(d, j[:, :, None, None], axis=2)[:, :, 0, :]
        brg = np.radians(wrap_deg(
            np.degrees(np.arctan2(dxyz[:, :, 1], dxyz[:, :, 0])) - yaw_deg))
        health_j = np.take_along_axis(health_all, j, axis=1)
        team_j = np.take_along_axis(team, j, axis=1)
        vx_j = np.take_along_axis(vel[:, :, 0], j, axis=1)
        vy_j = np.take_along_axis(vel[:, :, 1], j, axis=1)
        vals = [dxyz[:, :, 0], dxyz[:, :, 1], dxyz[:, :, 2], dd,
                np.sin(brg), np.cos(brg),
                np.nan_to_num(health_j), np.ones_like(dd),
                (team_j == 3).astype("float32"),
                (np.abs(np.degrees(brg)) < FOV_DEG / 2).astype("float32"),
                vx_j - vel[:, :, 0], vy_j - vel[:, :, 1]]
        for c, val in enumerate(vals):
            out[:, :, e0 + slot * 12 + c] = np.where(has, val, 0.0)
    return out

def build(raw_dir: str, out_dir: str, stride: int = 6, hist_len: int = HIST_LEN,
          max_samples: int | None = None, seed: int = 0,
          layout: str = "fixed") -> dict:
    if layout not in ("fixed", "legacy"):
        raise ValueError(f"unknown layout {layout!r}")
    os.makedirs(out_dir, exist_ok=True)
    players, tmax = load_meta(raw_dir)
    P, T = len(players), tmax + 1
    sample_ticks = np.arange(hist_len, T - 1, stride, dtype=np.int64)
    print(f"[build] players={P} ticks={T} sample_ticks={len(sample_ticks)} "
          f"layout={layout} raw={raw_dir}", flush=True)
    act, st = fill_arrays(raw_dir, players, tmax, sample_ticks, layout)
    print(f"[build] act {act.shape} st {st.shape}", flush=True)

    rng = np.random.default_rng(seed)
    # finite-history mask for every tick at once (cumulative bad-tick counts):
    # hist_ok[p, t] iff act[p, t-hist_len+1 .. t] is fully finite
    _fin = np.isfinite(act).all(axis=2)
    _cum = np.zeros((P, T + 1), dtype=np.int32)
    np.cumsum(~_fin, axis=1, out=_cum[:, 1:])
    hist_ok = np.zeros((P, T), dtype=bool)
    if T >= hist_len:
        hist_ok[:, hist_len - 1:] = (_cum[:, hist_len:]
                                     - _cum[:, :T - hist_len + 1]) == 0
    ctx_parts, hist_parts, tick_parts, pid_parts = [], [], [], []
    n_kept = 0
    t_loop = time.time()
    _B = 1024
    _off = np.arange(1 - hist_len, 1)[None, :]  # hist window offsets
    for start in range(0, len(sample_ticks), _B):
        _si = sample_ticks[start:start + _B]
        s_batch = _state_features_batch(
            st[:, start:start + _B, :].transpose(1, 0, 2), layout)
        # ok[p, b]: identical acceptance test to the old per-tick loop,
        # evaluated for the whole batch at once (row order preserved:
        # tick-major, then pid ascending -- see the nonzero below).
        ok = (hist_ok[:, _si]
              & np.isfinite(s_batch).all(axis=2).T
              & (st[:, start:start + _B, S_ALIVE] > 0.5))
        if max_samples and n_kept + int(ok.sum()) >= max_samples:
            # replicate the per-tick cutoff exactly: keep everything up to
            # and including the first tick that reaches the cap
            cum = n_kept + np.cumsum(ok.sum(axis=0))
            cut = int(np.argmax(cum >= max_samples))
            ok[:, cut + 1:] = False
        bi_idx, p_idx = np.nonzero(ok.T)
        if len(bi_idx):
            _ticks = _si[bi_idx]
            ctx_parts.append(s_batch[bi_idx, p_idx])
            hist_parts.append(act[p_idx[:, None], _ticks[:, None] + _off])
            tick_parts.append(_ticks.astype(np.int32))
            pid_parts.append(p_idx.astype(np.int8))
            n_kept += len(bi_idx)
        if start % 5000 < _B:
            print(f"[build] {start}/{len(sample_ticks)} ticks, {n_kept} samples, "
                  f"{time.time() - t_loop:.0f}s", flush=True)
        if max_samples and n_kept >= max_samples:
            break
    if not ctx_parts:
        raise ValueError(
            f"no valid samples in {raw_dir}: every sampled tick failed the "
            "alive + finite-history filter (check stride/hist_len and that "
            "the demo rows carry usercmd view angles)")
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
    meta = {"players": {str(k): int(v) for k, v in players.items()},
            "tmax": int(tmax), "stride": stride, "layout": layout,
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
    ap.add_argument("--layout", default="fixed", choices=("fixed", "legacy"),
                    help="fixed: corrected features (default, for new "
                         "training); legacy: historical shifted/flipped "
                         "features matching the shipped checkpoint")
    args = ap.parse_args()
    build(args.raw, args.out, args.stride, max_samples=args.max_samples,
          seed=args.seed, layout=args.layout)


if __name__ == "__main__":
    main()

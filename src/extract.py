"""Extract a raw per-tick / per-player table from a CS2 GOTV demo.

Writes one Parquet part per tick chunk into data/raw/<name>/ so that the
downstream dataset builder can stream the parts instead of holding the
whole demo in memory.

Usage:
    python -m src.extract --demo /path/to.dem --out data/raw/inferno
"""
import argparse
import os
import sys
import time

import numpy as np
import pandas as pd

RAW_PROPS = [
    "tick", "steamid", "name",
    "X", "Y", "Z", "velocity_X", "velocity_Y", "velocity_Z",
    "pitch", "yaw",
    "health", "armor_value", "has_helmet", "has_defuser",
    "duck_amount", "is_walking", "is_airborne", "is_alive", "team_num",
    "active_weapon_name", "inventory", "is_scoped", "flash_duration",
    "usercmd_viewangle_x", "usercmd_viewangle_y",
    "usercmd_forward_move", "usercmd_left_move",
    "FIRE", "JUMP", "DUCK", "FORWARD", "BACK", "LEFT", "RIGHT",
    "RIGHTCLICK", "RELOAD", "SCOREBOARD",
]

FLOAT_COLS = [
    "X", "Y", "Z", "velocity_X", "velocity_Y", "velocity_Z",
    "pitch", "yaw", "health", "armor_value", "duck_amount",
    "usercmd_viewangle_x", "usercmd_viewangle_y",
    "usercmd_forward_move", "usercmd_left_move", "flash_duration",
]
INT_COLS = ["tick", "steamid", "team_num"]
BOOL_COLS = ["has_helmet", "has_defuser", "is_walking", "is_airborne",
             "is_alive", "is_scoped",
             "FIRE", "JUMP", "DUCK", "FORWARD", "BACK", "LEFT", "RIGHT",
             "RIGHTCLICK", "RELOAD", "SCOREBOARD"]


def extract(demo_path: str, out_dir: str, chunk_ticks: int = 8192,
            max_ticks: int | None = None) -> None:
    import demoparser2

    os.makedirs(out_dir, exist_ok=True)
    parser = demoparser2.DemoParser(demo_path)
    header = parser.parse_header()
    print(f"[extract] {demo_path}")
    print(f"[extract] header: map={header.get('map_name')} "
          f"patch={header.get('patch_version')} server={header.get('server_name')}")

    # demoparser2 clamps an over-wide tick range to the demo length, so one
    # cheap "tick"-only parse gives us both ends of the tick range.
    probe = parser.parse_ticks(wanted_props=["tick"], ticks=range(0, 5_000_000))
    if len(probe) == 0 or "tick" not in probe.columns \
            or probe["tick"].isna().all():
        raise ValueError(
            f"no ticks parsed from {demo_path} (empty/corrupt demo, or "
            "demoparser2 could not parse it)")
    tick0 = int(probe["tick"].min())
    tick1 = int(probe["tick"].max())
    if tick1 < tick0:
        raise ValueError(f"empty tick range in {demo_path}")
    del probe
    if max_ticks is not None:
        tick1 = min(tick1, tick0 + max_ticks - 1)
    print(f"[extract] tick range: {tick0}..{tick1} ({tick1 - tick0 + 1} ticks)")

    n_parts = 0
    t_start = time.time()
    tick = tick0
    while tick <= tick1:
        stop = min(tick + chunk_ticks, tick1 + 1)
        df = parser.parse_ticks(wanted_props=RAW_PROPS, ticks=range(tick, stop))
        if len(df) == 0:
            tick = stop
            continue
        for c in FLOAT_COLS:
            if c in df.columns:
                df[c] = pd.to_numeric(df[c], errors="coerce").astype("float32")
        for c in INT_COLS:
            if c in df.columns:
                df[c] = pd.to_numeric(df[c], errors="coerce").fillna(0).astype("int64")
        for c in BOOL_COLS:
            if c in df.columns:
                df[c] = df[c].fillna(False).astype("int8")
        for c in ["name", "active_weapon_name"]:
            if c in df.columns:
                df[c] = df[c].fillna("").astype("string")
        if "inventory" in df.columns:
            df["inventory"] = df["inventory"].astype("string")
        part = os.path.join(out_dir, f"part-{n_parts:04d}.parquet")
        df.to_parquet(part, index=False)
        n_parts += 1
        tick = stop
        if n_parts % 10 == 0:
            el = time.time() - t_start
            print(f"[extract] {n_parts} parts, tick {tick}/{tick1}, {el:.0f}s",
                  flush=True)
    print(f"[extract] done: {n_parts} parts -> {out_dir} "
          f"({time.time() - t_start:.0f}s)")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--demo", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--chunk-ticks", type=int, default=8192)
    ap.add_argument("--max-ticks", type=int, default=None)
    args = ap.parse_args()
    extract(args.demo, args.out, args.chunk_ticks, args.max_ticks)


if __name__ == "__main__":
    main()

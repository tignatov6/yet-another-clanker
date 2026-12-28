"""Extract a raw per-tick / per-player table from a CS2 GOTV demo.

Writes one Parquet part per tick chunk into data/raw/<name>/ so that the
downstream dataset builder can stream the parts instead of holding the
whole demo in memory.

Usage:
    python -m src.extract --demo /path/to.dem --out data/raw/inferno

Performance notes (measured on the demoparser2 test demo, 58k ticks):
demoparser2 has no cross-call cache -- every parse_ticks() call re-reads
the demo file (seeking by tick), so the number of calls matters.  The
"inventory" prop alone costs ~44% of a full parse, while downstream only
needs grenade-possession flags from it and possession changes rarely;
we therefore gather inventory every 64 ticks and forward-filled it
within the chunk (~14x cheaper than gathering it for every tick).
Chunks default to 32768 ticks and progress is printed after every
chunk (previously the first progress line appeared after 10 chunks of
8192 ticks, which made the step look hung for minutes on big demos).
End of demo is confirmed with a tick-only probe of the next chunk
range (a full parse past EOF costs ~0.7s vs ~0.3s tick-only).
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

INVENTORY_SAMPLE_EVERY = 64  # ticks; possession changes are rare vs tick rate


def _convert(df: pd.DataFrame) -> None:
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
        df["inventory"] = df["inventory"].fillna("").astype("string")


def extract(demo_path: str, out_dir: str, chunk_ticks: int = 32768,
            max_ticks: int | None = None) -> None:
    import demoparser2

    os.makedirs(out_dir, exist_ok=True)
    parser = demoparser2.DemoParser(demo_path)
    header = parser.parse_header()
    print(f"[extract] {demo_path}", flush=True)
    print(f"[extract] header: map={header.get('map_name')} "
          f"patch={header.get('patch_version')} server={header.get('server_name')}",
          flush=True)

    props = [c for c in RAW_PROPS if c != "inventory"]
    n_parts = 0
    t_start = time.time()
    tick = 0
    tick0_seen = None
    last_tick_seen = None
    hard_stop = None  # tick0 + max_ticks, once the first tick is seen
    empty_streak = 0
    inv_warned = False

    while tick < 20_000_000:
        stop = tick + chunk_ticks
        if hard_stop is not None:
            stop = min(stop, hard_stop)
        t_chunk = time.time()
        df = parser.parse_ticks(wanted_props=props, ticks=range(tick, stop))
        if len(df) == 0:
            if n_parts > 0:
                # End-of-demo confirmation with a cheap tick-only probe over
                # the next chunk range: a full parse past EOF costs ~0.7s vs
                # ~0.3s tick-only (measured on the demoparser2 test demo),
                # and the probe yields no rows either way, so the written
                # parts are unchanged. If data resumes after a one-chunk
                # gap, the loop parses that chunk fully as before. On probe
                # error, fall back to simply advancing (previous behaviour).
                try:
                    probe = parser.parse_ticks(
                        wanted_props=["tick"],
                        ticks=range(stop, stop + chunk_ticks))
                    if len(probe) == 0:
                        break
                except Exception:
                    pass
            tick = stop
            continue

        df["tick"] = pd.to_numeric(df["tick"], errors="coerce").fillna(0).astype("int64")
        df["steamid"] = pd.to_numeric(df["steamid"], errors="coerce").fillna(0).astype("int64")
        if tick0_seen is None:
            tick0_seen = int(df["tick"].min())
            if max_ticks is not None:
                hard_stop = tick0_seen + max_ticks
                df = df[df["tick"] < hard_stop]
                if len(df) == 0:
                    break
            print(f"[extract] first tick {tick0_seen}; chunk={chunk_ticks} "
                  f"inventory sampled every {INVENTORY_SAMPLE_EVERY} ticks", flush=True)
        last_tick_seen = int(df["tick"].max())

        # inventory: sampled gather + forward-fill per player within the chunk
        try:
            inv = parser.parse_ticks(
                wanted_props=["tick", "steamid", "inventory"],
                ticks=range(tick, stop, INVENTORY_SAMPLE_EVERY))
            if len(inv) and "inventory" in inv.columns:
                inv["tick"] = pd.to_numeric(inv["tick"], errors="coerce").fillna(0).astype("int64")
                inv["steamid"] = pd.to_numeric(inv["steamid"], errors="coerce").fillna(0).astype("int64")
                inv = inv[["tick", "steamid", "inventory"]].sort_values(
                    ["tick", "steamid"], kind="stable")
                base = df.sort_values(["tick", "steamid"], kind="stable")
                merged = pd.merge_asof(base, inv, on="tick", by="steamid",
                                       direction="backward")
                merged["inventory"] = merged.groupby("steamid")["inventory"].bfill()
                df = merged.reset_index(drop=True)
            else:
                df["inventory"] = ""
        except Exception as e:
            if not inv_warned:
                print(f"[extract] ⚠️ inventory sampling failed "
                      f"({type(e).__name__}: {e}); grenade flags will be empty",
                      flush=True)
                inv_warned = True
            df["inventory"] = ""

        _convert(df)
        part = os.path.join(out_dir, f"part-{n_parts:04d}.parquet")
        df.to_parquet(part, index=False)
        n_parts += 1
        elapsed = time.time() - t_start
        done_ticks = last_tick_seen - tick0_seen + 1
        rate = done_ticks / elapsed if elapsed > 0 else 0.0
        print(f"[extract] part {n_parts}: ticks {tick}..{stop - 1} rows={len(df)} "
              f"chunk {time.time() - t_chunk:.1f}s elapsed {elapsed:.0f}s "
              f"(~{rate:.0f} ticks/s)", flush=True)
        tick = stop
        if hard_stop is not None and tick >= hard_stop:
            break

    if n_parts == 0:
        raise ValueError(
            f"no ticks parsed from {demo_path} (empty/corrupt demo, or "
            "demoparser2 could not parse it)")
    print(f"[extract] done: {n_parts} parts -> {out_dir} "
          f"({time.time() - t_start:.0f}s, ticks {tick0_seen}..{last_tick_seen})",
          flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--demo", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--chunk-ticks", type=int, default=32768)
    ap.add_argument("--max-ticks", type=int, default=None)
    args = ap.parse_args()
    extract(args.demo, args.out, args.chunk_ticks, args.max_ticks)


if __name__ == "__main__":
    main()

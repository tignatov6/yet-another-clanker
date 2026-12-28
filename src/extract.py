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

With --workers N (N > 1) chunk ranges are parsed by a process pool in
waves; the ranges are exactly the sequential ones, so the written
parts are identical -- only the wall time shrinks (threads do not help:
the Rust parser holds the GIL, ~1.0x measured; processes measured
~1.2x on a 2-core sandbox and scale with core count).
"""
import argparse
import os
import shutil
import time
from collections import deque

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


def _parse_chunk(demo_path: str, start: int, stop: int, out_path: str) -> dict:
    """Parse one tick range [start, stop), sample + forward-fill inventory
    within it, convert dtypes and write the parquet part to out_path.

    Returns {"rows", "tick_min", "tick_max", "inv_failed", "inv_error"}:
    rows = rows written (0 when the range contains no data -- then nothing
    is written); tick_min = minimum tick in the parsed range (None when
    empty); tick_max = maximum tick written.
    """
    import demoparser2

    parser = demoparser2.DemoParser(demo_path)
    props = [c for c in RAW_PROPS if c != "inventory"]
    df = parser.parse_ticks(wanted_props=props, ticks=range(start, stop))
    if len(df) == 0:
        return {"rows": 0, "tick_min": None, "tick_max": None,
                "inv_failed": False, "inv_error": ""}
    df["tick"] = pd.to_numeric(df["tick"], errors="coerce").fillna(0).astype("int64")
    df["steamid"] = pd.to_numeric(df["steamid"], errors="coerce").fillna(0).astype("int64")
    tick_min = int(df["tick"].min())

    inv_failed = False
    inv_error = ""
    try:
        inv = parser.parse_ticks(
            wanted_props=["tick", "steamid", "inventory"],
            ticks=range(start, stop, INVENTORY_SAMPLE_EVERY))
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
        inv_failed = True
        inv_error = f"{type(e).__name__}: {e}"
        df["inventory"] = ""

    _convert(df)
    df.to_parquet(out_path, index=False)
    return {"rows": len(df), "tick_min": tick_min,
            "tick_max": int(df["tick"].max()),
            "inv_failed": inv_failed, "inv_error": inv_error}


def _chunk_worker(task):
    """Pool worker: parse one chunk range into its temp part file.
    Top-level so it is picklable for ProcessPoolExecutor."""
    demo_path, idx, start, stop, tmp_path = task
    res = _parse_chunk(demo_path, start, stop, tmp_path)
    return {"idx": idx, "start": start, "stop": stop, "tmp_path": tmp_path, **res}


def _warn_inv(res, state):
    if res["inv_failed"] and not state["warned"]:
        print(f"[extract] ⚠️ inventory sampling failed ({res['inv_error']}); "
              "grenade flags will be empty", flush=True)
        state["warned"] = True


def _extract_sequential(parser, demo_path, out_dir, chunk_ticks, max_ticks, t_start):
    n_parts = 0
    tick = 0
    tick0_seen = None
    last_tick_seen = None
    hard_stop = None
    inv_state = {"warned": False}

    while tick < 20_000_000:
        stop = tick + chunk_ticks
        if hard_stop is not None:
            stop = min(stop, hard_stop)
        if stop <= tick:
            # hard_stop already reached (e.g. an empty gap chunk straddled
            # it and the probe beyond it found later data); also guards
            # against empty ranges, which demoparser2 reads as "all ticks"
            break
        t_chunk = time.time()
        part_path = os.path.join(out_dir, f"part-{n_parts:04d}.parquet")
        res = _parse_chunk(demo_path, tick, stop, part_path)
        if res["tick_min"] is None:
            if n_parts > 0:
                # End-of-demo confirmation with a cheap tick-only probe over
                # the next chunk range (a full parse past EOF costs ~0.7s vs
                # ~0.3s tick-only; the probe yields no rows either way, so
                # the written parts are unchanged). If data resumes after
                # a one-chunk gap, the loop parses that chunk fully. On
                # probe error, fall back to simply advancing.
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

        if tick0_seen is None:
            tick0_seen = res["tick_min"]
            if max_ticks is not None:
                hard_stop = tick0_seen + max_ticks
            print(f"[extract] first tick {tick0_seen}; chunk={chunk_ticks} "
                  f"inventory sampled every {INVENTORY_SAMPLE_EVERY} ticks", flush=True)
        _warn_inv(res, inv_state)

        rows, tmax = res["rows"], res["tick_max"]
        if hard_stop is not None and tmax >= hard_stop:
            # only the chunk that first reveals hard_stop can overshoot it
            df = pd.read_parquet(part_path)
            df = df[df["tick"] < hard_stop]
            if len(df) == 0:
                os.remove(part_path)
                break
            df.to_parquet(part_path, index=False)
            rows, tmax = len(df), int(df["tick"].max())

        n_parts += 1
        last_tick_seen = tmax
        elapsed = time.time() - t_start
        done_ticks = last_tick_seen - tick0_seen + 1
        rate = done_ticks / elapsed if elapsed > 0 else 0.0
        print(f"[extract] part {n_parts}: ticks {tick}..{stop - 1} rows={rows} "
              f"chunk {time.time() - t_chunk:.1f}s elapsed {elapsed:.0f}s "
              f"(~{rate:.0f} ticks/s)", flush=True)
        tick = stop
        if hard_stop is not None and tick >= hard_stop:
            break
    return n_parts, tick0_seen, last_tick_seen


def _extract_parallel(demo_path, out_dir, chunk_ticks, max_ticks, workers, t_start):
    """Wave-based chunk parallelism with sequential-identical output.

    Chunk ranges are exactly the sequential ones ([k*chunk, (k+1)*chunk)),
    workers parse into temp parts, and the main process consumes results
    in chunk order applying the same rules as the sequential loop (skip
    pre-data/gap empties, stop at two consecutive empty chunks once data
    has started, honour max_ticks via a final filter of the crossing
    part). Kept parts are then renamed sequentially.
    """
    import multiprocessing as mp
    from concurrent.futures import ProcessPoolExecutor

    tmpdir = os.path.join(out_dir, ".chunks_tmp")
    os.makedirs(tmpdir, exist_ok=True)
    mp_ctx = (mp.get_context("fork") if "fork" in mp.get_all_start_methods()
              else mp.get_context())
    kept = []
    buffer = deque()
    next_idx = 0
    data_started = False
    tick0_seen = None
    hard_stop = None
    inv_state = {"warned": False}

    def fetch_wave(ex):
        nonlocal next_idx
        tasks = []
        while len(tasks) < workers:
            start = next_idx * chunk_ticks
            if start >= 20_000_000:
                break
            tasks.append((demo_path, next_idx, start, start + chunk_ticks,
                          os.path.join(tmpdir, f"chunk-{next_idx:05d}.parquet")))
            next_idx += 1
        if not tasks:
            return False
        buffer.extend(ex.map(_chunk_worker, tasks))
        print(f"[extract] fetched chunks {tasks[0][1]}..{tasks[-1][1]} "
              f"(ticks {tasks[0][2]}..{tasks[-1][3] - 1}) "
              f"elapsed {time.time() - t_start:.0f}s workers={workers}", flush=True)
        return True

    try:
        with ProcessPoolExecutor(workers, mp_context=mp_ctx) as ex:
            while True:
                if not buffer and not fetch_wave(ex):
                    break
                res = buffer.popleft()
                if res["tick_min"] is None:
                    if not data_started:
                        continue
                    while not buffer:
                        if not fetch_wave(ex):
                            break
                    nxt = buffer[0] if buffer else None
                    if nxt is None or nxt["tick_min"] is None:
                        break
                    continue
                if not data_started:
                    data_started = True
                    tick0_seen = res["tick_min"]
                    if max_ticks is not None:
                        hard_stop = tick0_seen + max_ticks
                    print(f"[extract] first tick {tick0_seen}; chunk={chunk_ticks} "
                          f"inventory sampled every {INVENTORY_SAMPLE_EVERY} ticks", flush=True)
                _warn_inv(res, inv_state)
                if hard_stop is not None and res["start"] >= hard_stop:
                    break
                kept.append(res)
                if hard_stop is not None and res["stop"] > hard_stop:
                    break

        n_parts = 0
        last_tick_seen = None
        for res in kept:
            final = os.path.join(out_dir, f"part-{n_parts:04d}.parquet")
            rows, tmax = res["rows"], res["tick_max"]
            if hard_stop is not None and res["stop"] > hard_stop:
                df = pd.read_parquet(res["tmp_path"])
                df = df[df["tick"] < hard_stop]
                if len(df) == 0:
                    continue
                df.to_parquet(final, index=False)
                rows, tmax = len(df), int(df["tick"].max())
            else:
                os.replace(res["tmp_path"], final)
            last_tick_seen = tmax
            n_parts += 1
            print(f"[extract] part {n_parts}: ticks {res['start']}..{res['stop'] - 1} "
                  f"rows={rows}", flush=True)
        return n_parts, tick0_seen, last_tick_seen
    finally:
        shutil.rmtree(tmpdir, ignore_errors=True)


def extract(demo_path: str, out_dir: str, chunk_ticks: int = 32768,
            max_ticks: int | None = None, workers: int = 1) -> None:
    import demoparser2

    if chunk_ticks <= 0:
        # an empty tick range would make demoparser2 return the whole demo
        raise ValueError(f"chunk_ticks must be positive, got {chunk_ticks}")
    if workers < 1:
        raise ValueError(f"workers must be >= 1, got {workers}")

    os.makedirs(out_dir, exist_ok=True)
    parser = demoparser2.DemoParser(demo_path)
    header = parser.parse_header()
    print(f"[extract] {demo_path}", flush=True)
    print(f"[extract] header: map={header.get('map_name')} "
          f"patch={header.get('patch_version')} server={header.get('server_name')}",
          flush=True)

    t_start = time.time()
    if workers > 1:
        n_parts, tick0_seen, last_tick_seen = _extract_parallel(
            demo_path, out_dir, chunk_ticks, max_ticks, workers, t_start)
    else:
        n_parts, tick0_seen, last_tick_seen = _extract_sequential(
            parser, demo_path, out_dir, chunk_ticks, max_ticks, t_start)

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
    ap.add_argument("--workers", type=int, default=1,
                    help="parallel chunk workers (processes); 1 = sequential. "
                         "Output parts are identical either way")
    args = ap.parse_args()
    extract(args.demo, args.out, args.chunk_ticks, args.max_ticks, args.workers)


if __name__ == "__main__":
    main()

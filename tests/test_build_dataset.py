"""src.build_dataset equivalence/regression checks (post-optimization).

Covers: the vectorized _state_features_batch is bit-identical to the
per-tick state_features_one loop in both layouts; _pid_array matches
the _player_keys mapping (humans by steamid, bots by name); load_meta
keeps first-appearance player order; _inv_flags matches the historical
str.contains grenade detection; an end-to-end synthetic build yields
only finite ctx/hist samples consistent with act; missing usercmd
columns produce a clean ValueError instead of a pyarrow crash.
"""
import numpy as np
import pandas as pd
import pytest

import src.build_dataset as bd
from src.common import GRENADE_KEYWORDS


def test_state_batch_matches_loop():
    rng = np.random.default_rng(0)
    B, P = 64, 10
    a = rng.normal(size=(B, P, bd.S_NF)).astype(np.float32)
    a[:, :, bd.S_ALIVE] = (rng.random((B, P)) > 0.3).astype(np.float32)
    a[:, :, bd.S_TEAM] = rng.choice([2, 3], size=(B, P)).astype(np.float32)
    a[:, :, bd.S_WEAPON] = rng.integers(0, 8, size=(B, P)).astype(np.float32)
    a[:, :, bd.S_HE:bd.S_DECOY + 1] = (
        rng.random((B, P, 5)) > 0.7).astype(np.float32)
    a[0, :, bd.S_ALIVE] = 0          # nobody alive
    a[1, 1:, bd.S_ALIVE] = 0         # single alive player
    for layout in ("fixed", "legacy"):
        batch = bd._state_features_batch(a, layout)
        loop = np.stack([bd.state_features_one(a[i], layout) for i in range(B)])
        assert np.array_equal(batch, loop), layout


def test_pid_array_matches_player_keys():
    players = {111: 0, 222: 1, ("bot", "BotA"): 2, ("bot", "BotB"): 3, 333: 4}
    df = pd.DataFrame({
        "steamid": [111, 0, 222, 0, 333, 0, 111, 0],
        "name": ["a", "BotB", "b", "BotA", "c", "BotA", "a", "BotB"],
    })
    expect = np.array([players[k] for k in bd._player_keys(df)])
    assert np.array_equal(bd._pid_array(df, players), expect)


def test_load_meta_first_appearance_order(tmp_path):
    parts = [
        pd.DataFrame({"tick": [5, 5, 6], "steamid": [222, 0, 111],
                      "name": ["b", "BotA", "a"]}),
        pd.DataFrame({"tick": [9, 9, 10], "steamid": [0, 333, 222],
                      "name": ["BotB", "c", "b"]}),
    ]
    for i, p in enumerate(parts):
        p.to_parquet(tmp_path / f"part-{i:04d}.parquet", index=False)
    players, tmax = bd.load_meta(str(tmp_path))
    naive = {}
    for p in parts:
        for k in bd._player_keys(p):
            naive.setdefault(k, len(naive))
    assert players == naive and tmax == 10


def test_inv_flags_match_str_contains():
    pool = ["", "weapon_ak47;weapon_hegrenade", "WEAPON_FLASHBANG",
            "weapon_smokegrenade;weapon_molotov", "weapon_incgrenade",
            "weapon_decoy", "knife", None, "Smoke Grenade"]
    rng = np.random.default_rng(1)
    inv = pd.Series(rng.choice(pool, size=200))
    st = np.zeros((1, 200, bd.S_NF), dtype=np.float32)
    bd._inv_flags(inv, np.arange(200), st, np.zeros(200, int), np.arange(200))
    low = inv.fillna("").astype(str).str.lower()
    exp = np.zeros((200, 5), dtype=bool)
    for j, key in enumerate(GRENADE_KEYWORDS):
        m = pd.Series(False, index=low.index)
        for kwx in GRENADE_KEYWORDS[key]:
            m |= low.str.contains(kwx.lower(), regex=False)
        exp[:, j] = m.to_numpy()
    assert np.array_equal(st[0, :, bd.S_HE:bd.S_DECOY + 1].astype(bool), exp)


def _synthetic_raw(dirpath, n_ticks=200, drop_usercmd=False):
    """3 players (2 humans + 1 bot) x n_ticks; player 1002 dead on 100..119."""
    rows = []
    specs = [(1001, "alice", 2, 0.0), (1002, "bob", 3, 100.0), (0, "BotA", 3, 200.0)]
    for sid, name, team, xoff in specs:
        for t in range(n_ticks):
            alive = 0 if (sid == 1002 and 100 <= t < 120) else 1
            row = {
                "tick": t, "steamid": sid, "name": name,
                "X": xoff + 0.1 * t, "Y": xoff, "Z": 0.0,
                "velocity_X": 1.0, "velocity_Y": 0.0, "velocity_Z": 0.0,
                "pitch": 0.01 * (t % 7), "yaw": 0.02 * (t % 5),
                "health": 100, "armor_value": 0, "has_helmet": 0,
                "has_defuser": 0, "duck_amount": 0.0, "is_walking": 0,
                "is_airborne": 0, "is_alive": alive, "team_num": team,
                "active_weapon_name": "weapon_ak47",
                "inventory": "weapon_hegrenade" if sid == 1001 else "weapon_ak47",
                "is_scoped": 0, "flash_duration": 0.0,
                "FIRE": int(sid == 1001 and t % 50 == 0), "JUMP": 0, "DUCK": 0,
                "FORWARD": 0, "BACK": 0, "LEFT": 0, "RIGHT": 0,
                "RIGHTCLICK": 0, "RELOAD": 0, "SCOREBOARD": 0,
            }
            if not drop_usercmd:
                row.update({
                    "usercmd_viewangle_x": row["pitch"],
                    "usercmd_viewangle_y": row["yaw"],
                    "usercmd_forward_move": 0.0,
                    "usercmd_left_move": 0.0,
                })
            rows.append(row)
    df = pd.DataFrame(rows).sort_values(["tick", "steamid"], kind="stable")
    df.to_parquet(dirpath / "part-0000.parquet", index=False)


def test_build_end_to_end(tmp_path):
    _synthetic_raw(tmp_path)
    meta = bd.build(str(tmp_path), str(tmp_path / "ds"), layout="fixed")
    assert meta["n_samples"] > 0
    d = np.load(tmp_path / "ds" / "dataset.npz")
    ctx, hist, tick, pid, act = d["ctx"], d["hist"], d["tick"], d["pid"], d["act"]
    assert np.isfinite(ctx).all() and np.isfinite(hist).all()
    # hist[i] must be the act window ending at tick[i] for pid[i]
    for i in range(len(ctx)):
        t, p = int(tick[i]), int(pid[i])
        assert np.array_equal(hist[i], act[p, t - 7:t + 1])
    players = bd.load_meta(str(tmp_path))[0]
    bob = players[1002]
    bob_ticks = tick[pid == bob]
    assert not ((bob_ticks >= 100) & (bob_ticks <= 126)).any()  # dead + window
    assert (bob_ticks > 126).any()                              # alive again later
    # fixed layout: has_he at col 26; alice carries weapon_hegrenade
    alice = players[1001]
    assert (ctx[pid == alice][:, 26] == 1).all()
    # enemy dist (col 31+3) populated for alice (two enemies exist)
    assert (ctx[pid == alice][:, 34] > 0).all()
    # everyone holds an AK-47: wpn_rifle one-hot (col 18+1) set everywhere
    assert (ctx[:, 19] == 1).all()

    # legacy layout: grenade flags shifted to cols 23..27 (has_he at 23)
    bd.build(str(tmp_path), str(tmp_path / "ds_leg"), layout="legacy")
    dl = np.load(tmp_path / "ds_leg" / "dataset.npz")
    assert (dl["ctx"][dl["pid"] == alice][:, 23] == 1).all()


def test_build_missing_usercmd_clean_error(tmp_path):
    _synthetic_raw(tmp_path, drop_usercmd=True)
    with pytest.raises(ValueError, match="no valid samples"):
        bd.build(str(tmp_path), str(tmp_path / "ds"))

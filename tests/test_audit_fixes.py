"""Regression tests for the correctness audit (docs/AUDIT_RU.md).

Pins the three historical feature bugs, the corrected semantics, the
Normalizer train-only statistics, bot (steamid=0) handling, and the
plugin feature builder parity with src/build_dataset in both layouts.
"""
import os
import sys

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "plugin"))

from src import build_dataset as bd
from src.common import state_feature_names, weapon_cat
from src.train import Normalizer, gather_targets, train_action_rows
import features as F

NAMES = state_feature_names()


def _compact(rows):
    """rows: list of dicts -> [P, S_NF] compact state + plugin snapshots."""
    P = len(rows)
    a = np.full((P, bd.S_NF), np.nan, dtype=np.float32)
    snaps = []
    for i, r in enumerate(rows):
        a[i, bd.S_X] = r["pos"][0]; a[i, bd.S_Y] = r["pos"][1]
        a[i, bd.S_Z] = r["pos"][2]
        a[i, bd.S_VX] = r["vel"][0]; a[i, bd.S_VY] = r["vel"][1]
        a[i, bd.S_VZ] = r["vel"][2]
        a[i, bd.S_VX_ANG] = r["ang"][0]; a[i, bd.S_VY_ANG] = r["ang"][1]
        a[i, bd.S_HEALTH] = r["health"]; a[i, bd.S_ARMOR] = r["armor"]
        a[i, bd.S_HELMET] = r["helmet"]; a[i, bd.S_DEFUSER] = r["defuser"]
        a[i, bd.S_DUCK] = r["duck"]; a[i, bd.S_WALK] = r["walking"]
        a[i, bd.S_AIR] = r["airborne"]; a[i, bd.S_ALIVE] = r["alive"]
        a[i, bd.S_TEAM] = r["team"]; a[i, bd.S_SCOPED] = r["scoped"]
        a[i, bd.S_WEAPON] = r["weapon_cat"]
        a[i, bd.S_HE:bd.S_HE + 5] = r["grenades"]
        snaps.append(dict(r, slot=i, fwd=1.0, left=0.0, buttons=8))
    return a, snaps


def _scene():
    base = {"vel": (0.0, 0.0, 0.0), "health": 100.0, "armor": 50.0,
            "helmet": True, "defuser": False, "duck": 0.0, "walking": False,
            "airborne": False, "scoped": False, "weapon_cat": 1,
            "grenades": [1, 0, 1, 0, 0], "alive": 1}
    rows = [
        dict(base, pos=(0, 0, 0), ang=(0, 0), team=2),          # subject
        dict(base, pos=(100, 0, 0), ang=(0, 90), team=3),       # enemy ahead
        dict(base, pos=(0, 100, 0), ang=(0, 0), team=2),        # teammate
    ]
    return rows


def test_fixed_layout_enemy_ahead():
    a, _ = _compact(_scene())
    out = bd.state_features_one(a, "fixed")
    assert out[0, NAMES.index("e0_dx")] == pytest.approx(100.0)
    assert out[0, NAMES.index("e0_brg_cos")] == pytest.approx(1.0)
    assert out[0, NAMES.index("e0_in_fov")] == pytest.approx(1.0)
    assert out[0, NAMES.index("has_he")] == 1.0
    assert out[0, NAMES.index("has_smoke")] == 1.0
    assert out[0, NAMES.index("wpn_rifle")] == 1.0


def test_legacy_layout_reproduces_historical_bugs():
    a, _ = _compact(_scene())
    out = bd.state_features_one(a, "legacy")
    # enemy straight ahead reads backwards in the legacy layout.
    # Pin exact legacy cells (names are shifted by 3 from index 23):
    # 28=-dx (named has_smoke), 31=dist (named e0_dx), 34=enemy health
    # (named e0_dist), 36=team (named e0_brg_cos), 37=in_fov (named e0_health)
    assert out[0, 28] == pytest.approx(-100.0)
    assert out[0, 34] == pytest.approx(100.0)
    assert out[0, 31] == pytest.approx(100.0)
    assert out[0, 37] == pytest.approx(0.0)
    assert out[0, 23] == pytest.approx(1.0)         # wpn_knife slot holds has_he
    assert np.all(out[0, 88:91] == 0.0)             # never written in legacy


def test_plugin_features_match_training_both_layouts():
    rng = np.random.default_rng(7)
    rows = []
    for i in range(10):
        rows.append({
            "pos": tuple(rng.uniform(-2000, 3000, 3)),
            "vel": tuple(rng.uniform(-300, 300, 3)),
            "ang": (float(rng.uniform(-30, 30)), float(rng.uniform(-180, 180))),
            "health": float(rng.uniform(1, 100)), "armor": 50.0,
            "helmet": True, "defuser": False, "duck": 0.1, "walking": False,
            "airborne": False, "scoped": False, "alive": 1,
            "team": 2 if i < 5 else 3, "weapon_cat": int(rng.integers(0, 8)),
            "grenades": [int(v) for v in (rng.random(5) < 0.4)],
        })
    rows[3]["alive"] = 0
    a, snaps = _compact(rows)
    for layout in ("legacy", "fixed"):
        ref = bd.state_features_one(a, layout)
        got = F.build_ctx(snaps, layout)
        assert np.abs(ref - got).max() < 1e-4, layout


def test_history_tracker_alignment():
    def snap(yaw):
        return {"slot": 0, "alive": True, "team": 2, "weapon_cat": 1,
                "helmet": True, "defuser": False, "walking": False,
                "airborne": False, "scoped": False, "grenades": [0] * 5,
                "pos": (0, 0, 0), "vel": (0, 0, 0), "ang": (0.0, yaw),
                "health": 100.0, "armor": 100.0, "duck": 0.0,
                "fwd": 1.0, "left": 0.0, "buttons": F.IN_FORWARD}
    tr = F.HistoryTracker("legacy")
    ready = {}
    for t in range(10):
        ready = tr.feed(t, [snap(float(t))])
    ctx_tick, hist = ready[0]
    assert ctx_tick == 8            # feed at t=9 completes act[8], ctx at 8
    assert np.allclose(hist[:, 1], 1.0)
    tr = F.HistoryTracker("fixed")
    for t in range(10):
        ready = tr.feed(t, [snap(float(t))])
    ctx_tick, hist = ready[0]
    assert ctx_tick == 9
    assert np.allclose(hist[:, 1], 1.0)


def test_gather_targets_edges():
    act = np.arange(2 * 10 * 15, dtype=np.float32).reshape(2, 10, 15)
    y = gather_targets(act, np.array([0, 1]), np.array([3, 8]), horizon=3)
    assert y[0, :, 0].tolist() == [60.0, 75.0, 90.0]
    assert y[1, 0, 0] == 285.0 and np.isnan(y[1, 1:, 0]).all()


def test_normalizer_uses_only_given_rows():
    rng = np.random.default_rng(0)
    ctx = rng.standard_normal((50, 91)).astype(np.float32)
    rows = rng.standard_normal((200, 15)).astype(np.float32)
    rows[:, 4:] = (rng.random((200, 11)) < 0.3)
    n = Normalizer(ctx, rows)
    assert np.allclose(n.act_mean, rows.mean(0), atol=1e-6)
    # train_action_rows must not touch act rows outside the train samples:
    # ticks 20+ are poisoned with 1000; train targets are ticks 11..15 (0)
    act = np.zeros((1, 30, 15), dtype=np.float32)
    act[:, 20:, :] = 1000.0
    hist = np.zeros((4, 8, 15), dtype=np.float32)
    pid = np.zeros(4, dtype=np.int8)
    tick = np.array([10, 11, 12, 13], dtype=np.int32)
    got = train_action_rows(hist, act, pid, tick, horizon=2)
    assert got.max() == 0.0 and len(got) == 4 * 8 + 4 * 2


def test_weapon_cat_knives():
    assert weapon_cat("knife_m9_bayonet") == "knife"
    assert weapon_cat("weapon_knife_karambit") == "knife"
    assert weapon_cat("weapon_ak47") == "rifle"
    assert weapon_cat("AK47") == "rifle"
    assert weapon_cat("awp") == "awp"
    assert weapon_cat("taser") == "other"


def _write_raw(tmp_path, ticks=64):
    rng = np.random.default_rng(3)
    rows = []
    players = [(111, "alice", 2), (222, "bob", 3),
               (0, "BotA", 2), (0, "BotB", 3)]  # two bots share steamid 0
    for t in range(ticks):
        for sid, name, team in players:
            r = {"tick": t, "steamid": sid, "name": name,
                 "X": float(t), "Y": 0.0, "Z": 0.0,
                 "velocity_X": 0.0, "velocity_Y": 0.0, "velocity_Z": 0.0,
                 "pitch": 0.0, "yaw": float(t),
                 "health": 100, "armor_value": 0, "has_helmet": 0,
                 "has_defuser": 0, "duck_amount": 0.0, "is_walking": 0,
                 "is_airborne": 0, "is_alive": 1, "team_num": team,
                 "active_weapon_name": "ak47", "inventory": "AK47",
                 "is_scoped": 0,
                 "usercmd_viewangle_x": 0.0,
                 "usercmd_viewangle_y": float(2 * t),
                 "usercmd_forward_move": 1.0, "usercmd_left_move": 0.0}
            for b in ["FIRE", "JUMP", "DUCK", "FORWARD", "BACK", "LEFT",
                      "RIGHT", "RIGHTCLICK", "RELOAD", "SCOREBOARD"]:
                r[b] = 1 if b == "FORWARD" else 0
            rows.append(r)
    raw = tmp_path / "raw"
    raw.mkdir()
    pd.DataFrame(rows).to_parquet(raw / "part-0000.parquet", index=False)
    return str(raw), players


@pytest.mark.parametrize("layout", ["fixed", "legacy"])
def test_build_dataset_deltas_and_bots(tmp_path, layout):
    raw, players = _write_raw(tmp_path)
    out = str(tmp_path / f"ds_{layout}")
    meta = bd.build(raw, out, stride=6, layout=layout)
    assert meta["layout"] == layout
    assert len(meta["players"]) == 4  # bots not collapsed despite steamid 0
    d = np.load(os.path.join(out, "dataset.npz"))
    act = d["act"]
    assert act.shape[0] == 4
    if layout == "fixed":
        assert np.isnan(act[0, 0, 1])
        assert act[0, 5, 1] == pytest.approx(2.0)   # yaw[5]-yaw[4]
    else:
        assert act[0, 5, 1] == pytest.approx(2.0)   # yaw[6]-yaw[5]
        assert np.isnan(act[0, -1, 1])
    assert len(d["ctx"]) > 0

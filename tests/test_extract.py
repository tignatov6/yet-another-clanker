"""src.extract loop behaviour with a fake demoparser2.

Covers: no tick-only probe parse (demoparser2 re-reads the demo on every
call), chunked parts written in tick order, inventory sampled every 64
ticks and forward-filled per player (grenade appears after the tick-128
sample), clean termination at end of demo.
"""
import sys
import types

import pandas as pd
import pytest


class _FakeParser:
    def __init__(self, path):
        self.path = path
        self.calls = []

    def parse_header(self):
        return {"map_name": "de_mirage", "patch_version": "1", "server_name": "test"}

    def parse_ticks(self, wanted_props, ticks=None, **kw):
        self.calls.append(list(wanted_props))
        tick_list = list(ticks) if ticks is not None else list(range(256))
        rows = []
        for t in tick_list:
            if t >= 256:
                continue
            for sid in (1, 2):
                row = {"tick": t, "steamid": sid, "name": f"p{sid}",
                       "X": float(t), "active_weapon_name": "ak47"}
                if "inventory" in wanted_props:
                    row["inventory"] = ["weapon_hegrenade"] if t >= 100 else ["ak47"]
                rows.append(row)
        return pd.DataFrame(rows)


@pytest.fixture
def fake_demoparser2(monkeypatch):
    mod = types.ModuleType("demoparser2")
    mod.DemoParser = _FakeParser
    monkeypatch.setitem(sys.modules, "demoparser2", mod)
    return mod


def test_extract_no_probe_and_inventory_ffill(tmp_path, fake_demoparser2):
    from src.extract import extract
    from src.common import inventory_flags

    out = tmp_path / "raw"
    extract("fake.dem", str(out), chunk_ticks=128)

    parts = sorted(out.glob("*.parquet"))
    assert len(parts) == 2
    df = pd.concat([pd.read_parquet(p) for p in parts], ignore_index=True)
    assert len(df) == 256 * 2

    def has_he(tick, sid=1):
        sel = df[(df["tick"] == tick) & (df["steamid"] == sid)]
        assert len(sel) == 1
        inv = sel.iloc[0]["inventory"]
        items = eval(inv) if isinstance(inv, str) and inv.startswith("[") else []
        return inventory_flags(items)["has_he"] == 1

    assert not has_he(50)
    assert not has_he(110)   # grenade actually bought at 100; sample at 64/128 -> shows at 128
    assert has_he(150)
    assert has_he(255)


def test_extract_no_tick_only_probe(tmp_path, fake_demoparser2):
    from src.extract import extract

    created = []
    orig = fake_demoparser2.DemoParser

    class _Tracking(orig):
        def __init__(self, path):
            super().__init__(path)
            created.append(self)

    fake_demoparser2.DemoParser = _Tracking
    extract("fake.dem", str(tmp_path / "raw"), chunk_ticks=128)
    assert created, "parser was not constructed"
    assert all(calls != ["tick"] for calls in created[0].calls), created[0].calls

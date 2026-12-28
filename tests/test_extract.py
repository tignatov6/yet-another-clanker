"""src.extract loop behaviour with a fake demoparser2.

Covers: no upfront tick-only probe parse (demoparser2 re-reads the demo
on every call; the only tick-only parse allowed is the cheap
end-of-demo confirmation after the last data chunk), chunked parts
written in tick order, inventory sampled every 64 ticks and
forward-filled per player (grenade appears after the tick-128 sample),
clean termination at end of demo.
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


def test_extract_tick_only_probe_only_for_eof(tmp_path, fake_demoparser2):
    from src.extract import extract

    created = []
    all_calls = []
    orig = fake_demoparser2.DemoParser

    class _Tracking(orig):
        def __init__(self, path):
            super().__init__(path)
            created.append(self)

        def parse_ticks(self, wanted_props, ticks=None, **kw):
            all_calls.append(list(wanted_props))
            return super().parse_ticks(wanted_props, ticks=ticks, **kw)

    fake_demoparser2.DemoParser = _Tracking
    extract("fake.dem", str(tmp_path / "raw"), chunk_ticks=128)
    assert created, "parser was not constructed"
    tick_only = [i for i, c in enumerate(all_calls) if c == ["tick"]]
    # exactly one tick-only parse across all parser instances: the
    # end-of-demo confirmation, issued last (after the first empty chunk
    # [256, 384) past the 256-tick demo)
    assert tick_only == [len(all_calls) - 1], all_calls


def _concat(out_dir):
    parts = sorted(out_dir.glob("*.parquet"))
    return pd.concat([pd.read_parquet(p) for p in parts], ignore_index=True)


def test_extract_parallel_matches_sequential(tmp_path, fake_demoparser2):
    from src.extract import extract

    extract("fake.dem", str(tmp_path / "seq"), chunk_ticks=128)
    extract("fake.dem", str(tmp_path / "par"), chunk_ticks=128, workers=2)
    pd.testing.assert_frame_equal(_concat(tmp_path / "seq"),
                                  _concat(tmp_path / "par"))


class _GapParser:
    """384 ticks with a one-chunk data gap on [128, 256); data resumes."""

    def __init__(self, path):
        self.path = path

    def parse_header(self):
        return {"map_name": "de_mirage", "patch_version": "1", "server_name": "test"}

    def parse_ticks(self, wanted_props, ticks=None, **kw):
        tick_list = list(ticks) if ticks is not None else list(range(384))
        rows = []
        for t in tick_list:
            if t >= 384 or 128 <= t < 256:
                continue
            for sid in (1, 2):
                row = {"tick": t, "steamid": sid, "name": f"p{sid}",
                       "X": float(t), "active_weapon_name": "ak47"}
                if "inventory" in wanted_props:
                    row["inventory"] = (["weapon_hegrenade"] if t >= 300
                                        else ["ak47"])
                rows.append(row)
        return pd.DataFrame(rows)


@pytest.fixture
def gap_demoparser2(monkeypatch):
    mod = types.ModuleType("demoparser2")
    mod.DemoParser = _GapParser
    monkeypatch.setitem(sys.modules, "demoparser2", mod)
    return mod


def test_extract_parallel_gap_and_max_ticks(tmp_path, gap_demoparser2):
    from src.extract import extract

    extract("fake.dem", str(tmp_path / "seq"), chunk_ticks=128)
    extract("fake.dem", str(tmp_path / "par"), chunk_ticks=128, workers=2)
    a, b = _concat(tmp_path / "seq"), _concat(tmp_path / "par")
    pd.testing.assert_frame_equal(a, b)
    assert sorted(a["tick"].unique().tolist()) == (
        list(range(0, 128)) + list(range(256, 384)))

    extract("fake.dem", str(tmp_path / "seq_m"), chunk_ticks=128, max_ticks=200)
    extract("fake.dem", str(tmp_path / "par_m"), chunk_ticks=128,
            max_ticks=200, workers=2)
    a, b = _concat(tmp_path / "seq_m"), _concat(tmp_path / "par_m")
    pd.testing.assert_frame_equal(a, b)
    assert a["tick"].max() == 127  # chunk [128, 256) is a gap; hard_stop=200

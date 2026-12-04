"""engine_api._mp_names -- the web header's "(279) Thule" label lookup must never hold a fit up.

Offline: fetch_designation_info is replaced, so no MPC call is made."""
import threading
import time

import pytest

import pyroorb.mpc_orbit as mpc_orbit
from pyroorb.web import engine_api

THULE = {"number": "279", "name": "Thule",
         "aliases": {"1927 EC", "1954 FF", "279", "A888 UA", "A920 GA"}}
EROS = {"number": "433", "name": "Eros", "aliases": {"433", "1898 DQ"}}


@pytest.fixture
def asked(monkeypatch, tmp_path):
    """Record every designation sent to the MPC; answer from `table` after `delay[d]` s."""
    log, table, delay, lock = [], {}, {}, threading.Lock()

    def fake(desig, cache=None, timeout=60):
        with lock:
            log.append(desig)
        time.sleep(delay.get(desig, 0))
        if table.get(desig) == "raise":
            raise OSError("network")
        return table.get(desig)

    monkeypatch.setattr(mpc_orbit, "fetch_designation_info", fake)
    monkeypatch.setattr(engine_api.datadirs, "cache_dir", lambda: tmp_path)
    return log, table, delay


def test_trksubs_and_paste_placeholder_are_never_asked(asked):
    log, _, _ = asked
    trksubs = ["C9966A2", "C9AYAG2", "P10AHbY", "P11Zu1B", "P21Fdt6"]   # ITF-to-ITF link 25164
    assert engine_api._mp_names(trksubs + [engine_api.PASTE_PLACEHOLDER]) == []
    assert log == []


def test_aliases_collapse_and_order_is_first_seen(asked):
    log, table, _ = asked
    table.update({d: THULE for d in THULE["aliases"]})
    table.update({"1898 DQ": EROS})
    out = engine_api._mp_names(["1927 EC", "1954 FF", "P10AHbY", "1898 DQ", "279"])
    assert [o["label"] for o in out] == ["(279) Thule", "(433) Eros"]
    assert "P10AHbY" not in log


def test_slow_lookup_is_dropped_at_the_budget(asked):
    log, table, delay = asked
    table.update({"1927 EC": THULE, "1898 DQ": EROS})
    delay["1898 DQ"] = 2.0                           # MPC taking its 5-7 s
    t = time.time()
    out = engine_api._mp_names(["1927 EC", "1898 DQ"], budget=0.5)
    assert time.time() - t < 1.5
    assert [o["label"] for o in out] == ["(279) Thule"]
    assert sorted(log) == ["1898 DQ", "1927 EC"]


def test_failed_or_unknown_lookup_is_omitted(asked):
    _, table, _ = asked
    table.update({"2014 AA": "raise", "1927 EC": THULE})
    assert [o["label"] for o in engine_api._mp_names(["2014 AA", "2023 ZZ9", "1927 EC"])] \
        == ["(279) Thule"]

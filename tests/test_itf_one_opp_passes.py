"""The two later ways through the ITF opposition profile for a ONE-opposition
linkage: enough calendar nights (``ItfConfig.one_opp_clear_nights``), and, only
after the span and night clauses refuse, the chimera rule
(``search.one_opp_chimera_pass``).  A chimera check that cannot run or cannot
score the linkage never clears it."""
from types import SimpleNamespace

import pytest

from pyroorb.itf import linkscore, srsearch
from pyroorb.itf import search as S
from pyroorb.itf.config import ItfConfig
from pyroorb.itf.opp_profile import OppProfile


def _line(date, ra_s):
    return (f"     PR00001  C{date} 10 00 {ra_s:05.2f} +10 00 00.0"
            f"          20.0 G      F51")


def _arc(days):
    """Three observations a night, 20 min apart, on each UT day of 2026 November."""
    out = []
    for i, d in enumerate(days):
        for k in range(3):
            out.append(_line(f"2026 11 {d:02d}.{40000 + 1400 * k:06d}", 10 + i + k / 10))
    return "\n".join(out) + "\n"


_TRIAL = lambda arc: SimpleNamespace(q=2.4, e=0.2, arclength_days=arc)


def _gate(cfg, combined, arc):
    return S.opp_profile_gate(cfg, combined, _TRIAL(arc), pub_arclength_days=6.0,
                              pub_ids=set())


def test_five_nights_in_one_opposition_pass_whatever_the_spans():
    cfg = ItfConfig()
    # 5 nights in 3 spans (1-2, 15-16, 28) over 27 d: the span clauses refuse it
    five = _arc([1, 2, 15, 16, 28])
    _p, spans, ok = _gate(cfg, five, 27.0)
    assert spans == 3 and ok
    four = _arc([1, 2, 15, 28])
    _p, spans, ok = _gate(cfg, four, 27.0)
    assert spans == 3 and not ok
    cfg.one_opp_clear_nights = 6
    assert not _gate(cfg, five, 27.0)[2]


@pytest.fixture
def scorer(monkeypatch):
    """Install one stub link scorer whose answer the test sets."""
    box = {"answer": None}

    def stub(text, obscodes):
        a = box["answer"]
        if isinstance(a, Exception):
            raise a
        return a
    linkscore.set_for_tests([stub])
    yield box
    linkscore.set_for_tests(None)


def test_chimera_pass_needs_a_clean_verdict(scorer):
    cfg = ItfConfig()
    four = _arc([1, 2, 15, 28])
    scorer["answer"] = None                        # scored, no objection
    assert S.one_opp_chimera_pass(cfg, four, four, {}) == (True, "")
    scorer["answer"] = "the mislinkage model scores this linkage 0.40"
    ok, why = S.one_opp_chimera_pass(cfg, four, four, {})
    assert not ok and "0.40" in why
    scorer["answer"] = linkscore.NO_VERDICT         # silence is not a verdict
    ok, why = S.one_opp_chimera_pass(cfg, four, four, {})
    assert not ok and "could score" in why
    scorer["answer"] = RuntimeError("boom")         # a check that cannot run
    assert not S.one_opp_chimera_pass(cfg, four, four, {})[0]
    scorer["answer"] = None
    cfg.one_opp_chimera_pass = False
    assert not S.one_opp_chimera_pass(cfg, four, four, {})[0]


def test_chimera_pass_at_three_nights_needs_the_guard_too(scorer, monkeypatch):
    cfg = ItfConfig()
    three = _arc([1, 15, 28])
    scorer["answer"] = None
    monkeypatch.setattr(srsearch, "chimera_guard", lambda *a, **k: (False, "misses"))
    ok, why = S.one_opp_chimera_pass(cfg, three, three, {})
    assert not ok and "guard" in why
    monkeypatch.setattr(srsearch, "chimera_guard", lambda *a, **k: (True, None))
    assert S.one_opp_chimera_pass(cfg, three, three, {})[0]
    two = _arc([1, 28])
    assert not S.one_opp_chimera_pass(cfg, two, two, {})[0]


def test_the_web_rejudge_asks_the_same_chimera_pass(scorer):
    cfg = ItfConfig()
    four = _arc([1, 2, 15, 28])
    kw = dict(pub_arclength_days=6.0, pub_ids=set(), initial_opp_profile=OppProfile(1, 0))
    scorer["answer"] = None
    assert not S.opp_profile_acceptable(cfg, four, _TRIAL(27.0), **kw)[0]   # no station table
    assert S.opp_profile_acceptable(cfg, four, _TRIAL(27.0), obscodes={}, **kw)[0]
    scorer["answer"] = "objects"
    assert not S.opp_profile_acceptable(cfg, four, _TRIAL(27.0), obscodes={}, **kw)[0]

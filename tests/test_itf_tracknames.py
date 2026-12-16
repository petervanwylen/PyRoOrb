"""A submitted tracklet carries its database name, or the document says it does not and no
automatic sender takes it (itf.tracknames)."""
import copy
import json
import pickle
from types import SimpleNamespace

import pytest

from pyroorb.itf import tracknames as T
from pyroorb.itf.config import ItfConfig
from pyroorb.itf.linkage import (build_linkage, collect_ids, link_draft, ordered_links,
                                 signed_document, submit_linkage)
from pyroorb.itf.obs80_fields import obs_unique_id


def _line(ident, date, stn="F51", ra="10 00 00.00", ref="     ", note="C"):
    num, prov = ("     ", ident) if len(ident) > 5 else (ident, "")
    s = f"{num}{prov:<7}  {note}{date:<17}{ra:<12}{'+10 00 00.0':<12}"
    return (s.ljust(72) + ref + stn).ljust(80)


ITF = [_line("M31384", "2020 03 04.40000"), _line("M31384", "2020 03 04.42000")]
DES = _line("K23R67C", "2023 09 12.12345", "703")
BLOB = "\n".join(ITF + [DES])
MPC_KEYS = {"designations", "trksubs", "identification_type", "orbit"}
SIGNED = dict(submit=True, submit_name="J. Smith", submit_email="js@example.org")


def _build(blob=BLOB, **kw):
    kw.setdefault("primary_desigs", ["2023 RC67"])
    kw.setdefault("lookup", lambda lines: {})
    return build_linkage(blob, ItfConfig(**SIGNED), **kw)


def _keys(doc):
    return {k for link in doc["links"].values() for k in link}


def _names(doc):
    return [t[0] for t in doc["links"]["link_0"]["trksubs"]]


def test_the_database_names_what_the_caller_did_not():
    asked = []
    doc, err = _build(lookup=lambda lines: asked.extend(lines) or {
        obs_unique_id(ln): "MB31384" for ln in lines})
    assert err is None and _names(doc) == ["MB31384"] and T.unnamed(doc) == []
    assert asked == ITF                                   # never the designated line


def test_names_already_known_ask_nothing():
    def never(lines):
        raise AssertionError("looked up")
    known = {obs_unique_id(ln): "MB31384" for ln in ITF}
    assert _names(_build(trksubs=known, lookup=never)[0]) == ["MB31384"]
    fit = SimpleNamespace(_obs=[{"obs80_line": ln, "trksub": "MB31384"} for ln in ITF])
    assert T.name_tracklets(BLOB, fit=fit, lookup=never) == (known, [])


def test_an_unnamed_tracklet_is_never_sent_until_a_person_accepts_it(monkeypatch):
    import requests
    posted = []
    monkeypatch.setattr(requests, "get", lambda url, json=None, **k: posted.append(json) or
                        SimpleNamespace(status_code=500, reason="stop", text="",
                                        json=lambda: {}))
    doc, err = _build()
    assert err is None and _names(doc) == ["M31384"] and T.unnamed(doc) == ["M31384"]
    shown = []
    assert submit_linkage(doc, ItfConfig(**SIGNED), dedup=False, log=shown.append)[0] is False
    assert json.loads(shown[0]) == doc and _keys(doc) <= MPC_KEYS      # the dry run's print
    for verbatim in (False, True):
        sent, status, _msg = submit_linkage(doc, ItfConfig(**SIGNED), do_submit=True, dedup=False,
                                            verbatim=verbatim, log=lambda *_a: None)
        assert not sent and "database name of M31384" in status
    assert posted == []
    accepted = T.accept_printed_names(doc)
    assert T.unnamed(doc) == ["M31384"] and T.unnamed(accepted) == []    # the original keeps it
    submit_linkage(accepted, ItfConfig(**SIGNED), do_submit=True, dedup=False,
                   log=lambda *_a: None)
    assert len(posted) == 1 and _keys(posted[0]) <= MPC_KEYS


def test_the_json_never_shows_the_names_and_every_copy_keeps_them():
    """Wrapping, signing, copying and pickling a document keep the fact; JSON drops it, so a
    saved document gets it back from what was saved beside it."""
    doc, _err = _build()
    for other in (copy.deepcopy(doc), pickle.loads(pickle.dumps(doc)),
                  signed_document(doc, "A. Person", "a@example.org"),
                  link_draft(ordered_links(doc))):
        assert T.unnamed(other) == ["M31384"] and _keys(other) <= MPC_KEYS
    saved = json.loads(json.dumps(doc))
    assert saved == doc and T.unnamed(saved) == []
    assert T.unnamed(T.restore(saved, ["M31384", "OTHER"])) == ["M31384"]
    assert T.restore(None, ["M31384"]) is None


def test_a_neocp_object_keeps_its_neocp_id():
    """Its observations carry each submitter's own trkSub, which names nothing at the MPC."""
    neo = _line("P22abcd", "2020 03 04.50000", ref="NEOCP")
    names = {obs_unique_id(neo): "X90166", **{obs_unique_id(ln): "MB31384" for ln in ITF}}
    doc, _err = _build("\n".join(ITF + [neo]), primary_desigs=["P22abcd"], trksubs=names)
    assert sorted(_names(doc)) == ["MB31384", "P22abcd"] and T.unnamed(doc) == []
    fit = SimpleNamespace(_obs=[{"obs80_line": neo, "trksub": "X90166", "neocp": True}])
    assert T.fit_trksubs(fit) == {}


def test_a_satellite_second_line_is_no_tracklet():
    obs = [_line("M31384", f"2020 03 {d}.40000", "C51", note="S") for d in ("04", "09")]
    second = [ln[:14] + "s" + ln[15:32] + "1 - 1234.5678 + 1234.5678 - 1234.5678".ljust(45) + "C51"
              for ln in obs]
    assert all(len(ln) == 80 for ln in second)
    blob = "\n".join(v for pair in zip(obs, second) for v in pair)
    names = {obs_unique_id(ln): "MB31384" for ln in obs}
    assert [t[0] for t in collect_ids(blob, names)[1]] == ["MB31384", "MB31384"]
    assert T.name_tracklets(blob, names, lookup=lambda lines: {}) == (names, [])


@pytest.fixture
def cold(monkeypatch):
    monkeypatch.undo()                                    # the real lookup, offline
    T._CACHE.clear()
    T._DOWN_UNTIL = 0.0
    yield
    T._CACHE.clear()
    T._DOWN_UNTIL = 0.0


def test_the_lookup_remembers_answers_and_waits_after_a_failure(cold):
    calls = []

    def query(lines):
        calls.append(len(lines))
        return {obs_unique_id(ITF[0]): "MB31384"}
    want = {obs_unique_id(ITF[0]): "MB31384"}
    assert T.lookup_trksubs(ITF, query) == want == T.lookup_trksubs(ITF, query)
    assert calls == [2]                                   # the one not found waits too

    def down(lines):
        calls.append("down")
        raise OSError("no database")
    other = [_line("ZZ00001", "2021 01 01.10000")]
    assert T.lookup_trksubs(other, down) == {} == T.lookup_trksubs(other, down)
    assert calls == [2, "down"]


def test_a_row_is_matched_by_place_as_well_as_time():
    assert T._same_place(ITF[0], *T._position(ITF[0]))
    assert not T._same_place(_line("X", "2020 03 04.40000", ra="10 00 01.00"),
                             *T._position(ITF[0]))
    assert T._position(ITF[0][:44] + "-00 30 00.0 " + ITF[0][56:]) == (150.0, -0.5)

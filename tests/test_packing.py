"""The central designation converter: packing.pack_any / unpack_any / is_packed take every
form the project meets, both ways, and the older entry points are wrappers over them."""
import pytest

from pyroorb import packing
from pyroorb.obs80 import pack_designation
from pyroorb.obs_sources import ensure_unpacked

# (readable, packed) -- every family, both directions
PAIRS = [
    ("433", "00433"),
    ("134340", "D4340"),
    ("620000", "~0000"),
    ("631631", "~031b"),                 # the idqueue refused this one (2026-11-28)
    ("15396335", "~zzzz"),
    ("2016 UA210", "K16UL0A"),
    ("2015 AT53", "K15A53T"),
    ("2025 OA694", "_PO00Tq"),           # extended provisional
    ("2040 P-L", "PLS2040"),
    ("3138 T-1", "T1S3138"),
    ("73P", "0073P"),
    ("73P-C", "0073Pc"),
    ("1I", "0001I"),
    ("C/2023 A3", "CK23A030"),
    ("C/2023 A3-B", "CK23A03b"),         # the fragment keeps its slot
    ("S/2021 J 7", "SK21J070"),
    ("S/2004 S 12", "SK04S120"),
    ("Neptune 2", "N002S"),              # a numbered natural satellite (Nereid)
    ("Saturn 109", "S109S"),
]


@pytest.mark.parametrize("readable, packed", PAIRS)
def test_every_form_round_trips(readable, packed):
    assert packing.pack_any(readable) == packed
    assert packing.pack_any(packed) == packed          # already packed: unchanged
    assert packing.unpack_any(packed) == readable
    assert packing.is_packed(packed) and not packing.is_packed(readable)


@pytest.mark.parametrize("readable, packed", PAIRS)
def test_the_old_entry_points_agree(readable, packed):
    assert pack_designation(readable) == packed
    assert ensure_unpacked(packed) == readable
    assert ensure_unpacked(readable) == readable


def test_asteroid_form_comet_packs_bare():
    """'P/2023 JN16' is filed under the bare asteroid packing; the type travels apart."""
    assert packing.pack_any("P/2023 JN16") == "K23J16N"


@pytest.mark.parametrize("s", ["", "A3", "J053207", "P10R1G5", "foo bar", "~03", "K16UL0"])
def test_what_is_not_a_designation(s):
    """Trksubs and lookalikes are never read as designations (unpack_any None), and the
    old wrappers hand them back unchanged."""
    assert packing.unpack_any(s) is None and not packing.is_packed(s)
    assert ensure_unpacked(s) == s.strip()


@pytest.mark.parametrize("s", ["1000P", "2024C", "1234A", "9999X", "1000P-B"])
def test_a_four_digit_number_and_a_comet_letter_is_its_own_packed_form(s):
    """'1000P' reads back as itself, so asking how its readable form packs asked the same
    question again: pack_any never returned (RecursionError) for a numbered comet from 1000
    on, and for any trksub of that shape -- the ADES reader packs every record's id."""
    packed = packing.pack_any(s)
    assert packed == pack_designation(s) and packing.is_packed(packed)
    assert packing.pack_any(packed) == packed
    assert ensure_unpacked(packed) == s


@pytest.mark.parametrize("old, packed", [("A910 TF", "J10T00F"), ("A888 UA", "I88U00A"),
                                         ("A904 OA", "J04O00A"), ("A920 GA", "J20G00A")])
def test_old_style_provisional_packs_as_its_year(old, packed):
    """'A910 TF' is the MPC's spelling of 1910 TF: left unpacked it reached an OBS80
    line as written, and columns 6-12 read as a trksub beside the number."""
    from pyroorb import obs80
    from pyroorb.itf.linkage import line_designation
    assert packing.pack(old) == packing.pack_any(old) == obs80.pack_designation(old) == packed
    line = "00706" + old.ljust(7) + " 0C2026 05 15.88672313 25 38.570-30 39 07.92         15.34oV     M22"
    assert line_designation(line) == packed            # a line already written unpacked
    assert line_designation("00706" + packed + line[12:]) == packed

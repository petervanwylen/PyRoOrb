"""Objects whose non-gravitational model is fixed in advance, instead of discovered.

Automatic discovery (``ngdiscover.discover_nongrav`` / ``discover_comet_nongrav``) keeps the
simplest model the observations justify. For a few objects the right force is known better than
one fit's information criterion can tell, and it may be none at all (:data:`GRAVITY`). They are
listed here by hand, and nothing adds to the list automatically.

A listed object is fitted with its model wherever discovery would have run (the Python API, the
command line and the web page): the model is applied, then radar and the final re-judging of
rejected observations follow as for a discovered one. No step swaps it for another model or for
gravity. It does not apply when the caller asks for gravity only, names a model, or requests the
object together with a different one: a proposed identification must not be helped by a force
assumed for one half of it.

To add an object, append a :class:`FixedModel` to :data:`FIXED_MODELS`, with every designation it
is known by (its number too, once it has one), a model of ``nongrav.MODELS`` or :data:`GRAVITY`,
and the reason.
"""
from typing import NamedTuple

from pyroorb.packing import pack_any


GRAVITY = "gravity"  # no non-gravitational model, and none is looked for


class FixedModel(NamedTuple):
    names: tuple     # every designation of the one object, readable or packed
    model: str       # a key of nongrav.MODELS, or GRAVITY
    reason: str      # shown to the user beside the fit


FIXED_MODELS = (
    FixedModel(("2016 GW221",), "comet3",
               "reported as a dark comet with a significant out-of-plane acceleration "
               "(Seligman et al. 2024, PNAS 121, e2406424121)"),
    # Fitted freely, A2 comes out at 3.7 sigma and 1.2 times the largest a body of its brightness
    # should have. The diurnal Yarkovsky drift goes as the cosine of the obliquity, here under 0.02,
    # and the gain is in the old astrometry: 14 in chi2 over 1893-2026, 2.6 since 1950.
    FixedModel(("433", "1898 DQ", "A898 PA", "1956 PC"), GRAVITY,
               "its spin axis lies almost in its orbital plane (obliquity about 89 degrees), which "
               "leaves almost no Yarkovsky drift"),
)


def _key(designation):
    s = str(designation or "").strip()
    return pack_any(s) or s


def lookup(designations):
    """The :class:`FixedModel` of the one object all ``designations`` name, else None."""
    keys = {_key(d) for d in designations or () if d}
    if not keys:
        return None
    for entry in FIXED_MODELS:
        if keys <= {_key(n) for n in entry.names}:
            return entry
    return None

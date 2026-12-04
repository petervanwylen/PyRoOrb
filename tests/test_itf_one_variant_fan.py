"""Offline test of the collapsed (one-variant) LOV fan policy.

The live behaviour -- every link a collapsed fan made over 1001 campaign objects
survives except 3 extra tracklets on objects that stay LINKED -- is measured in
the lab study, not here."""
from pyroorb.itf.config import ItfConfig
from pyroorb.itf.search import SearchContext


def test_collapsed_fan_policy_default_runs_every_collapsed_fan():
    assert ItfConfig().one_variant_fan == "always"


def test_the_linked_flag_is_off_outside_a_terminal_fan():
    field = SearchContext.__dataclass_fields__["fan_from_linked"]
    assert field.default is False

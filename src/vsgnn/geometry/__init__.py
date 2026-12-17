"""Bridge geometries. ``geometry.get("2span")`` returns the bridge as designed.

Adding a geometry is adding one entry to :data:`DEFINITIONS`. The config accepts every name
listed there. Definitions that are not in use are in :mod:`vsgnn.geometry.legacy`, for comparison
only, and are not listed.

A bridge for testing only (the symmetric 2-span) is listed in :data:`TEST_ONLY`. It is not
a bridge of the data set: nothing that goes through :data:`DEFINITIONS` reaches it (the manifest
of the data set, the normaliser of the whole data set). A config takes it as the bridge it
builds and in the test set of an experiment, and nowhere else. :func:`every` has both.
"""

from __future__ import annotations

from collections.abc import Callable

from vsgnn.geometry.warren import (
    DECK_MASS_PER_M,
    Bridge,
    Support,
    asymmetric_two_span,
    one_span,
    symmetric_two_span,
    three_span,
    warren_with_verticals,
)

__all__ = ["DECK_MASS_PER_M", "DEFINITIONS", "TEST_ONLY", "Bridge", "Support", "asymmetric_two_span", "every", "get",
           "one_span", "symmetric_two_span", "three_span", "warren_with_verticals"]

#: name -> function of the deck mass [kg/m] that builds the bridge.
DEFINITIONS: dict[str, Callable[[float], Bridge]] = {
    "1span": lambda deck_mass_per_m: one_span(deck_mass_per_m=deck_mass_per_m),
    "2span": lambda deck_mass_per_m: asymmetric_two_span(deck_mass_per_m=deck_mass_per_m),
    "3span": lambda deck_mass_per_m: three_span(deck_mass_per_m=deck_mass_per_m),
}


#: name -> the same for a bridge that is only tested on: no run of it trains or validates a model, and it has no
#: run in the data set a normaliser is fitted on. The symmetric 2-span, with each of its two top chords.
TEST_ONLY: dict[str, Callable[[float], Bridge]] = {
    "2span_sym_lens": lambda deck_mass_per_m: symmetric_two_span("lens", deck_mass_per_m=deck_mass_per_m),
    "2span_sym_haunch": lambda deck_mass_per_m: symmetric_two_span("haunch", deck_mass_per_m=deck_mass_per_m),
}


def every() -> dict[str, Callable[[float], Bridge]]:
    """name -> definition of every bridge that has one, as the two listings stand: those of the
    data set (:data:`DEFINITIONS`), then those that are only tested on (:data:`TEST_ONLY`)."""
    return {**DEFINITIONS, **TEST_ONLY}


def get(name: str, deck_mass_per_m: float = DECK_MASS_PER_M) -> Bridge:
    """The design bridge called ``name``; ``deck_mass_per_m=0.0`` gives the bare steel truss."""
    try:
        definition = every()[name]
    except KeyError:
        raise KeyError(f"unknown geometry {name!r}; known: {', '.join(every())}") from None
    return definition(deck_mass_per_m)

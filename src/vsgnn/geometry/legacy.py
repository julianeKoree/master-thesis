"""Bridge definitions that are not in use, for comparison only: the 1- and the 3-span with crossing
diagonals, the 31.4 m 1-span with the web of the 2-span, and the 52.4 m 1-span with chords of
50 cm².

Why the first two are not in use: the web of :func:`lenticular_warren` has two diagonals crossing
in every panel and no verticals. A model with rigid joints does not show the fault. As a pin-jointed truss it is two Warren systems laid over each other and
tied together only by the chords: under its own weight the 3-span (:func:`three_span`) sagged
0.62 m in a sawtooth and its bars reached 680 MPa. The bridges in use are in
:mod:`vsgnn.geometry.warren`.

The 31.4 m 1-span with the web of the 2-span (:func:`one_span_31m`) has no fault. It is
not in use because the 1-span is the 2-span's long span: the training bridges then hold
both span lengths of the 3-span. That 52.4 m span, with 50 cm² in every bar
(:func:`one_span_50cm2`), carries 244 MPa in its bottom chord at dead load, above the limit of
213 MPa (60 % of the yield strength of S355), so the chords of the 1-span in use have 60 cm².

Nothing in the pipeline uses this module and no config can select these bridges.
``scripts/figures/simulations.py`` draws :func:`one_span_50cm2` beside the 1-span in use; nothing
uses the other definitions.
"""

from __future__ import annotations

from vsgnn.geometry.warren import (
    DECK_MASS_PER_M,
    HEIGHT,
    PANEL_LEN,
    Bridge,
    assemble,
    lens_top_chord,
    warren_with_verticals,
)


def lenticular_warren(name: str, n_spans: int, n_panels_per_span: int,
                      panel_len: float = PANEL_LEN, max_offset: float = 2.000,
                      deck_mass_per_m: float = DECK_MASS_PER_M) -> Bridge:
    """A symmetric lenticular Warren truss with ``n_spans`` equal spans (a builder that is not in use).

    - Bottom chord: ``n_panels + 1`` nodes at y = 0.
    - Top chord: ``n_panels - 1`` nodes. Its drop below the nominal height is
      ``max_offset * (1 - 2p)^2``. With one span, p runs over the top-node index, so the two end
      nodes get the full drop. With several spans, p is the position within the span, so the top
      chord dips to its low point above each pier.
    - Warren diagonals without verticals: top node j connects to bottom nodes j and j + 2, plus
      one end member on each side (see below).
    - A support at every span boundary: abutments at the ends, piers between.
    """
    n_panels = n_spans * n_panels_per_span
    L_span = n_panels_per_span * panel_len
    L = n_panels * panel_len

    bottom = [(i * panel_len, 0.0) for i in range(n_panels + 1)]

    n_top = n_panels - 1   # top nodes at x = (j + 1) * panel_len
    top_offsets = []
    for j in range(n_top):
        if n_spans == 1:
            p = j / (n_top - 1)                              # 0..1 over top-node indices
        else:
            x = (j + 1) * panel_len
            span_idx = min(int(x / L_span), n_spans - 1)     # which span this node is in
            p = (x - span_idx * L_span) / L_span             # 0..1 within the span
        top_offsets.append(max_offset * (1.0 - 2.0 * p) ** 2)
    top = [((j + 1) * panel_len, HEIGHT - top_offsets[j]) for j in range(n_top)]

    n_bottom = n_panels + 1

    def top_idx(j):
        return n_bottom + j

    bottom_chord = [(i, i + 1) for i in range(n_panels)]
    top_chord = [(top_idx(j), top_idx(j + 1)) for j in range(n_top - 1)]
    diagonals = []
    for j in range(n_top):
        diagonals.append((top_idx(j), j))        # down-left:  top j to bottom j
        diagonals.append((top_idx(j), j + 2))    # down-right: top j to bottom j + 2
    # End members, one at each end. Without them the truss has 2 n_nodes - 4 bars, one fewer than a
    # rigid pin-jointed truss needs (2 n_nodes - 3). Labelled 'diagonal' to keep the member groups
    # stable.
    diagonals.append((top_idx(0), 1))
    diagonals.append((top_idx(n_top - 1), n_panels - 1))

    support_nodes = [k * n_panels_per_span for k in range(n_spans + 1)]
    description = f"Symmetric lenticular Warren truss, {n_spans} span(s) ({L:.0f} m, {n_panels} panels)"
    return assemble(name, description, bottom, top, bottom_chord, top_chord, diagonals,
                   support_nodes, deck_mass_per_m)


def one_span(deck_mass_per_m: float = DECK_MASS_PER_M) -> Bridge:
    """A 1-span with crossing diagonals, not in use: 31.4 m in 6 panels, 12 nodes and 22 members."""
    return lenticular_warren("1span (old)", n_spans=1, n_panels_per_span=6, deck_mass_per_m=deck_mass_per_m)


def one_span_31m(deck_mass_per_m: float = DECK_MASS_PER_M) -> Bridge:
    """A 31.4 m 1-span, not in use: 6 panels, the joints of :func:`one_span` under the web of
    the 2-span. 12 nodes and 21 members."""
    return warren_with_verticals(
        "1span (31 m)", top_height=lens_top_chord(6), support_nodes=[0, 6],
        description="Lens-shaped Warren truss with verticals, 1 span (31 m, 6 panels)",
        deck_mass_per_m=deck_mass_per_m)


def one_span_50cm2(deck_mass_per_m: float = DECK_MASS_PER_M) -> Bridge:
    """The 52.4 m 1-span with chords of 50 cm²: the joints and bars of the 1-span
    (:func:`vsgnn.geometry.warren.one_span`) with 50 cm² in every bar, chords included."""
    return warren_with_verticals(
        "1span (50 cm² chords)", top_height=lens_top_chord(10), support_nodes=[0, 10],
        description="Lens-shaped Warren truss with verticals, 1 span (52 m, 10 panels), chords of 50 cm²",
        deck_mass_per_m=deck_mass_per_m)


def three_span(deck_mass_per_m: float = DECK_MASS_PER_M) -> Bridge:
    """A 3-span with crossing diagonals, not in use: 3 x 83.8 m in 48 panels, 96 nodes and 190 members."""
    return lenticular_warren("3span (old)", n_spans=3, n_panels_per_span=16, deck_mass_per_m=deck_mass_per_m)

"""Warren truss bridges: the design definition of each geometry.

- The 2-span is hand-coded.
- The 1- and the 3-span are built by :func:`warren_with_verticals`, the 2-span's web as a
  builder. The 1-span is one span of 52.4 m, the 2-span's long span. Its chord bars have
  60 cm²: with 50 cm², ten of them would be above the stress limit at dead load
  (:data:`CHORD_AREA_ONE_SPAN`). Every other bar of the three bridges has 50 cm².
- Definitions of the 1- and the 3-span that are not in use are in :mod:`vsgnn.geometry.legacy`,
  for comparison only.

Common to all three:

- a definition is a frozen :class:`Bridge` with read-only arrays;
- no EI: members are pin-jointed bars, 2 DOF per node, each with its own area and EA;
- a support carries a role (abutment or pier). How it is restrained is set in
  :mod:`vsgnn.bearings`;
- every node knows its span and its chord, the zones of the sensor layouts;
- no Rayleigh coefficients: they come from an eigen analysis.

Units: m, N, kg. Nodes are 0-indexed. x runs along the bridge, y upwards.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

#: Deck mass [kg per metre of bridge]. The bare steel truss weighs about 0.16 t/m, which puts
#: the pinned 2-span at f1 = 6.15 Hz. 2.0 t/m is a choice that places f1 in a realistic range and
#: has no literature source. Pass ``deck_mass_per_m=0.0`` for the bare truss.
DECK_MASS_PER_M = 2000.0

E_STEEL = 200e9        # [Pa] Young's modulus
AREA = 0.005           # [m^2] cross-section of a bar, unless a bridge gives its chords another
RHO_STEEL = 7850.0     # [kg/m^3]
PANEL_LEN = 5.2375     # [m] panel length of all three bridges
HEIGHT = 6.000         # [m] nominal truss height


@dataclass(frozen=True)
class Support:
    """A truss joint that rests on a bearing."""

    node: int
    role: str          # "abutment" (an end support) or "pier"


@dataclass(frozen=True, eq=False)
class Bridge:
    """One bridge as designed: joints, bars, masses and where it is supported."""

    name: str
    description: str
    nodes: np.ndarray                # (n_nodes, 2) [m]. Metadata for plots, never a model input.
    members: np.ndarray              # (n_members, 2) node indices
    member_groups: tuple[str, ...]   # "bottom_chord" | "top_chord" | "diagonal" per member
    areas: np.ndarray                # (n_members,) [m^2] cross-section
    EA: np.ndarray                   # (n_members,) [N] axial stiffness
    masses: np.ndarray               # (n_nodes,) [kg] lumped mass, deck included
    supports: tuple[Support, ...]    # from the left
    span: np.ndarray                 # (n_nodes,) index of the span a node lies in
    chord: tuple[str, ...]           # "bottom" | "top" per node
    deck_mass_per_m: float

    def __post_init__(self):
        for name in ("nodes", "members", "areas", "EA", "masses", "span"):
            owned = np.array(getattr(self, name))
            owned.setflags(write=False)
            object.__setattr__(self, name, owned)

    @property
    def n_nodes(self) -> int:
        return len(self.nodes)

    @property
    def n_members(self) -> int:
        return len(self.members)


def add_deck_mass(masses: np.ndarray, nodes: np.ndarray, bottom_nodes,
                  deck_mass_per_m: float) -> np.ndarray:
    """Lump a uniform deck onto the bottom-chord nodes (supports included).

    Each node carries half the distance to each neighbour along the chord, so interior nodes get
    a full panel and the two end nodes half a panel, and the total equals
    ``deck_mass_per_m * span``. Stiffness is unchanged.
    """
    bottom = np.asarray(sorted(bottom_nodes, key=lambda n: nodes[n, 0]))
    x = nodes[bottom, 0]
    trib = np.zeros(len(bottom))
    trib[:-1] += np.diff(x) / 2.0
    trib[1:] += np.diff(x) / 2.0
    out = masses.copy()
    out[bottom] += deck_mass_per_m * trib
    return out


def assemble(name: str, description: str, bottom: list, top: list, bottom_chord: list,
             top_chord: list, diagonals: list, support_nodes: list, deck_mass_per_m: float,
             chord_area: float = AREA) -> Bridge:
    """A :class:`Bridge` from node and member lists: areas, EA, masses, supports and zones.

    ``diagonals`` holds every web member, verticals included, and all of them get the group
    "diagonal". The bars of both chords have ``chord_area`` [m^2], the web bars :data:`AREA`."""
    nodes = np.array(bottom + top)
    members = np.array(bottom_chord + top_chord + diagonals)
    member_groups = (("bottom_chord",) * len(bottom_chord) + ("top_chord",) * len(top_chord)
                     + ("diagonal",) * len(diagonals))

    areas = np.array([chord_area] * (len(bottom_chord) + len(top_chord)) + [AREA] * len(diagonals))
    EA = E_STEEL * areas

    # Lumped nodal masses: each node gets half the steel of every bar that meets it, then the deck.
    masses = np.zeros(len(nodes))
    member_lengths = np.linalg.norm(nodes[members[:, 1]] - nodes[members[:, 0]], axis=1)
    for m_idx, (i, j) in enumerate(members):
        trib_mass = RHO_STEEL * areas[m_idx] * member_lengths[m_idx] / 2.0
        masses[i] += trib_mass
        masses[j] += trib_mass
    masses = add_deck_mass(masses, nodes, range(len(bottom)), deck_mass_per_m)

    # The mass at a support node is kept: once a bearing frees the support, its inertia and its
    # share of the seismic load are physical.
    supports = tuple(
        Support(int(node), "abutment" if k in (0, len(support_nodes) - 1) else "pier")
        for k, node in enumerate(support_nodes))

    # A node at a pier, or straight above it, counts to the span on its right.
    pier_x = [nodes[support.node, 0] for support in supports if support.role == "pier"]
    span = np.searchsorted(pier_x, nodes[:, 0], side="right")
    chord = ("bottom",) * len(bottom) + ("top",) * len(top)

    return Bridge(name=name, description=description, nodes=nodes, members=members,
                  member_groups=member_groups, areas=areas, EA=EA, masses=masses, supports=supports,
                  span=span, chord=chord, deck_mass_per_m=float(deck_mass_per_m))


def asymmetric_two_span(deck_mass_per_m: float = DECK_MASS_PER_M) -> Bridge:
    """The 2-span: an asymmetric lenticular Warren truss, 83.8 m in 16 panels, on three
    supports at bottom nodes 0, 10 and 16 (spans of 52.4 m and 31.4 m).

    32 nodes (17 bottom, 15 top) and 61 members (16 bottom chord, 14 top chord, 31 diagonals).
    The member list is hand-coded, in 1-indexed tags.
    """
    L = 83.800
    n_panels = 16
    panel_len = L / n_panels    # 5.2375 m

    bottom = [(i * panel_len, 0.0) for i in range(17)]

    # Top chord, keyed by the 1-indexed node tags 18 to 32: drop below the nominal height, asymmetric.
    offsets_m = {
        18: 2.000, 19: 1.800, 20: 1.600, 21: 1.400, 22: 1.200,
        23: 1.000, 24: 0.800, 25: 0.600, 26: 0.400, 27: 0.000,
        28: 0.550, 29: 0.950, 30: 1.350, 31: 1.750, 32: 2.150,
    }
    top = []
    for idx, tag in enumerate(range(18, 33)):
        x = (idx + 1) * panel_len
        y = HEIGHT - offsets_m[tag]
        top.append((x, y))

    def to0(pairs):
        return [(i - 1, j - 1) for i, j in pairs]

    bottom_chord = to0([
        (1, 2), (2, 3), (3, 4), (4, 5), (5, 6), (6, 7), (7, 8), (8, 9),
        (9, 10), (10, 11), (11, 12), (12, 13), (13, 14), (14, 15), (15, 16), (16, 17),
    ])
    top_chord = to0([
        (18, 19), (19, 20), (20, 21), (21, 22), (22, 23), (23, 24),
        (24, 25), (25, 26), (26, 27), (27, 28), (28, 29), (29, 30), (30, 31), (31, 32),
    ])
    diagonals = to0([
        (1, 18),
        (18, 2), (18, 3),
        (19, 3), (3, 20),
        (20, 4), (20, 5),
        (21, 5), (5, 22),
        (22, 6), (7, 22),
        (23, 7), (24, 7),
        (24, 8), (24, 9),
        (25, 9), (26, 9),
        (26, 10), (26, 11),
        (27, 11), (11, 28),
        (28, 12), (28, 13),
        (29, 13), (13, 30),
        (30, 14), (30, 15),
        (15, 31), (15, 32),
        (16, 32), (17, 32),
    ])

    return assemble("2span", "Asymmetric lenticular Warren truss, 2 spans (84 m, 16 panels)",
                   bottom, top, bottom_chord, top_chord, diagonals, [0, 10, 16], deck_mass_per_m)


def warren_with_verticals(name: str, top_height, support_nodes, description: str = "",
                          deck_mass_per_m: float = DECK_MASS_PER_M, chord_area: float = AREA) -> Bridge:
    """A Warren truss with verticals: the web of the hand-coded 2-span, for any top chord.

    - Bottom chord: ``n_panels + 1`` nodes at y = 0, one panel (:data:`PANEL_LEN`) apart.
    - Top chord: one node above every bottom node except the two ends. ``top_height`` [m] gives
      their heights from the left, so it has ``n_panels - 1`` entries.
    - Web: one diagonal per panel, rising in the first panel and alternating from there (a single
      Warren), and a vertical from every top node to the bottom node below it. The diagonals meet
      on the bottom chord at the even nodes and on the top chord above the odd ones, which needs
      an even number of panels. Supports belong on even bottom nodes, where the diagonals arrive.
    - Members are listed as in the hand-coded 2-span: chords first, then the web from the left.
      Its verticals carry the group "diagonal" there, so they do here: the group is a model input
      and has to mean the same on every bridge.
    - The bars of both chords have ``chord_area`` [m^2] and the web bars 50 cm² (:data:`AREA`).

    With ``2 n_nodes - 3`` members the truss is statically determinate in itself. Given the
    2-span's top chord and supports this returns the joints, bars, groups, areas and masses of the
    hand-coded 2-span, in its order; 21 of its 31 web bars are listed from the other end.
    """
    n_panels = len(top_height) + 1
    if n_panels % 2:
        raise ValueError(f"a Warren web with verticals needs an even number of panels, got {n_panels}")

    bottom = [(i * PANEL_LEN, 0.0) for i in range(n_panels + 1)]
    top = [((i + 1) * PANEL_LEN, float(height)) for i, height in enumerate(top_height)]

    def above(i):
        """The top node above bottom node i."""
        return n_panels + i

    def diagonal(panel):
        """The diagonal of the panel between bottom nodes ``panel`` and ``panel + 1``."""
        return (panel, above(panel + 1)) if panel % 2 == 0 else (panel + 1, above(panel))

    bottom_chord = [(i, i + 1) for i in range(n_panels)]
    top_chord = [(above(i), above(i + 1)) for i in range(1, n_panels - 1)]
    web = [diagonal(0)]
    for i in range(1, n_panels):
        web += [(i, above(i)), diagonal(i)]

    return assemble(name, description, bottom, top, bottom_chord, top_chord, web, list(support_nodes),
                   deck_mass_per_m, chord_area=chord_area)


#: How far a lens-shaped top chord drops below the nominal height at its two end nodes [m].
LENS_DROP = 2.000


def lens_top_chord(n_panels: int) -> list[float]:
    """Heights [m] of a lens-shaped top chord over one span of ``n_panels`` panels: the nominal
    height at midspan, and ``LENS_DROP (1 - 2 p)^2`` below it elsewhere, with p running from 0 to
    1 over the top nodes. This is the rule of ``legacy.lenticular_warren`` for one span,
    so 6 panels give its 4.0, 5.5, 6.0, 5.5, 4.0 m."""
    n_top = n_panels - 1
    return [HEIGHT - LENS_DROP * (1.0 - 2.0 * (j / (n_top - 1))) ** 2 for j in range(n_top)]


#: Cross-section of the chord bars of the 1-span [m^2]. With 50 cm², as in its web and in
#: every bar of the other two bridges, ten chord bars would carry 223 to 244 MPa at dead load,
#: above the limit of 213 MPa (60 % of the yield strength of S355).
CHORD_AREA_ONE_SPAN = 0.006


def one_span(deck_mass_per_m: float = DECK_MASS_PER_M) -> Bridge:
    """The 1-span: one span of 52.4 m in 10 panels on two abutments, the long span of
    the 2-span, with the web of the 2-span and a lens-shaped top chord that is deepest at midspan.

    The top chord follows the lens rule (:func:`lens_top_chord`): 4.0, 4.875, 5.5, 5.875, 6.0,
    5.875, 5.5, 4.875, 4.0 m. 20 nodes and 37 members: 18 chord bars of 60 cm² and 19 web bars
    of 50 cm².
    """
    return warren_with_verticals(
        "1span", top_height=lens_top_chord(10), support_nodes=[0, 10],
        description="Lens-shaped Warren truss with verticals, 1 span (52 m, 10 panels)",
        deck_mass_per_m=deck_mass_per_m, chord_area=CHORD_AREA_ONE_SPAN)


#: How far the top chord of the hand-coded 2-span drops below the nominal height [m], panel by
#: panel away from its pier: over its long span (52.4 m) and over its short span (31.4 m).
_DROP_FROM_PIER_LONG_SPAN = (0.4, 0.6, 0.8, 1.0, 1.2)
_DROP_FROM_PIER_SHORT_SPAN = (0.55, 0.95, 1.35, 1.75, 2.15)


def three_span(deck_mass_per_m: float = DECK_MASS_PER_M) -> Bridge:
    """The 3-span: 31.4 + 52.4 + 31.4 m in 6 + 10 + 6 panels (115.2 m), on two abutments
    and two piers at bottom nodes 6 and 16, with the web of the 2-span.

    Top chord, by the 2-span's logic, deepest over the piers: the full height over both piers,
    and from each pier the drops of the 2-span itself. Towards an abutment it falls as over the
    2-span's short span (to 3.85 m), towards the middle of the bridge as over the first five
    panels of the 2-span's long span (to 4.8 m at midspan). Each outer span is then the 2-span's
    short span bar for bar, and each half of the middle span is a piece of its long span, so the
    3-span has no panel the 2-span does not have. 44 nodes and 85 members, symmetric.
    """
    to_abutment = list(_DROP_FROM_PIER_SHORT_SPAN)
    to_midspan = list(_DROP_FROM_PIER_LONG_SPAN)
    drop = (to_abutment[::-1] + [0.0] + to_midspan + to_midspan[-2::-1] + [0.0] + to_abutment)
    return warren_with_verticals(
        "3span", top_height=[HEIGHT - d for d in drop], support_nodes=[0, 6, 16, 22],
        description="Haunched Warren truss with verticals, 3 spans (31 + 52 + 31 m, 22 panels)",
        deck_mass_per_m=deck_mass_per_m)


#: The last drop of the top chord of the hand-coded 2-span over its long span, beside the abutment [m]: its nine drops
#: from the pier are 0.4 to 2.0 m in steps of 0.2 (:data:`_DROP_FROM_PIER_LONG_SPAN` has the first five).
_DROP_TO_ABUTMENT_LONG_SPAN = 2.0


def lens_per_span(n_spans: int, n_panels_per_span: int) -> list[float]:
    """Heights [m] of a top chord that is a lens over each of ``n_spans`` equal spans: the rule of
    ``legacy.lenticular_warren`` for several spans. The drop below the nominal
    height is ``LENS_DROP (1 - 2 p)^2`` with p the position of a top node within its span, from
    0 at one support to 1 at the next: the nominal height at every midspan, and the full drop
    over a pier. From the left, one height per top node."""
    n_top = n_spans * n_panels_per_span - 1
    return [HEIGHT - LENS_DROP * (1.0 - 2.0 * (((j + 1) % n_panels_per_span) / n_panels_per_span)) ** 2 for j in range(n_top)]


def haunch_of_the_mean_span(n_top: int) -> list[float]:
    """Drops below the nominal height [m] of a span whose top chord is the mean of the 2-span's
    two, from its pier outwards: the first, beside the pier, is the mean of their first drops,
    the last the mean of their last, and the ``n_top`` drops are equal steps apart, as the
    drops of the 2-span are."""
    first = 0.5 * (_DROP_FROM_PIER_LONG_SPAN[0] + _DROP_FROM_PIER_SHORT_SPAN[0])
    last = 0.5 * (_DROP_TO_ABUTMENT_LONG_SPAN + _DROP_FROM_PIER_SHORT_SPAN[-1])
    return [first + (last - first) * k / (n_top - 1) for k in range(n_top)]


#: The two top chords of the symmetric 2-span, and what each bridge is called.
TOP_CHORDS_OF_THE_SYMMETRIC_TWO_SPAN = {"lens": "2span_sym_lens", "haunch": "2span_sym_haunch"}


def symmetric_two_span(top_chord: str, deck_mass_per_m: float = DECK_MASS_PER_M) -> Bridge:
    """The symmetric 2-span, a bridge for testing only: two equal spans of 41.9 m in 8 + 8
    panels (83.8 m, as the 2-span), on two abutments and a pier at bottom node 8, with the web
    and the bars of the 2-span (50 cm²). 32 nodes and 61 members, symmetric.

    Two top chords are defined, and each gives a bridge of its own:

    - ``top_chord`` "lens": a lens over each span (:func:`lens_per_span`), 6.0 m at each midspan
      and 4.0 m over the pier: 4.875, 5.5, 5.875, 6.0, 5.875, 5.5, 4.875 m over a span.
    - ``top_chord`` "haunch", the 2-span's own shape: deepest over the pier, 6.0 m, and falling
      towards each abutment. A span of 8 panels is the mean of the 2-span's spans of 10 and 6
      panels, and its drops are their mean (:func:`haunch_of_the_mean_span`): 0.475 m beside
      the pier (0.4 and 0.55 m in the 2-span), 2.075 m beside the abutment (2.0 and 2.15 m),
      in equal steps. Heights from an abutment: 3.925, 4.192, 4.458, 4.725, 4.992, 5.258,
      5.525 m.
    """
    if top_chord not in TOP_CHORDS_OF_THE_SYMMETRIC_TWO_SPAN:
        raise ValueError(f"top_chord is one of {', '.join(TOP_CHORDS_OF_THE_SYMMETRIC_TWO_SPAN)}; got {top_chord!r}")
    if top_chord == "lens":
        heights, shape = lens_per_span(2, 8), "Lens-shaped"
    else:
        to_abutment = haunch_of_the_mean_span(7)
        heights, shape = [HEIGHT - drop for drop in to_abutment[::-1] + [0.0] + to_abutment], "Haunched"
    return warren_with_verticals(
        TOP_CHORDS_OF_THE_SYMMETRIC_TWO_SPAN[top_chord], top_height=heights, support_nodes=[0, 8, 16],
        description=f"{shape} Warren truss with verticals, 2 equal spans (42 + 42 m, 16 panels)", deck_mass_per_m=deck_mass_per_m)

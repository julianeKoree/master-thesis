"""Bearings and supports: the laws, the layout and the dead-load state.

Every support has two support edges, one per bearing node: a vertical one (the bearing node
below the support node) and a horizontal one (the bearing node beside it, on the outside at an
abutment). Each edge carries one scalar force along its own direction.

Sign convention, the same for every edge
----------------------------------------
- ``direction``: unit vector from the bearing node to the support node.
- ``d``, the *closing*: displacement of the support node towards its bearing node,
  ``d = -direction . u_node``, measured from the unloaded position. A vertical bearing closes
  when its node moves down, a stop when its node moves outwards.
- ``F(d)``: the force the bearing puts on the support node along ``direction``. Every law is
  non-decreasing in ``d``.
- linear part ``F_static + k_lin (d - d_static)`` and difference force ``F(d) - linear part``.

Units: m, N, kg.
"""

from __future__ import annotations

import dataclasses
from dataclasses import dataclass

import numpy as np

from vsgnn import linear

#: Exponent of the elastomer law, F = F_ref (d / d_ref)^2 in compression (d > 0), nothing in
#: uplift. The law is fixed, so this is not a config field.
POLY_EXPONENT = 2

#: The law's kink sits this far [m] on the open side of d = 0. A backbone with its kink at
#: exactly 0 has zero tangent in the state every bearing starts from, which makes the first
#: stiffness matrix singular. 1 nm changes nothing resolvable.
KINK_EPS = 1.0e-9

#: The backbone grid: dense in the toe [0, d_ref], coarser up to 5 d_ref.
_D_MAX_FACTOR, _N_TOE, _N_BEYOND = 5.0, 8, 12

#: A stop's backbone starts this far [m] on the open side of the dead-load position.
_FREE_RANGE = 1.0


# =========================================================================== #
#  Laws as plain functions
# =========================================================================== #
def poly(d, f_ref: float, d_ref: float):
    """Elastomer law: ``F = f_ref (d / d_ref)^2`` in compression (d > 0), nothing in uplift."""
    return f_ref * (np.clip(d, 0.0, None) / d_ref) ** POLY_EXPONENT


def gap_poly(d, engages_at: float, f_ref: float, d_ref: float):
    """Stop law: free until the closing reaches ``engages_at``, then the elastomer law."""
    return poly(np.asarray(d) - engages_at, f_ref, d_ref)


# =========================================================================== #
#  Laws as multilinear backbones (what the simulation uses)
# =========================================================================== #
@dataclass(frozen=True, eq=False)
class Backbone:
    """A piecewise-linear law F(d). Beyond its end points it continues with the slope of the
    first and last segment, as OpenSees' ``ElasticMultiLinear`` does."""

    d: np.ndarray               # (n,) closings, rising [m]
    force_points: np.ndarray    # (n,) force at each of them [N]

    def __post_init__(self):
        for name in ("d", "force_points"):
            owned = np.array(getattr(self, name), dtype=float)
            owned.setflags(write=False)
            object.__setattr__(self, name, owned)

    def _segment(self, d):
        return np.clip(np.searchsorted(self.d, d, side="right") - 1, 0, len(self.d) - 2)

    def tangent(self, d):
        """Slope of the segment that holds ``d`` (at a breakpoint: the segment above it)."""
        i = self._segment(d)
        return (self.force_points[i + 1] - self.force_points[i]) / (self.d[i + 1] - self.d[i])

    def force(self, d):
        i = self._segment(d)
        return self.force_points[i] + self.tangent(d) * (d - self.d[i])

    def energy(self, d):
        """Energy stored at closing ``d``: the integral of the law from its first breakpoint.
        Only differences mean something. The contact laws are elastic and
        velocity-independent, so this is all a bearing can give back."""
        at_points = np.concatenate([[0.0], np.cumsum(0.5 * (self.force_points[:-1] + self.force_points[1:])
                                                     * np.diff(self.d))])
        i = self._segment(d)
        step = d - self.d[i]
        return at_points[i] + self.force_points[i] * step + 0.5 * self.tangent(d) * step**2


def _penetration_grid(d_ref: float) -> tuple[np.ndarray, float]:
    """Rising penetrations (0 excluded) at which a backbone meets the power law, and the last one.
    ``d_ref`` is always one of them, so the backbone passes through (d_ref, f_ref) exactly."""
    d_max = _D_MAX_FACTOR * d_ref
    grid = np.unique(np.concatenate([
        np.linspace(0.0, d_ref, _N_TOE + 1),        # dense toe, for a well-resolved re-contact
        np.linspace(d_ref, d_max, _N_BEYOND + 1),   # coarser beyond the anchor
    ]))
    return grid[grid > 0.0], d_max


def _in_series(d: np.ndarray, force: np.ndarray, k_sub: float) -> Backbone:
    """Condense a substructure spring ``k_sub`` in series into the backbone: at every breakpoint
    the total closing is the bearing's own plus ``F / k_sub``. Exact, because both parts are
    piecewise linear. ``k_sub = inf`` is a rigid substructure."""
    # No extra node or DOF for the substructure.
    return Backbone(d + force / k_sub, force)


def poly_backbone(f_ref: float, d_ref: float, k_sub: float = np.inf) -> Backbone:
    """Backbone of a compression-only elastomer bearing, optionally on a substructure spring."""
    pen, d_max = _penetration_grid(d_ref)
    d = np.concatenate([[-d_max, -KINK_EPS], pen])
    force = np.concatenate([[0.0, 0.0], poly(pen, f_ref, d_ref)])
    return _in_series(d, force, k_sub)


def gap_backbone(d_static: float, gap: float, f_ref: float, d_ref: float,
                 k_sub: float = np.inf) -> Backbone:
    """Backbone of an abutment stop: free until ``gap`` beyond the dead-load closing ``d_static``,
    then the elastomer toe. The gap is measured from the dead-load position, as a real expansion
    gap is set under dead load."""
    engages_at = d_static + gap
    pen, _ = _penetration_grid(d_ref)
    d = np.concatenate([[d_static - _FREE_RANGE, engages_at], engages_at + pen])
    force = np.concatenate([[0.0, 0.0], poly(pen, f_ref, d_ref)])
    return _in_series(d, force, k_sub)


# =========================================================================== #
#  Values and layout
# =========================================================================== #
NONLINEAR_MODES = ("horizontal", "vertical", "both")         # the nonlinearity modes
MODES = NONLINEAR_MODES + ("linear",)                        # `linear` is for checks only
OPEN, CLOSED, LIFTED = 0, 1, 2                          # state of a support edge


def pier_spring_stiffness(total_mass: float, slide_hz: float) -> float:
    """Stiffness [N/m] of the one horizontal spring: the bridge slides on it
    as a rigid body at ``slide_hz``, whatever its mass."""
    return (2.0 * np.pi * slide_hz) ** 2 * total_mass


@dataclass(frozen=True, eq=False)
class BearingValues:
    """Bearing-level values of one bridge, as designed or as built, per support from the left.

    The design bridge has the same value at every support (:meth:`uniform`). A variant scales
    each entry by its own factor.
    """

    f_ref: float                    # [N] the design bridge's largest static bearing force
    d_ref: float                    # [m] compression at which an elastomer reaches its force scale
    elastomer_f_ref: np.ndarray     # (n_supports,) [N] force scale of each vertical elastomer
    buffer_f_ref: np.ndarray        # (n_supports,) [N] force scale of the buffer of a stop
    gap: np.ndarray                 # (n_supports,) [m] gap of a stop, from the dead-load position
    k_spring: float                 # [N/m] the one horizontal spring
    spring_support: int             # index of the support that carries it
    k_sub_vertical: np.ndarray      # (n_supports,) [N/m] piles in series below each elastomer
    k_sub_abutment: np.ndarray      # (n_supports,) [N/m] abutment in series behind each stop
    #                                 (for both: inf = rigid)

    def __post_init__(self):
        for name in ("elastomer_f_ref", "buffer_f_ref", "gap", "k_sub_vertical", "k_sub_abutment"):
            owned = np.array(getattr(self, name), dtype=float)
            owned.setflags(write=False)
            object.__setattr__(self, name, owned)

    @classmethod
    def uniform(cls, n_supports: int, f_ref: float, d_ref: float, gap: float, k_spring: float,
                spring_support: int, k_sub_vertical: float = np.inf,
                k_sub_abutment: float = np.inf) -> BearingValues:
        """The same values at every support: a bridge as designed."""
        full = lambda value: np.full(n_supports, float(value))  # noqa: E731
        return cls(f_ref=float(f_ref), d_ref=float(d_ref), elastomer_f_ref=full(f_ref),
                   buffer_f_ref=full(f_ref), gap=full(gap), k_spring=float(k_spring),
                   spring_support=int(spring_support), k_sub_vertical=full(k_sub_vertical),
                   k_sub_abutment=full(k_sub_abutment))

    def scaled(self, *, elastomer, buffer, gap, substructure_vertical, substructure_abutment,
               pier_spring: float) -> BearingValues:
        """These values as built: every entry times its factor (per support; one factor for the
        horizontal spring). ``f_ref`` itself stays the design bridge's."""
        # One F_ref per bridge; a variant scales each bearing's law.
        return dataclasses.replace(
            self,
            elastomer_f_ref=self.elastomer_f_ref * elastomer,
            buffer_f_ref=self.buffer_f_ref * buffer,
            gap=self.gap * gap,
            k_spring=self.k_spring * pier_spring,
            k_sub_vertical=self.k_sub_vertical * substructure_vertical,
            k_sub_abutment=self.k_sub_abutment * substructure_abutment)


@dataclass(frozen=True, eq=False)
class SupportEdge:
    """One support edge: a bearing node, its support node and the law between them."""

    support: int                     # index of the support, from the left
    node: int                        # the support node
    axis: str                        # "vertical" | "horizontal"
    direction: tuple[float, float]   # unit vector from the bearing node to the support node
    kind: str                        # "elastomer" | "linear" | "spring" | "stop" | "free"
    backbone: Backbone               # the law F(d) as simulated, substructure included
    d_static: float                  # [m] closing at dead load
    f_static: float                  # [N] force at dead load
    k_lin: float                     # [N/m] stiffness of the linear part (0 for a stop or a free edge)
    f_ref: float | None = None       # [N] force scale of an elastomer or a stop
    gap: float | None = None         # [m] gap of a stop
    k_sub: float | None = None       # [N/m] substructure in series (inf = rigid)

    def closing(self, u):
        """Closing ``d`` for displacements ``u`` (..., 2 n_nodes) from the unloaded position."""
        u = np.asarray(u)
        return -(self.direction[0] * u[..., linear.dof(self.node, linear.X)]
                 + self.direction[1] * u[..., linear.dof(self.node, linear.Y)])

    def force(self, d):
        """Force on the support node along ``direction`` at closing ``d``."""
        return self.backbone.force(d)

    def linear_part(self, d):
        return self.f_static + self.k_lin * (np.asarray(d) - self.d_static)

    def difference_force(self, d):
        """True bearing force minus its linear part: what the hybrid's network learns."""
        # Along the edge direction, against this bridge's own linear part.
        return self.force(d) - self.linear_part(d)

    def state(self, d):
        """OPEN, CLOSED or LIFTED at closing ``d``."""
        d = np.asarray(d)
        if self.kind == "elastomer":
            return np.where(d > self.backbone.d[1], CLOSED, LIFTED)
        if self.kind == "stop":
            return np.where(d > self.backbone.d[1], CLOSED, OPEN)
        return np.full(d.shape, OPEN if self.kind == "free" else CLOSED)


@dataclass(frozen=True, eq=False)
class SupportSystem:
    """All support edges of one bridge in one mode, with the dead-load state they share."""

    mode: str
    edges: tuple[SupportEdge, ...]   # support by support from the left: vertical, then horizontal
    u_static: np.ndarray             # (2 n_nodes,) [m] dead-load displacement, from unloaded
    values: BearingValues

    @property
    def vertical(self) -> tuple[SupportEdge, ...]:
        """The vertical edge of every support, from the left."""
        return tuple(edge for edge in self.edges if edge.axis == "vertical")

    @property
    def horizontal(self) -> tuple[SupportEdge, ...]:
        """The horizontal edge of every support, from the left."""
        return tuple(edge for edge in self.edges if edge.axis == "horizontal")

    def tangent_stiffness(self) -> np.ndarray:
        """The bearings of the linear model, (2 n_nodes, 2 n_nodes): the linear part of every
        edge as a spring ``k_lin`` to the ground along its direction. Added to the member
        stiffness it gives K of the dead-load tangent model. The same in every
        mode, because the modes share the linear part."""
        K = np.zeros((len(self.u_static), len(self.u_static)))
        for edge in self.edges:
            at = [linear.dof(edge.node, linear.X), linear.dof(edge.node, linear.Y)]
            K[np.ix_(at, at)] += edge.k_lin * np.outer(edge.direction, edge.direction)
        return K


def _horizontal_layout(supports, spring_support: int, mode: str):
    """Kind and direction of the horizontal edge of every support: one spring; in the modes
    ``horizontal`` and ``both`` a stop on the outside of every abutment without it; the rest free."""
    if not 0 <= spring_support < len(supports):
        raise ValueError(f"spring_support = {spring_support}, but the bridge has supports 0 to {len(supports) - 1}")
    stops = mode in ("horizontal", "both")
    layout = []
    for k, support in enumerate(supports):
        # The bearing node sits on the outside at an abutment and on the left of a pier, and the
        # edge points from it to the support node: only the right abutment's points to -x.
        direction = (-1.0, 0.0) if k == len(supports) - 1 else (1.0, 0.0)
        if k == spring_support:
            kind = "spring"
        elif support.role == "abutment" and stops:
            kind = "stop"
        else:
            kind = "free"
        layout.append((kind, direction))
    return layout


def _dead_load_displacement(bridge, values: BearingValues, elastomers: list[Backbone]) -> np.ndarray:
    """Displacement (2 n_nodes,) of the bridge under its own weight, on the elastomer bearings
    and the horizontal spring. The stops are open at rest by construction (their gap is measured
    from this state), so they take no part.

    Newton on ``K u - gravity - bearing forces = 0``. The laws are piecewise linear, so once the
    iteration sits on the right segments one more step is exact.
    """
    K = linear.stiffness(bridge.nodes, bridge.members, bridge.EA)
    load = linear.gravity_load(bridge.masses)
    y = np.array([linear.dof(support.node, linear.Y) for support in bridge.supports])
    x_spring = linear.dof(bridge.supports[values.spring_support].node, linear.X)

    u = np.zeros(len(load))
    for _ in range(100):
        d = -u[y]                                  # closing of the vertical bearings
        residual = K @ u - load
        residual[y] -= np.array([law.force(di) for law, di in zip(elastomers, d)])
        residual[x_spring] += values.k_spring * u[x_spring]
        if np.abs(residual).max() <= 1e-11 * np.abs(load).max():
            return u
        tangent = K.copy()
        tangent[y, y] += np.array([law.tangent(di) for law, di in zip(elastomers, d)])
        tangent[x_spring, x_spring] += values.k_spring
        u = u - np.linalg.solve(tangent, residual)
    raise RuntimeError(f"the dead-load state of {bridge.name} did not converge")


def build(bridge, values: BearingValues, mode: str) -> SupportSystem:
    """The support edges of ``bridge`` (as designed, or a variant's masses and EA) in ``mode``.

    ``mode``: ``both`` = elastomers that lift off and stops; ``vertical`` = no stops;
    ``horizontal`` = two-sided linear vertical springs and stops; ``linear`` (checks only) =
    linear vertical springs and no stops. The dead-load state is the same in every mode.
    """
    if mode not in MODES:
        raise ValueError(f"unknown mode {mode!r}; expected one of {', '.join(MODES)}")
    layout = _horizontal_layout(bridge.supports, values.spring_support, mode)
    elastomers = [poly_backbone(values.elastomer_f_ref[k], values.d_ref, k_sub=values.k_sub_vertical[k])
                  for k in range(len(bridge.supports))]
    u_static = _dead_load_displacement(bridge, values, elastomers)

    edges = []
    for k, support in enumerate(bridge.supports):
        # --- vertical: the bearing node below, the edge points up
        d_static = float(-u_static[linear.dof(support.node, linear.Y)])
        f_static = float(elastomers[k].force(d_static))
        k_lin = _elastomer_tangent(d_static, f_static, values.elastomer_f_ref[k], values.d_ref,
                                   values.k_sub_vertical[k])
        if mode in ("vertical", "both"):
            kind, law = "elastomer", elastomers[k]
        else:
            # A straight line through the dead-load point with slope k_lin. It is
            # two-sided (no uplift), and the linear part is the same in every mode.
            kind, law = "linear", Backbone([d_static - 1.0, d_static + 1.0], [f_static - k_lin, f_static + k_lin])
        edges.append(SupportEdge(
            support=k, node=support.node, axis="vertical", direction=(0.0, 1.0), kind=kind,
            backbone=law, d_static=d_static, f_static=f_static, k_lin=k_lin,
            f_ref=float(values.elastomer_f_ref[k]), k_sub=float(values.k_sub_vertical[k])))

        # --- horizontal: the bearing node beside
        kind, direction = layout[k]
        d_static = float(-direction[0] * u_static[linear.dof(support.node, linear.X)])
        if kind == "spring":
            edges.append(SupportEdge(
                support=k, node=support.node, axis="horizontal", direction=direction, kind=kind,
                backbone=Backbone([-1.0, 1.0], [-values.k_spring, values.k_spring]),
                d_static=d_static, f_static=values.k_spring * d_static, k_lin=values.k_spring))
        elif kind == "stop":
            edges.append(SupportEdge(
                support=k, node=support.node, axis="horizontal", direction=direction, kind=kind,
                backbone=gap_backbone(d_static, values.gap[k], values.buffer_f_ref[k], values.d_ref,
                                      k_sub=values.k_sub_abutment[k]),
                d_static=d_static, f_static=0.0, k_lin=0.0, f_ref=float(values.buffer_f_ref[k]),
                gap=float(values.gap[k]), k_sub=float(values.k_sub_abutment[k])))
        else:
            edges.append(SupportEdge(
                support=k, node=support.node, axis="horizontal", direction=direction, kind=kind,
                backbone=Backbone([-1.0, 1.0], [0.0, 0.0]), d_static=d_static, f_static=0.0, k_lin=0.0))

    frozen_u = np.array(u_static)
    frozen_u.setflags(write=False)
    return SupportSystem(mode=mode, edges=tuple(edges), u_static=frozen_u, values=values)


def _elastomer_tangent(d_static: float, f_static: float, f_ref: float, d_ref: float, k_sub: float) -> float:
    """Stiffness of the linear part of a vertical bearing: the tangent of the power law at the
    bearing's dead-load compression, in series with its substructure.

    The tangent of the *power law* is used, not the slope of the backbone segment: the F_ref rule
    (:func:`design_values`) puts the heaviest support exactly at d_ref, which is a breakpoint of
    the backbone, where the segment slope jumps from 1.875 to 2.33 F_ref / d_ref. The power law
    gives 2 F_ref / d_ref there.
    """
    compression = d_static - f_static / k_sub        # the bearing's own share of the closing
    if compression <= 0.0:
        raise ValueError("a support carries no dead load, so its bearing has no linear part")
    k_bearing = POLY_EXPONENT * f_ref * compression ** (POLY_EXPONENT - 1) / d_ref ** POLY_EXPONENT
    return 1.0 / (1.0 / k_bearing + 1.0 / k_sub)


def design_values(bridge, bearings_cfg) -> BearingValues:
    """Bearing values of the design bridge from the config group ``bearings``.

    ``F_ref`` is the bridge's largest static vertical bearing force, so its heaviest
    bearing compresses exactly ``d_ref`` at rest. On a bridge with more than two supports the
    static forces depend on the bearing stiffness and so on ``F_ref`` itself, which makes this a
    fixed point. Gravity only; nothing is integrated.
    """
    sub = bearings_cfg.substructure

    def with_f_ref(f_ref: float) -> BearingValues:
        return BearingValues.uniform(
            n_supports=len(bridge.supports), f_ref=f_ref, d_ref=bearings_cfg.d_ref, gap=bearings_cfg.gap,
            k_spring=pier_spring_stiffness(float(bridge.masses.sum()), bearings_cfg.pier_slide_hz),
            spring_support=bearings_cfg.spring_support,
            k_sub_vertical=sub.vertical if sub.enabled else np.inf,
            k_sub_abutment=sub.abutment_horizontal if sub.enabled else np.inf)

    f_ref = float(bridge.masses.sum()) * linear.G / len(bridge.supports)    # first guess: equal shares
    for _ in range(100):
        largest = max(edge.f_static for edge in build(bridge, with_f_ref(f_ref), mode="both").vertical)
        if abs(largest - f_ref) <= 1e-12 * largest:
            return with_f_ref(largest)
        f_ref = largest
    raise RuntimeError(f"the F_ref rule did not converge for {bridge.name}")

"""Seeded variants of a bridge and their Rayleigh coefficients.

A variant is the design bridge as built: every node mass and every member EA scaled by its own
factor, and the bearing-level values (elastomer and buffer stiffness, gap, substructure stiffness,
the one horizontal spring) scaled too. The geometry never changes.

    cfg = config.load(config.BASELINE)
    nominal = variants.design(cfg)            # the design bridge, every factor 1
    built = variants.make(cfg, seed=3)        # one variant; built.design is the design bridge
    every = variants.all_variants(cfg)        # cfg.data.variant_seeds, sharing one design bridge

Each variant carries its *actual* Rayleigh coefficients, from an eigen analysis of its own
dead-load tangent model. The design bridge carries the *design* pair, which is what the models
receive as input in stage 2 (``graph.parameter_source: design``). There they also receive the
design masses and EA, ``variant.design.bridge``, not the variant's own.
"""

from __future__ import annotations

import dataclasses
from dataclasses import dataclass

import numpy as np
from scipy.special import ndtr, ndtri

from vsgnn import bearings, geometry, linear, seeds
from vsgnn.geometry import checks

#: Factors are cut at this many standard deviations (a truncated normal, ±2σ).
CUT_SIGMAS = 2.0

#: Modes of the dead-load tangent model kept on a variant (the Rayleigh anchors are among them).
N_MODES = 6


def draw_factors(rng: np.random.Generator, size: int, spread: float) -> np.ndarray:
    """``size`` factors ``1 + σ z`` with ``z`` a standard normal cut at ±2 and ``σ = spread / 2``, so every factor lies in ``1 ± spread``.

    One uniform number per factor goes through the inverse of the cut normal's CDF. A draw
    therefore does not depend on ``spread``: changing a range rescales the factors of that
    quantity and reshuffles nothing.
    """
    low, high = ndtr(-CUT_SIGMAS), ndtr(CUT_SIGMAS)
    z = np.clip(ndtri(low + rng.random(size) * (high - low)), -CUT_SIGMAS, CUT_SIGMAS)
    return 1.0 + 0.5 * spread * z


@dataclass(frozen=True, eq=False)
class Factors:
    """The factors of one variant. They are stored with the data and never reach a model input."""

    mass: np.ndarray                    # (n_nodes,)
    ea: np.ndarray                      # (n_members,)
    elastomer: np.ndarray               # (n_supports,) stiffness of each vertical elastomer
    buffer: np.ndarray                  # (n_supports,) stiffness of the buffer of a stop
    gap: np.ndarray                     # (n_supports,) gap of a stop
    substructure_vertical: np.ndarray   # (n_supports,) pile stiffness below each bearing
    substructure_abutment: np.ndarray   # (n_supports,) abutment stiffness behind a stop
    pier_spring: float                  # the one horizontal spring


@dataclass(frozen=True, eq=False)
class Variant:
    """A bridge as built, with what is needed to simulate it."""

    geometry: str
    seed: int | None                    # None for the design bridge
    factors: Factors
    bridge: geometry.Bridge             # masses and EA as built
    values: bearings.BearingValues      # bearing-level values as built
    frequencies_hz: np.ndarray          # lowest modes of the dead-load tangent model
    rayleigh: linear.Rayleigh           # alpha and beta of this bridge (the actual pair)
    design: Variant | None = None       # the design bridge; the design bridge points to itself

    def __post_init__(self):
        if self.design is None:
            object.__setattr__(self, "design", self)

    @property
    def f1_shift(self) -> float:
        """First frequency against the design bridge's, as a fraction: +0.02 is 2 % higher."""
        return float(self.frequencies_hz[0] / self.design.frequencies_hz[0] - 1.0)


def tangent_matrices(bridge: geometry.Bridge, values: bearings.BearingValues):
    """``(m, K_members, K_bearings)`` of the dead-load tangent model: the lumped masses, the bars,
    and the linear part of every bearing at dead load. ``K = K_members + K_bearings``, and the
    Rayleigh damping matrix is ``alpha M + beta K_members`` (members only)."""
    K_bearings = bearings.build(bridge, values, mode="both").tangent_stiffness()
    return (linear.lumped_mass(bridge.masses),
            linear.stiffness(bridge.nodes, bridge.members, bridge.EA), K_bearings)


def _variant(cfg, seed, factors, bridge, values, design) -> Variant:
    m, K_members, K_bearings = tangent_matrices(bridge, values)
    damping = cfg.damping
    omega, _ = linear.eigen(K_members + K_bearings, m, n_modes=max(N_MODES, *damping.anchor_modes))
    # `damping.anchor_rule_decided_on`: with `design` a variant takes the anchor
    # rule of its design bridge and fits it at its own frequencies, so the variants of one bridge
    # never sit on both rules. With `variant` each bridge picks from its own mode spacing, which
    # lets a variant near the threshold land on the other rule.
    inherit = design is not None and damping.anchor_rule_decided_on == "design"
    fit = linear.rayleigh(omega, damping.ratio, anchor_modes=damping.anchor_modes,
                          anchor_ratio_min=damping.anchor_ratio_min,
                          anchor_fallback_factor=damping.anchor_fallback_factor,
                          fallback=design.rayleigh.fallback if inherit else None)
    return Variant(geometry=bridge.name, seed=seed, factors=factors, bridge=bridge,
                   values=values, frequencies_hz=omega[:N_MODES] / (2.0 * np.pi), rayleigh=fit,
                   design=design)


def design(cfg, bridge: geometry.Bridge | None = None) -> Variant:
    """The design bridge of ``cfg.data.geometry``: the nominal definition, every factor 1.

    ``bridge`` puts another definition in its place, for comparisons with one that is not
    registered (a bridge of :mod:`vsgnn.geometry.legacy`). :func:`make` then
    draws its variants from the streams of ``cfg.data.geometry``.
    """
    # The design bridge is a separate definition, not one of the seeds.
    bridge = geometry.get(cfg.data.geometry) if bridge is None else bridge
    values = bearings.design_values(bridge, cfg.bearings)
    n_supports = len(bridge.supports)
    ones = Factors(mass=np.ones(bridge.n_nodes), ea=np.ones(bridge.n_members),
                   elastomer=np.ones(n_supports), buffer=np.ones(n_supports), gap=np.ones(n_supports),
                   substructure_vertical=np.ones(n_supports), substructure_abutment=np.ones(n_supports),
                   pier_spring=1.0)
    return _variant(cfg, None, ones, bridge, values, design=None)


def make(cfg, seed: int, nominal: Variant | None = None) -> Variant:
    """The variant ``seed`` of ``cfg.data.geometry``. ``nominal`` is its design bridge, if the
    caller already has it (:func:`design` otherwise).

    Every quantity draws from its own stream ``("variants", geometry, seed, quantity)``, so the
    same seed always gives the same variant and no quantity disturbs another.
    """
    nominal = nominal or design(cfg)
    ranges = cfg.data.bearing_spread
    n_supports = len(nominal.bridge.supports)

    def draw(quantity: str, size: int, spread: float) -> np.ndarray:
        return draw_factors(seeds.rng("variants", cfg.data.geometry, seed, quantity), size, spread)

    factors = Factors(
        mass=draw("mass", nominal.bridge.n_nodes, cfg.data.spread),
        ea=draw("ea", nominal.bridge.n_members, cfg.data.spread),
        elastomer=draw("elastomer", n_supports, ranges.elastomer),
        buffer=draw("buffer", n_supports, ranges.buffer),
        gap=draw("gap", n_supports, ranges.gap),
        substructure_vertical=draw("substructure_vertical", n_supports, ranges.substructure),
        substructure_abutment=draw("substructure_abutment", n_supports, ranges.substructure),
        pier_spring=float(draw("pier_spring", 1, ranges.pier_spring)[0]))

    bridge = dataclasses.replace(nominal.bridge, masses=nominal.bridge.masses * factors.mass,
                                 EA=nominal.bridge.EA * factors.ea)
    values = nominal.values.scaled(
        elastomer=factors.elastomer, buffer=factors.buffer, gap=factors.gap,
        substructure_vertical=factors.substructure_vertical,
        substructure_abutment=factors.substructure_abutment, pier_spring=factors.pier_spring)
    return _variant(cfg, seed, factors, bridge, values, design=nominal)


def of_seed(cfg, seed: int | None) -> Variant:
    """The bridge of ``cfg.data.geometry`` that ``seed`` names: the design bridge for None,
    otherwise that variant of it."""
    nominal = design(cfg)
    return nominal if seed is None else make(cfg, seed, nominal)


def frequency_shifts(cfg, seeds, nominal: Variant | None = None) -> np.ndarray:
    """``(n_seeds, N_MODES)``: every kept frequency of the variants ``seeds`` against the same
    mode of the design bridge, as a fraction (+0.02 is 2 % higher). Column 0 is the first
    frequency (:attr:`Variant.f1_shift`); the others show how far the higher modes move."""
    nominal = nominal or design(cfg)
    return np.array([make(cfg, seed, nominal).frequencies_hz / nominal.frequencies_hz - 1.0 for seed in seeds])


def all_variants(cfg) -> list[Variant]:
    """The variants of ``cfg.data.variant_seeds``, in that order, around one design bridge."""
    nominal = design(cfg)
    return [make(cfg, seed, nominal) for seed in cfg.data.variant_seeds]


#: The yield strength of S355 [Pa]: what a bar stress at dead load is held against (60 % of it is the stress limit at dead load of the 1-span).
YIELD_S355 = 355.0e6


def card(cfg) -> dict:
    """The checks of the bridge of ``cfg.data.geometry``, as designed and as built in the
    variants ``cfg.data.variant_seeds``, as plain numbers: utilisation, modes and first
    frequency, dead load.

    - ``bridge``, ``nodes``, ``members``, ``mass_t``, ``length_m``, its ``supports`` from the
      left and the heights of its top chord (``top_chord_m``);
    - ``zero_energy_modes`` (:func:`vsgnn.geometry.checks.zero_energy_modes`: 3 without a
      mechanism) and ``deck_line_reversals``, how often the dead-load deck line changes its
      bend (kinks above 1 mm; a sawtooth gives one at every node);
    - ``dead_load``, standing on its bearings: the ``sag_mm`` of the deck, the
      ``largest_stress_mpa`` of a bar and its ``share_of_yield`` (S355), the
      ``vertical_forces_kn`` and the ``closings_mm`` of the vertical bearings;
    - ``frequencies_hz``: of the dead-load tangent model (``on_its_bearings``), and the first
      three with every support ``pinned``;
    - ``damping``: the ``ratio``, the two ``anchors_hz``, whether the second is a multiple of
      the first (the anchor rule, picked by ``f2_over_f1``), ``alpha`` and ``beta``;
    - ``bearings``: ``f_ref_kn``, ``d_ref_mm``, ``gap_mm``, the one horizontal spring
      (``pier_spring_kn_per_mm``) and the node it is at, and the nodes with a stop;
    - ``variants``: per seed the first frequency, its shift against the design bridge's and
      its own ``alpha`` and ``beta``."""
    nominal = design(cfg)
    bridge, values = nominal.bridge, nominal.values
    system = bearings.build(bridge, values, mode="both")
    pinned = [at for support in bridge.supports for at in (linear.dof(support.node, linear.X), linear.dof(support.node, linear.Y))]
    omega, _ = linear.eigen(linear.stiffness(bridge.nodes, bridge.members, bridge.EA), linear.lumped_mass(bridge.masses), fixed=pinned, n_modes=3)
    stress = checks.largest_stress(bridge, system.u_static)
    top = [node for node, chord in enumerate(bridge.chord) if chord == "top"]
    return {
        "bridge": bridge.name, "nodes": bridge.n_nodes, "members": bridge.n_members, "mass_t": 1e-3 * float(bridge.masses.sum()),
        "length_m": float(bridge.nodes[:, 0].max() - bridge.nodes[:, 0].min()),
        "supports": [{"node": support.node, "role": support.role, "x_m": float(bridge.nodes[support.node, 0])} for support in bridge.supports],
        "top_chord_m": [float(bridge.nodes[node, 1]) for node in sorted(top, key=lambda node: bridge.nodes[node, 0])],
        "zero_energy_modes": checks.zero_energy_modes(bridge).zero_modes,
        "deck_line_reversals": checks.reversals(checks.kinks(checks.deck_line(bridge, system.u_static)), resolve=1e-3),
        "dead_load": {"sag_mm": 1e3 * checks.sag(bridge, system.u_static), "largest_stress_mpa": 1e-6 * stress, "share_of_yield": stress / YIELD_S355,
                      "vertical_forces_kn": [1e-3 * edge.f_static for edge in system.vertical],
                      "closings_mm": [1e3 * edge.d_static for edge in system.vertical]},
        "frequencies_hz": {"on_its_bearings": nominal.frequencies_hz.tolist(), "pinned": (omega / (2.0 * np.pi)).tolist()},
        "damping": {"ratio": cfg.damping.ratio, "anchors_hz": list(nominal.rayleigh.anchors_hz),
                    "second_anchor_is_a_multiple": nominal.rayleigh.fallback,
                    "f2_over_f1": float(nominal.frequencies_hz[1] / nominal.frequencies_hz[0]), "alpha": nominal.rayleigh.alpha, "beta": nominal.rayleigh.beta},
        "bearings": {"f_ref_kn": 1e-3 * values.f_ref, "d_ref_mm": 1e3 * values.d_ref, "gap_mm": 1e3 * float(values.gap[0]),
                     "pier_spring_kn_per_mm": 1e-6 * values.k_spring, "spring_at_node": bridge.supports[values.spring_support].node,
                     "stops_at_nodes": [edge.node for edge in system.horizontal if edge.kind == "stop"]},
        "variants": [{"seed": seed, "f1_hz": float(built.frequencies_hz[0]), "f1_shift": built.f1_shift, "alpha": built.rayleigh.alpha,
                      "beta": built.rayleigh.beta} for seed, built in ((seed, make(cfg, seed, nominal)) for seed in cfg.data.variant_seeds)],
    }

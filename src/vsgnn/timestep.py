"""Contact durations by hand, and the model step they ask for.

    rows = timestep.contact_durations(variant)                    # one row per support
    seconds = timestep.impact_duration(mass, speed, f_ref, d_ref, k_sub)
    rows = timestep.landing_durations(variant, speeds=[0.3, 1.0, 2.0])
    met = timestep.meets_rule(hard_landings=8953, too_short=125, min_share=0.98)   # the step rule
    dt = timestep.largest_step({0.002: False, 0.0015: True, 0.001: True})

Two hand calcs, and what each is good for:

- **The linear one**, ``T = pi sqrt(m / k)``: a mass that runs into a linear spring
  stays on it for half a period, whatever its speed. For a touchdown the mass is what the
  bearing carries at rest and the spring is the tangent of its elastomer at rest, in series with
  the piles. For pounding the mass is the whole bridge and the spring is the tangent of the
  buffer at its reference compression, in series with the abutment. On the 2-span as designed
  it gives 47 ms for a touchdown at the pier and 80 ms for pounding.
- **The impact formula of the quadratic law**, :func:`impact_duration`: on ``F_ref (d / d_ref)^2``
  the duration depends on the speed of the impact and falls with its cube root. That is why the
  hard landings measured in the runs (10 to 20 ms) are shorter than the linear hand calc.

The step itself is not taken from either. It is 1.5 ms, chosen on the hard landings measured in
runs (:mod:`vsgnn.survey`). The rule that :func:`meets_rule` holds is about 10 model steps per
hard landing: at least 8 steps for at least 98 % of the hard landings of a bridge.

Units: kg, N, m, s.
"""

from __future__ import annotations

import numpy as np

from vsgnn import bearings, linear

#: Gauss-Legendre points for the integral of :func:`impact_duration`.
_QUADRATURE = np.polynomial.legendre.leggauss(200)


def half_period(mass: float, stiffness: float) -> float:
    """``pi sqrt(m / k)`` [s]: how long a mass stays on a linear spring it runs into."""
    return float(np.pi * np.sqrt(mass / stiffness))


def _in_series(first: float, second: float) -> float:
    return 1.0 / (1.0 / first + 1.0 / second)


def contact_durations(variant) -> list[dict]:
    """The linear hand calc for every support of ``variant``, from the left.

    Per support: ``static_force`` [N] of its vertical bearing and ``tributary_mass`` [kg], that
    force over g; ``node_mass`` [kg], the lumped mass of the support node itself;
    ``touchdown_stiffness`` [N/m], the linear part of that bearing (the tangent of its elastomer
    at rest in series with its piles); ``touchdown_s``; and, where the support has a stop,
    ``pounding_stiffness`` (the tangent of the buffer at its reference compression in series
    with the abutment) and ``pounding_s`` for the whole mass of the bridge. Both are None where
    there is no stop.
    """
    system = bearings.build(variant.bridge, variant.values, mode="both")
    total_mass = float(variant.bridge.masses.sum())
    rows = []
    for support, vertical, horizontal in zip(variant.bridge.supports, system.vertical, system.horizontal):
        mass = vertical.f_static / linear.G
        row = {"support": vertical.support, "node": support.node, "role": support.role,
               "static_force": float(vertical.f_static), "tributary_mass": float(mass),
               "node_mass": float(variant.bridge.masses[support.node]),
               "touchdown_stiffness": float(vertical.k_lin),
               "touchdown_s": half_period(mass, vertical.k_lin),
               "pounding_stiffness": None, "pounding_s": None}
        if horizontal.kind == "stop":
            buffer_tangent = bearings.POLY_EXPONENT * horizontal.f_ref / variant.values.d_ref
            stiffness = _in_series(buffer_tangent, horizontal.k_sub)
            row.update(pounding_stiffness=float(stiffness), pounding_s=half_period(total_mass, stiffness))
        rows.append(row)
    return rows


def impact_duration(mass: float, speed: float, f_ref: float, d_ref: float, k_sub: float = np.inf) -> float:
    """How long [s] a mass that runs into a bearing at ``speed`` [m/s] stays on it, with no other
    force acting: the law ``f_ref (x / d_ref)^2`` on a base that gives way with ``k_sub``.

    The contact ends when the mass is back where it touched, so it lasts twice the time to the
    largest compression, where the bearing and its base hold the kinetic energy. With x the
    compression of the bearing itself and ``c = f_ref / d_ref^2``, the base adds ``c x^2 / k_sub``
    to the closing and the two store ``E(x) = c x^3 / 3 + c^2 x^4 / (2 k_sub)``:

        T = 2 * integral over x from 0 to x_max of (1 + 2 c x / k_sub) / sqrt(v^2 - 2 E(x) / m)

    On a rigid base that is ``2.804 x_max / v`` with ``x_max^3 = 3 m v^2 d_ref^2 / (2 f_ref)``.
    """
    c = f_ref / d_ref**2
    soft = 0.0 if np.isinf(k_sub) else c / k_sub             # [1/m]: the base gives way by soft * x^2

    def stored(x):
        return c * x**3 / 3.0 + 0.5 * c * soft * x**4

    # The largest compression: stored(x_max) = m v^2 / 2. Newton from the rigid answer, which is
    # an upper bound, on a function that rises and curves upwards.
    energy = 0.5 * mass * speed**2
    x_max = (3.0 * energy / c) ** (1.0 / 3.0)
    for _ in range(100):
        step = (stored(x_max) - energy) / (c * x_max**2 + 2.0 * c * soft * x_max**3)
        x_max -= step
        if abs(step) <= 1e-15 * x_max:
            break

    # x = x_max (1 - s^2) takes the square-root singularity at x_max out of the integrand.
    points, weights = _QUADRATURE
    s = 0.5 * (points + 1.0)
    x = x_max * (1.0 - s**2)
    speed_left = np.sqrt(np.clip(speed**2 - 2.0 * stored(x) / mass, 0.0, None))
    integrand = (1.0 + 2.0 * soft * x) * 2.0 * x_max * s / speed_left
    return float(2.0 * 0.5 * np.sum(weights * integrand))


def landing_durations(variant, speeds) -> list[dict]:
    """The impact formula for the vertical bearing of every support of ``variant``, from the
    left, at every landing speed of ``speeds`` [m/s]: how long [s] the landing lasts for the mass
    the bearing carries at rest (``tributary_mass_s``) and for the mass of the support node
    alone (``node_mass_s``). The first is what comes down with the bridge in a slow landing; in
    a fast one only the end of the bridge is stopped at first, which the second stands for. The
    measured hard landings lie between the two."""
    values = variant.values
    rows = []
    for k, hand in enumerate(contact_durations(variant)):
        def lasts(mass: float) -> list[float]:
            return [impact_duration(mass, speed, values.elastomer_f_ref[k], values.d_ref, values.k_sub_vertical[k])
                    for speed in speeds]
        rows.append({"support": hand["support"], "node": hand["node"], "role": hand["role"], "speeds": list(speeds),
                     "tributary_mass_s": lasts(hand["tributary_mass"]), "node_mass_s": lasts(hand["node_mass"])})
    return rows


def meets_rule(hard_landings: int, too_short: int, min_share: float) -> bool:
    """The step rule for one bridge: of its ``hard_landings``, at least the share
    ``min_share`` has enough steps, so at most the rest is ``too_short`` (fewer steps than
    ``time.min_steps_per_contact``). A bridge without a hard landing meets it."""
    return hard_landings == 0 or (hard_landings - too_short) >= min_share * hard_landings


def largest_step(meets: dict[float, bool]) -> float | None:
    """The largest model step [s] among the candidates whose runs meet the rule, or None if
    none does. ``meets`` maps every candidate step to :func:`meets_rule` of the runs at it."""
    return max((dt for dt, met in meets.items() if met), default=None)

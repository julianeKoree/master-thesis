"""Measures that tell whether a bridge definition is a sound pin-jointed truss.

The members are pin-jointed bars. Two questions follow.

Has the truss a mechanism? :func:`zero_energy_modes` counts the motions that strain no bar: a
sound truss, free in the plane, has exactly three.

Does its web carry the load, or does it need rigid joints? A web that needs them shows in three
ways; the 3-span of :mod:`vsgnn.geometry.legacy` shows all three:

- under its own weight the deck line is a sawtooth (:func:`deck_line`, :func:`kinks`,
  :func:`reversals`);
- the sag and the bar forces are several times those of a comparable bridge (:func:`sag`,
  :func:`largest_stress`);
- frame members instead of bars change its frequencies.

The fourth eigenvalue of the stiffness as a share of the largest is not a sign of such a web:
it falls with the length of a bridge whatever its web.

``scripts/figures/simulations.py`` draws the measures.
"""

from __future__ import annotations

from typing import NamedTuple

import numpy as np

from vsgnn import linear

#: An eigenvalue of the stiffness below this share of the largest counts as zero.
ZERO = 1.0e-9


class ZeroEnergy(NamedTuple):
    """The low end of the stiffness spectrum of a truss that is free in the plane."""

    zero_modes: int        # motions that strain no bar: 3 (the rigid-body motions) without a mechanism
    fourth_share: float    # the first eigenvalue above them as a share of the largest; falls with length
    gap: float             # the same eigenvalue over the largest of the zero ones (zero up to rounding)


def zero_energy_modes(bridge) -> ZeroEnergy:
    """How many motions of the unsupported truss strain no bar, and how far above them its
    softest deformation lies."""
    eigenvalues = np.linalg.eigvalsh(linear.stiffness(bridge.nodes, bridge.members, bridge.EA))
    count = int(np.sum(eigenvalues < ZERO * eigenvalues[-1]))
    first = eigenvalues[count]
    return ZeroEnergy(count, float(first / eigenvalues[-1]), float(first / np.abs(eigenvalues[:count]).max()))


def deck_line(bridge, u) -> np.ndarray:
    """Vertical displacement of the bottom-chord nodes, from the left, for displacements ``u``
    (..., 2 n_nodes)."""
    bottom = np.array([node for node, chord in enumerate(bridge.chord) if chord == "bottom"])
    bottom = bottom[np.argsort(bridge.nodes[bottom, 0])]
    return np.asarray(u)[..., linear.dof(bottom, linear.Y)]


def sag(bridge, u) -> float:
    """The largest downward displacement of a deck node [m] for displacements ``u`` (2 n_nodes,)."""
    return float(-deck_line(bridge, u).min())


def largest_stress(bridge, u) -> float:
    """The largest bar stress [Pa] for displacements ``u`` (2 n_nodes,): the force of every bar
    over that bar's own cross-section."""
    forces = linear.bar_forces(bridge.nodes, bridge.members, bridge.EA, u)
    return float(np.abs(forces / bridge.areas).max())


def kinks(line) -> np.ndarray:
    """How far every inner point of ``line`` sits above (+) or below (-) the straight line between
    its two neighbours. Equal spacing is assumed, as on a deck with panels of one length."""
    line = np.asarray(line, dtype=float)
    return line[..., 1:-1] - 0.5 * (line[..., :-2] + line[..., 2:])


def reversals(kinks, resolve: float) -> int:
    """How often the kinks change sign from one to the next, counting only those larger than
    ``resolve``. A line that sags and hogs over long stretches gives a few; a sawtooth gives one
    at every point."""
    kinks = np.asarray(kinks, dtype=float)
    signs = np.sign(kinks[np.abs(kinks) > resolve])
    return int(np.count_nonzero(signs[1:] != signs[:-1]))

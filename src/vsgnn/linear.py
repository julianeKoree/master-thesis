"""Linear reference model in numpy: the pin-jointed truss as matrices.

This module is the independent reference of the package. The OpenSees model and the PyTorch
physics core are both held against it (:mod:`vsgnn.verify`), so it uses neither. Everything is plain small
dense linear algebra.

Conventions
-----------
- Two DOFs per node, ``dof(node, X) = 2 node`` and ``dof(node, Y) = 2 node + 1``.
- The mass matrix is lumped and therefore diagonal: it is passed around as a vector ``m``.
- Displacements are small, so a bar acts along its undeformed direction.
- Time histories are indexed by step: sample k is the state at t = k dt.
- Units: m, N, kg, s, rad/s.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import NamedTuple

import numpy as np
import scipy.linalg

G = 9.80665          # [m/s^2] standard gravity, the one value used in the whole package
X, Y = 0, 1          # direction indices


def dof(node, direction: int):
    """Index of a node's DOF in ``direction`` (:data:`X` or :data:`Y`). Works on arrays of nodes."""
    return 2 * np.asarray(node) + direction


# =========================================================================== #
#  Matrices
# =========================================================================== #
def stiffness(nodes: np.ndarray, members: np.ndarray, EA: np.ndarray) -> np.ndarray:
    """Stiffness matrix (2n, 2n) of the unsupported truss: every bar an axial spring ``EA / L``
    along its undeformed direction."""
    nodes = np.asarray(nodes, dtype=float)
    K = np.zeros((2 * len(nodes), 2 * len(nodes)))
    for (i, j), ea in zip(np.asarray(members), np.asarray(EA, dtype=float)):
        along = nodes[j] - nodes[i]
        length = np.hypot(along[0], along[1])
        cosines = along / length
        k = ea / length * np.outer(cosines, cosines)
        at_i, at_j = [2 * i, 2 * i + 1], [2 * j, 2 * j + 1]
        K[np.ix_(at_i, at_i)] += k
        K[np.ix_(at_j, at_j)] += k
        K[np.ix_(at_i, at_j)] -= k
        K[np.ix_(at_j, at_i)] -= k
    return K


def lumped_mass(masses: np.ndarray) -> np.ndarray:
    """Diagonal of the mass matrix (2n,): each node's mass acts in x and in y."""
    return np.repeat(np.asarray(masses, dtype=float), 2)


def gravity_load(masses: np.ndarray, g: float = G) -> np.ndarray:
    """Dead load (2n,): the weight of each node, downwards."""
    load = np.zeros(2 * len(masses))
    load[Y::2] = -np.asarray(masses, dtype=float) * g
    return load


def bar_forces(nodes: np.ndarray, members: np.ndarray, EA: np.ndarray, u: np.ndarray) -> np.ndarray:
    """Axial force of every bar, tension positive, for displacements ``u`` (..., 2n): ``EA / L``
    times its extension along the undeformed direction. Returns (..., n_members)."""
    nodes, members = np.asarray(nodes, dtype=float), np.asarray(members)
    along = nodes[members[:, 1]] - nodes[members[:, 0]]
    length = np.hypot(along[:, 0], along[:, 1])
    moved = np.asarray(u, dtype=float).reshape(*np.shape(u)[:-1], len(nodes), 2)
    elongation = np.einsum("...mi,mi->...m", moved[..., members[:, 1], :] - moved[..., members[:, 0], :],
                           along / length[:, None])
    return np.asarray(EA, dtype=float) / length * elongation


def _free(n_dof: int, fixed: Sequence[int]) -> np.ndarray:
    return np.setdiff1d(np.arange(n_dof), np.asarray(fixed, dtype=int))


# =========================================================================== #
#  Statics
# =========================================================================== #
def solve_static(K: np.ndarray, load: np.ndarray, fixed: Sequence[int] = ()):
    """Displacements under ``load`` with the DOFs in ``fixed`` held at zero.

    Returns ``(u, reactions)``, both (n_dof,). A reaction is the force the support puts on the
    structure, so ``K u = load + reactions``; it is zero at every free DOF.
    """
    free = _free(len(load), fixed)
    u = np.zeros(len(load))
    u[free] = scipy.linalg.solve(K[np.ix_(free, free)], load[free], assume_a="pos")
    reactions = np.zeros(len(load))
    held = np.asarray(fixed, dtype=int)
    reactions[held] = (K @ u - load)[held]
    return u, reactions


# =========================================================================== #
#  Eigen analysis and Rayleigh damping
# =========================================================================== #
def eigen(K: np.ndarray, m: np.ndarray, fixed: Sequence[int] = (), n_modes: int | None = None):
    """The lowest ``n_modes`` undamped modes of ``K phi = omega^2 M phi`` (all of them if None).

    Returns ``(omega, modes)``: circular frequencies [rad/s], rising, and mode shapes
    (n_dof, n_modes), mass-normalised (``phi^T M phi = 1``) and zero at the fixed DOFs.
    """
    free = _free(len(m), fixed)
    # M is diagonal, so the generalised problem becomes a standard symmetric one in M^(1/2) phi.
    root_m = np.sqrt(m[free])
    eigenvalues, vectors = np.linalg.eigh(K[np.ix_(free, free)] / root_m[:, None] / root_m[None, :])
    keep = slice(None, n_modes)
    modes = np.zeros((len(m), len(eigenvalues[keep])))
    modes[free] = vectors[:, keep] / root_m[:, None]
    return np.sqrt(np.clip(eigenvalues[keep], 0.0, None)), modes


class Rayleigh(NamedTuple):
    """Coefficients of ``C = alpha M + beta K`` and the two frequencies they were fitted at."""

    alpha: float                       # [1/s]
    beta: float                        # [s]
    anchors_hz: tuple[float, float]
    fallback: bool                     # True: the second anchor is a multiple of the first

    def damping_ratio(self, omega):
        """Damping ratio of a mode of circular frequency ``omega`` [rad/s]:
        ``alpha / (2 omega) + beta omega / 2``."""
        return self.alpha / (2.0 * omega) + self.beta * omega / 2.0


def rayleigh(omega: np.ndarray, ratio: float, *, anchor_modes: tuple[int, int],
             anchor_ratio_min: float, anchor_fallback_factor: float,
             fallback: bool | None = None) -> Rayleigh:
    """Rayleigh coefficients that give the damping ratio ``ratio`` at two anchor frequencies.

    The anchors are the modes ``anchor_modes`` (counted from 1) of ``omega``. If those two lie
    closer than ``anchor_ratio_min``, a two-point fit is ill-posed and the second anchor becomes
    ``anchor_fallback_factor`` times the first. The three numbers of the rule have no default
    here: they come from the config group ``damping``. ``fallback`` overrides the test: True or
    False forces one rule, so that a variant can take the rule of its design bridge
    (``damping.anchor_rule_decided_on``).
    """
    first, second = (float(omega[mode - 1]) for mode in anchor_modes)
    if fallback is None:
        fallback = second / first < anchor_ratio_min
    if fallback:
        second = anchor_fallback_factor * first
    alpha = 2.0 * ratio * first * second / (first + second)
    beta = 2.0 * ratio / (first + second)
    return Rayleigh(alpha, beta, (first / (2.0 * np.pi), second / (2.0 * np.pi)), bool(fallback))


# =========================================================================== #
#  Time integration
# =========================================================================== #
class Response(NamedTuple):
    """Displacement, velocity and acceleration histories, each (n_steps, n_dof)."""

    u: np.ndarray
    v: np.ndarray
    a: np.ndarray


def newmark(m: np.ndarray, C: np.ndarray, K: np.ndarray, load: np.ndarray, dt: float,
            u0: np.ndarray | None = None, v0: np.ndarray | None = None,
            a0: np.ndarray | None = None, fixed: Sequence[int] = (),
            gamma: float = 0.5, beta: float = 0.25) -> Response:
    """Newmark integration of ``M a + C v + K u = load`` for a linear system.

    ``load`` is (n_steps, n_dof), row k acting at t = k dt, and the returned histories have the
    same shape: sample 0 is the initial state and sample k the state at t = k dt. The defaults
    ``gamma = 1/2, beta = 1/4`` are the average-acceleration rule, which is unconditionally
    stable and free of numerical damping.

    ``a0`` is the acceleration at t = 0. If it is not given, it follows from equilibrium at
    t = 0. OpenSees starts a transient analysis from zero acceleration instead, so a comparison
    with OpenSees passes ``a0 = 0``. DOFs in ``fixed`` stay at rest.
    """
    load = np.asarray(load, dtype=float)
    n_steps, n_dof = load.shape
    free = _free(n_dof, fixed)
    m_f, C_f, K_f, load_f = m[free], C[np.ix_(free, free)], K[np.ix_(free, free)], load[:, free]

    u = np.zeros((n_steps, len(free)))
    v = np.zeros((n_steps, len(free)))
    a = np.zeros((n_steps, len(free)))
    if u0 is not None:
        u[0] = np.asarray(u0, dtype=float)[free]
    if v0 is not None:
        v[0] = np.asarray(v0, dtype=float)[free]
    if a0 is not None:
        a[0] = np.asarray(a0, dtype=float)[free]
    else:
        a[0] = (load_f[0] - C_f @ v[0] - K_f @ u[0]) / m_f

    # Displacement form: K_eff u_new = load_new + M (...) + C (...), factorised once.
    c_u, c_v, c_a = 1.0 / (beta * dt**2), 1.0 / (beta * dt), 1.0 / (2.0 * beta) - 1.0
    d_u, d_v, d_a = gamma / (beta * dt), gamma / beta - 1.0, dt * (gamma / (2.0 * beta) - 1.0)
    K_eff = scipy.linalg.cho_factor(K_f + d_u * C_f + c_u * np.diag(m_f))

    for k in range(n_steps - 1):
        rhs = (load_f[k + 1]
               + m_f * (c_u * u[k] + c_v * v[k] + c_a * a[k])
               + C_f @ (d_u * u[k] + d_v * v[k] + d_a * a[k]))
        u[k + 1] = scipy.linalg.cho_solve(K_eff, rhs)
        a[k + 1] = c_u * (u[k + 1] - u[k]) - c_v * v[k] - c_a * a[k]
        v[k + 1] = v[k] + dt * ((1.0 - gamma) * a[k] + gamma * a[k + 1])

    full = np.zeros((3, n_steps, n_dof))
    full[:, :, free] = u, v, a
    return Response(*full)

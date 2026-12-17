"""The linear physics core of the hybrid, in PyTorch.

    bridge = physics_core.Structure.of_variant(variant, edges, "as_built")     # or .from_run_file(sample.static, ...)
    core = physics_core.PhysicsCore(bridge, dt, "difference")    # M, C, K; the effective matrix factorised once
    state = core.at_rest()                               # the dead-load state: nothing moves
    state = core.step(state, ground, edge_force)         # one step of Newmark's rule
    history = core.rollout(state, ground, edge_force)    # a whole window; row k is the instant k

What it integrates
------------------
The motion of a bridge about its dead-load state, relative to the ground:

    M a + C v + K u = -M (ground acceleration) + sum over the support edges of scalar x direction

- ``M``: the lumped mass of every joint, in x and in y.
- ``K = K_members + K_bearings``. A member edge is a spring ``EA / L`` along its nominal direction
  whose force is put on the joint the edge points to. That is the edge-wise spring model of the
  PiGGO code (Haywood-Alexander et al.: restoring force along cos and sin, summed at the node),
  written as a matrix. The main graph holds every bar as two edges, so each joint gets its
  side. A support edge is a spring ``k_lin`` to the ground along its own direction: the tangent
  of the bearing at dead load in series with its substructure.
- ``C = alpha M + beta K_members``: Rayleigh damping on the masses and the bars, none on the
  bearings.

Everything is in SI units (m, N, kg, s). The core never sees a normalised number.

The scalar per support edge
---------------------------
``forces`` says what the scalar of a support edge is (``model.hybrid.support_force``).

- ``"difference"``, the baseline: the force of the bearing beyond its linear part, along the
  edge direction. With no scalar at all this is the linear core, with the nonlinearity off.
- ``"real"``, the other value of the switch: the real force of the bearing. The core takes its
  own linear part off, the dead-load force ``f_static`` plus ``k_lin`` times the closing, so
  that what acts is the difference force as before. The closing in that is the one of the step
  being solved, which is an unknown of the step. Moved to the other side of the equation it
  cancels the spring: what is solved is the truss on no bearing springs, loaded by the real
  forces less their dead-load values. No closing is lagged and nothing is iterated. The price
  is that nothing in the core then answers an error in those forces.

Time stepping
-------------
Newmark's average-acceleration rule (gamma 1/2, beta 1/4), solved for the acceleration of the
new step:

    (M + dt/2 C + dt^2/4 K) a_new = load_new - C (v + dt/2 a) - K (u + dt v + dt^2/4 a)

The matrix on the left is factorised once, when the core is made: once per window, since alpha
and beta are estimated per window. The acceleration form is the displacement form of
:func:`vsgnn.linear.newmark` rearranged, and in float64 the two agree to rounding. It was
chosen for float32, in which the models train: its right-hand side holds forces of the size of
the loads, where the displacement form subtracts numbers thousands of times larger. Over a
three-minute linear run in float32 this form ends 3e-5 to 5e-5 away from OpenSees (relative L2
of the displacements; `vsgnn core`).

One step of the core is one model step: the core takes no sub-steps.

Batches
-------
A :class:`Structure` holds one bridge or several, as PyG batches graphs: the joints of all
bridges one after another, with ``batch`` naming the bridge of each. Bridges of different size
are padded inside; the caller sees node tensors only, (n_nodes, 2). Every step is differentiable
with respect to all that the core is given.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import NamedTuple

import numpy as np
import torch
from torch import Tensor

from vsgnn import runfile

#: What the scalar of a support edge can be (see the module text).
FORCES = ("difference", "real")


class State(NamedTuple):
    """The motion of every joint at one instant, each (n_nodes, 2); or a history of it, each
    (n_steps + 1, n_nodes, 2)."""

    u: Tensor   # [m] displacement relative to the ground, from the dead-load position
    v: Tensor   # [m/s] velocity relative to the ground
    a: Tensor   # [m/s^2] acceleration relative to the ground


@dataclass(frozen=True, eq=False)
class Structure:
    """What the core knows of a batch of bridges: graph features, in SI units."""

    mass: Tensor           # (n_nodes,) [kg] lumped mass of every joint
    edge_index: Tensor     # (2, n_edges) member edges, source and destination; every bar in both directions
    stiffness: Tensor      # (n_edges,) [N/m] EA / L of the bar
    cosine: Tensor         # (n_edges, 2) nominal direction of the bar, from source to destination
    support_node: Tensor   # (n_support_edges,) the support node of every support edge
    direction: Tensor      # (n_support_edges, 2) unit vector from the bearing node to the support node
    k_lin: Tensor          # (n_support_edges,) [N/m] stiffness of the linear part (0 for a stop or a free edge)
    f_static: Tensor       # (n_support_edges,) [N] force at dead load
    alpha: Tensor          # (n_graphs,) [1/s] Rayleigh coefficient on the masses
    beta: Tensor           # (n_graphs,) [s] Rayleigh coefficient on the bars
    batch: Tensor          # (n_nodes,) the graph of every joint; the joints of a graph lie together

    def __post_init__(self):
        n_nodes, n_edges, n_supports = len(self.mass), self.edge_index.shape[1], len(self.support_node)
        if self.batch.shape != (n_nodes,) or self.mass.ndim != 1:
            raise ValueError("mass and batch hold one value per joint")
        if self.edge_index.shape[0] != 2 or self.stiffness.shape != (n_edges,) or self.cosine.shape != (n_edges, 2):
            raise ValueError("edge_index is (2, n_edges), and stiffness and cosine hold one value per member edge")
        if not (self.direction.shape == (n_supports, 2) and self.k_lin.shape == (n_supports,)
                and self.f_static.shape == (n_supports,)):
            raise ValueError("direction, k_lin and f_static hold one value per support edge")
        if self.alpha.ndim != 1 or self.beta.shape != self.alpha.shape:
            raise ValueError("alpha and beta hold one value per graph")

    @property
    def n_graphs(self) -> int:
        return len(self.alpha)

    @classmethod
    def of_variant(cls, variant, edges, parameter_source: str, dtype: torch.dtype = torch.float64) -> Structure:
        """The bridge of ``variant`` (:class:`vsgnn.variants.Variant`) on the support edges ``edges``
        (:class:`vsgnn.bearings.SupportEdge`, whose linear parts are the same in every mode).

        ``parameter_source`` as in the config (``graph.parameter_source``): ``as_built`` gives
        the core the masses, the bar stiffnesses and the Rayleigh pair of the variant as built,
        which is stage 1 and what the checks of the core against OpenSees use; ``design`` those
        of its design bridge, stage 2. The support edges are the variant's own either way: as
        built.
        """
        source = _source(parameter_source, as_built=variant, design=variant.design)
        return cls.from_arrays(
            nodes=source.bridge.nodes, members=source.bridge.members, EA=source.bridge.EA, mass=source.bridge.masses,
            support_node=[edge.node for edge in edges], direction=[edge.direction for edge in edges],
            k_lin=[edge.k_lin for edge in edges], f_static=[edge.f_static for edge in edges],
            alpha=source.rayleigh.alpha, beta=source.rayleigh.beta, dtype=dtype)

    @classmethod
    def from_run_file(cls, static: dict, parameter_source: str, dtype: torch.dtype = torch.float64) -> Structure:
        """The structure of a bridge from what a run file says of it (``sample.static`` of
        :func:`vsgnn.dataset.load`), without the code that made the bridge."""
        def of_source(name: str):
            return static[runfile.stored_name(name, parameter_source)]

        return cls.from_arrays(
            nodes=static["bridge/nodes"], members=static["bridge/members"], EA=of_source("bridge/EA"),
            mass=of_source("bridge/mass"), support_node=static["edge/node"], direction=static["edge/direction"],
            k_lin=static["edge/k_lin"], f_static=static["edge/f_static"], alpha=of_source("alpha"),
            beta=of_source("beta"), dtype=dtype)

    @classmethod
    def from_arrays(cls, *, nodes, members, EA, mass, support_node, direction, k_lin, f_static, alpha: float,
                    beta: float, dtype: torch.dtype = torch.float64, device=None) -> Structure:
        """One bridge from plain arrays. ``members`` (n_members, 2) names every bar once; its two
        member edges, their length and their direction come from the joints ``nodes``."""
        nodes = np.asarray(nodes, dtype=float).reshape(-1, 2)
        members = np.asarray(members, dtype=np.int64).reshape(-1, 2)
        length, cosine = bar_geometry(nodes, members)

        def real(values, shape) -> Tensor:
            # A copy: the arrays of a bridge are read-only, which a tensor cannot be.
            return torch.as_tensor(np.array(values, dtype=float).reshape(shape), dtype=dtype, device=device)

        return cls(mass=real(mass, (-1,)),
                   edge_index=torch.as_tensor(np.concatenate([members.T, members.T[::-1]], axis=1), device=device),
                   stiffness=real(np.tile(np.asarray(EA, dtype=float) / length, 2), (-1,)),
                   cosine=real(np.concatenate([cosine, -cosine]), (-1, 2)),
                   support_node=torch.as_tensor(np.array(support_node, dtype=np.int64).reshape(-1), device=device),
                   direction=real(direction, (-1, 2)), k_lin=real(k_lin, (-1,)), f_static=real(f_static, (-1,)),
                   alpha=real(alpha, (1,)), beta=real(beta, (1,)),
                   batch=torch.zeros(len(nodes), dtype=torch.long, device=device))


def bar_geometry(nodes, members) -> tuple[np.ndarray, np.ndarray]:
    """Rest length (n_members,) [m] and nominal direction (n_members, 2), from its first joint to
    its second, of every bar. The joints enter as differences only: where the bridge stands
    plays no part."""
    nodes, members = np.asarray(nodes, dtype=float).reshape(-1, 2), np.asarray(members, dtype=np.int64).reshape(-1, 2)
    along = nodes[members[:, 1]] - nodes[members[:, 0]]
    length = np.hypot(along[:, 0], along[:, 1])
    return length, along / length[:, None]


def _source(parameter_source: str, *, as_built, design):
    """``as_built`` or ``design``, whichever ``parameter_source`` names."""
    if parameter_source not in ("as_built", "design"):
        raise ValueError(f"parameter_source = {parameter_source!r}; expected as_built or design")
    return as_built if parameter_source == "as_built" else design


def join(structures: Sequence[Structure]) -> Structure:
    """Several bridges as one batch: joints, member edges and support edges one after another,
    with the node numbers and the graph numbers shifted, as PyG batches graphs."""
    nodes_before = np.cumsum([0] + [len(one.mass) for one in structures[:-1]]).tolist()
    graphs_before = np.cumsum([0] + [one.n_graphs for one in structures[:-1]]).tolist()

    def joined(name: str, dim: int = 0) -> Tensor:
        return torch.cat([getattr(one, name) for one in structures], dim=dim)

    return Structure(
        mass=joined("mass"), stiffness=joined("stiffness"), cosine=joined("cosine"), direction=joined("direction"),
        k_lin=joined("k_lin"), f_static=joined("f_static"), alpha=joined("alpha"), beta=joined("beta"),
        edge_index=torch.cat([one.edge_index + shift for one, shift in zip(structures, nodes_before)], dim=1),
        support_node=torch.cat([one.support_node + shift for one, shift in zip(structures, nodes_before)]),
        batch=torch.cat([one.batch + shift for one, shift in zip(structures, graphs_before)]))


class PhysicsCore:
    """The linear model of a batch of bridges, ready to be stepped (see the module text).

    ``M``, ``C``, ``K_members`` and ``K_bearings`` are (n_graphs, size, size) with ``size`` the
    DOFs of the largest bridge, in the DOF order of :mod:`vsgnn.linear` (x and y of joint 0,
    then of joint 1, ...). Rows and columns beyond a smaller bridge's own DOFs are zero.
    """

    def __init__(self, structure: Structure, dt: float, forces: str,
                 correction: Callable[[State], State] | None = None):
        if forces not in FORCES:
            raise ValueError(f"forces = {forces!r}; expected one of {', '.join(FORCES)}")
        if not dt > 0.0:
            raise ValueError(f"dt = {dt!r} s; the step has to be positive")
        self.structure, self.dt, self.forces = structure, float(dt), forces
        #: An optional function applied to the state after each step (None: none), for instance the
        #: update of a filter; whatever it returns is the state that goes on.
        self.correction = correction

        s, device = structure, structure.mass.device
        n_nodes, (source, target) = len(s.mass), s.edge_index
        if not torch.equal(torch.sort(source * n_nodes + target).values, torch.sort(target * n_nodes + source).values):
            raise ValueError("the member edges have to come in both directions, every bar as two edges")
        if bool((s.batch[1:] < s.batch[:-1]).any()):
            raise ValueError("the joints of a graph have to lie together in `batch`")

        # Where a joint's two DOFs sit in the padded layout (n_graphs, size).
        counts = torch.bincount(s.batch, minlength=s.n_graphs)
        local = torch.arange(n_nodes, device=device) - (torch.cumsum(counts, 0) - counts)[s.batch]
        self._size = size = 2 * int(counts.max())
        two = torch.arange(2, device=device)
        self._slot = ((s.batch * size + 2 * local)[:, None] + two).reshape(-1)

        def blocks(row_node: Tensor, column_node: Tensor, values: Tensor) -> tuple[Tensor, Tensor]:
            """Flat positions and values of one 2 x 2 block per edge, at (row_node, column_node)."""
            rows = (2 * local[row_node])[:, None, None] + two[None, :, None]
            columns = (2 * local[column_node])[:, None, None] + two[None, None, :]
            return ((s.batch[row_node] * size * size)[:, None, None] + rows * size + columns).reshape(-1), values.reshape(-1)

        def assembled(*parts: tuple[Tensor, Tensor]) -> Tensor:
            zeros = torch.zeros(s.n_graphs * size * size, dtype=s.mass.dtype, device=device)
            return zeros.index_add(0, torch.cat([index for index, _ in parts]),
                                   torch.cat([values for _, values in parts])).view(s.n_graphs, size, size)

        # The force of a bar on the joint its edge points to: EA / L times the extension along
        # the bar, (u_target - u_source) . cosine, back along the cosine.
        bar = s.stiffness[:, None, None] * s.cosine[:, :, None] * s.cosine[:, None, :]
        self.K_members = assembled(blocks(target, target, bar), blocks(target, source, -bar))
        spring = s.k_lin[:, None, None] * s.direction[:, :, None] * s.direction[:, None, :]
        self.K_bearings = assembled(blocks(s.support_node, s.support_node, spring))
        self.M = torch.diag_embed(self._padded(s.mass[:, None].expand(-1, 2)))
        self.C = s.alpha[:, None, None] * self.M + s.beta[:, None, None] * self.K_members

        # With the real bearing force given, the core's own spring force
        # of the new step is taken off both sides, which leaves the bars alone on the left (see
        # the module text).
        self._stiffness = self.K if forces == "difference" else self.K_members
        unused = 1.0 - self._padded(torch.ones(n_nodes, 2, dtype=s.mass.dtype, device=device))
        effective = self.M + 0.5 * self.dt * self.C + 0.25 * self.dt**2 * self._stiffness + torch.diag_embed(unused)
        self._factor = torch.linalg.cholesky(effective)

    @property
    def K(self) -> Tensor:
        """Stiffness of the dead-load tangent model: the bars and the linear parts of the bearings."""
        return self.K_members + self.K_bearings

    def _padded(self, of_nodes: Tensor) -> Tensor:
        """(n_nodes, 2) -> (n_graphs, size)."""
        flat = torch.zeros(self.structure.n_graphs * self._size, dtype=of_nodes.dtype, device=of_nodes.device)
        return flat.index_copy(0, self._slot, of_nodes.reshape(-1)).view(-1, self._size)

    def _of_nodes(self, padded: Tensor) -> Tensor:
        """(n_graphs, size) -> (n_nodes, 2)."""
        return padded.reshape(-1)[self._slot].view(-1, 2)

    def at_rest(self) -> State:
        """The dead-load state: no displacement from it, no velocity, no acceleration. OpenSees
        starts a run like this, with zero acceleration whatever the ground does at t = 0."""
        zeros = torch.zeros(len(self.structure.mass), 2, dtype=self.structure.mass.dtype, device=self.structure.mass.device)
        return State(zeros, zeros.clone(), zeros.clone())

    def closing(self, u: Tensor) -> Tensor:
        """Closing of every support edge for displacements ``u`` (..., n_nodes, 2), beyond its
        closing at dead load: the motion of the support node towards its bearing node, (...,
        n_support_edges)."""
        return -(self.structure.direction * u[..., self.structure.support_node, :]).sum(-1)

    def load(self, ground: Tensor, edge_force: Tensor | None = None) -> Tensor:
        """The load on every joint at one instant [N], (n_nodes, 2): minus its mass times the
        ground acceleration ``ground`` (n_graphs, 2) [m/s^2], and the scalar ``edge_force``
        (n_support_edges,) [N] of every support edge on its support node, along the direction of
        the edge. Under ``real`` the dead-load force of the edge is taken off the scalar: the
        core's own linear part (see the module text). The bearing node of an edge is the ground
        and has no place here."""
        s = self.structure
        if ground.shape != (s.n_graphs, 2):
            raise ValueError(f"ground has to be (n_graphs, 2) = ({s.n_graphs}, 2); got {tuple(ground.shape)}")
        if edge_force is None and self.forces == "real":
            raise ValueError("with forces = 'real' a step needs the real force of every support edge")
        load = -s.mass[:, None] * ground[s.batch]
        if edge_force is not None:
            acting = edge_force if self.forces == "difference" else edge_force - s.f_static
            load = load.index_add(0, s.support_node, acting[:, None] * s.direction)
        return load

    def step(self, state: State, ground: Tensor, edge_force: Tensor | None = None) -> State:
        """One step of ``dt``: from ``state`` to the state one instant later.

        ``ground`` (n_graphs, 2) [m/s^2] is the ground acceleration, horizontal and vertical, and
        ``edge_force`` (n_support_edges,) [N] the scalar of every support edge, both at the new
        instant. Without ``edge_force`` no force acts beyond the linear model's own.
        """
        dt = self.dt
        load = self.load(ground, edge_force)

        # Newmark's rule solved for the acceleration of the new step.
        u_predicted = state.u + dt * state.v + 0.25 * dt * dt * state.a
        v_predicted = state.v + 0.5 * dt * state.a
        resisting = self._stiffness @ self._padded(u_predicted)[..., None] + self.C @ self._padded(v_predicted)[..., None]
        a = self._of_nodes(torch.cholesky_solve(self._padded(load)[..., None] - resisting, self._factor)[..., 0])

        new = State(u_predicted + 0.25 * dt * dt * a, v_predicted + 0.5 * dt * a, a)
        return new if self.correction is None else self.correction(new)

    def rollout(self, start: State, ground: Tensor, edge_force: Tensor | None = None) -> State:
        """Every step of a window, from ``start``.

        ``ground`` (n_steps + 1, n_graphs, 2) and ``edge_force`` (n_steps + 1, n_support_edges)
        are histories as the data set stores them: row k is the instant k, and so is row k of
        what is returned, each (n_steps + 1, n_nodes, 2). Row 0 is ``start``; row 0 of the
        excitation belongs to it and is not used.
        """
        states = [start]
        for k in range(1, len(ground)):
            states.append(self.step(states[-1], ground[k], None if edge_force is None else edge_force[k]))
        return State(*(torch.stack(history) for history in zip(*states)))

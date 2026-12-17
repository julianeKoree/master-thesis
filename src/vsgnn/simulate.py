"""The bridge in OpenSees: a pin-jointed truss on its bearings.

    model = simulate.build_model(variant, mode="both")     # built and settled under its own weight
    run = simulate.run(model, ground, dt=0.002, substeps=1)    # shaken; the histories of the run
    M, C, K = simulate.read_matrices(model)                # instead of a run: to compare with numpy

What the model is
-----------------
- 2 DOF per node, one ``Truss`` element per member with its own EA, lumped masses. No
  bending anywhere.
- Per support edge that carries force, a fixed bearing node at the support node's position and a
  ``zeroLength`` element with the edge's backbone as its law (:mod:`vsgnn.bearings`). The
  element is oriented so that its deformation is the closing ``d`` of the edge and its force the
  force on the support node along the edge direction. A free edge has no element.
- Gravity as a static step with Newton, before anything else.
- Rayleigh damping with the variant's own alpha and beta: alpha on every node mass, beta on the
  members only, on their initial stiffness. The bearings get no beta K.

alpha and beta come from :mod:`vsgnn.variants`, the numpy dead-load tangent model, not from an
eigen analysis here: the F_ref rule (:func:`vsgnn.bearings.design_values`) puts the heaviest
bearing on a breakpoint of its backbone, where the tangent OpenSees reports is a segment slope.

The run
-------
:func:`run` shakes the settled model with a uniform ground acceleration, horizontal and vertical,
using Newmark's average-acceleration rule (gamma 1/2, beta 1/4) and Newton, and records the state
*before* each step: sample k is the state at t = k dt, sample 0 is the dead-load state, and
``ground[k]`` acts at the same t. Displacements are relative to the ground and measured from the
unloaded position; ``u_static`` is stored with them.

OpenSees keeps one model per process. :func:`build_model` wipes whatever was there, so a second
model replaces the first; data generation holds one model per process at a time. A model is run
once: OpenSees has moved on afterwards.

The analysis settings: the gravity step in load control, the banded solver with RCM numbering,
Newmark, the Newton test on the displacement increment, and the fallbacks to KrylovNewton and to
smaller steps. The gravity step converges to 1e-10 m, so that it can be compared with the numpy
state, and the fallbacks are counted by kind.

Tags: node ``n`` of the bridge is OpenSees node ``n + 1`` and member ``e`` is element ``e + 1``.
Bearing nodes and bearing elements are numbered after them.
"""

from __future__ import annotations

import time
from dataclasses import dataclass

import numpy as np
import openseespy.opensees as ops

from vsgnn import bearings, contacts, linear, variants

_UNIT_MODULUS = 1          # material tag: E = 1, so a Truss element of "area" EA has stiffness EA / L
_GRAVITY_STEPS = 10

#: Newton in a transient step: the norm of the last displacement increment [m] and the largest
#: number of iterations. If a step still fails, it is retried with KrylovNewton and then cut
#: into this many smaller steps.
_STEP_TOLERANCE, _STEP_ITERATIONS, _RESCUE_SUBSTEPS = 1.0e-8, 25, 10

#: The settled model OpenSees holds right now, or None once it was run, read or replaced.
_settled: Model | None = None


@dataclass(frozen=True, eq=False)
class Model:
    """The model :func:`build_model` left in OpenSees, settled at dead load."""

    variant: variants.Variant                 # the bridge that was built
    mode: str
    system: bearings.SupportSystem            # its support edges, with the numpy dead-load state
    element_of_edge: tuple[int | None, ...]   # zero-length element of every edge; None for a free edge
    u_static: np.ndarray                      # (2 n_nodes,) [m] dead-load displacement found by OpenSees
    static_closing: np.ndarray                # (n_edges,) [m] closing of every edge at dead load
    static_force: np.ndarray                  # (n_edges,) [N] force of every edge at dead load

    @property
    def n_nodes(self) -> int:
        return self.variant.bridge.n_nodes


@dataclass(frozen=True, eq=False)
class Run:
    """The histories of one run. Sample k is the state at t = k dt."""

    dt: float                       # [s] the model step
    disp: np.ndarray                # (n_steps, n_nodes, 2) [m] relative to the ground, from the unloaded position
    vel: np.ndarray                 # (n_steps, n_nodes, 2) [m/s] relative to the ground
    accel: np.ndarray               # (n_steps, n_nodes, 2) [m/s^2] relative to the ground
    accel_total: np.ndarray         # (n_steps, n_nodes, 2) [m/s^2] accel + ground: what an accelerometer measures
    ground: np.ndarray              # (n_steps, 2) [m/s^2] the excitation, horizontal and vertical
    closing: np.ndarray             # (n_steps, n_edges) [m] relative displacement of every bearing
    closing_rate: np.ndarray        # (n_steps, n_edges) [m/s] and its rate
    force: np.ndarray               # (n_steps, n_edges) [N] force of every bearing on its support node
    state: np.ndarray               # (n_steps, n_edges) int8: bearings.OPEN, CLOSED or LIFTED
    difference_force: np.ndarray    # (n_steps, n_edges) [N] force minus the edge's linear part
    u_static: np.ndarray            # (n_nodes, 2) [m] the dead-load displacement, which is also disp[0]
    contacts: tuple[contacts.Episode, ...]   # the contact log
    solver: dict                    # steps; fallbacks = steps rescued by krylov + by substepped; wall_s

    @property
    def n_steps(self) -> int:
        return len(self.disp)

    @property
    def time(self) -> np.ndarray:
        """Time of every sample [s]."""
        return np.arange(self.n_steps) * self.dt


# =========================================================================== #
#  Building
# =========================================================================== #
def build_truss(bridge) -> None:
    """Wipe OpenSees and build the bars and the masses of ``bridge``, with no support at all."""
    global _settled
    _settled = None
    ops.wipe()
    ops.model("basic", "-ndm", 2, "-ndf", 2)
    for node, (x, y) in enumerate(bridge.nodes):
        ops.node(node + 1, float(x), float(y))
    ops.uniaxialMaterial("Elastic", _UNIT_MODULUS, 1.0)
    for member, ((i, j), ea) in enumerate(zip(bridge.members, bridge.EA)):
        # -doRayleigh 1: a Truss element takes part in Rayleigh damping only when told to.
        ops.element("Truss", member + 1, int(i) + 1, int(j) + 1, float(ea), _UNIT_MODULUS, "-doRayleigh", 1)
    for node, mass in enumerate(bridge.masses):
        ops.mass(node + 1, float(mass), float(mass))


def _build_bearings(bridge, system: bearings.SupportSystem) -> tuple[int | None, ...]:
    """A fixed bearing node and a zero-length element for every support edge that carries force."""
    tags = []
    for k, edge in enumerate(system.edges):
        if edge.kind == "free":
            tags.append(None)
            continue
        support = edge.node + 1
        bearing = bridge.n_nodes + k + 1
        element = material = bridge.n_members + k + 1
        ops.node(bearing, *map(float, bridge.nodes[edge.node]))
        ops.fix(bearing, 1, 1)
        ops.uniaxialMaterial("ElasticMultiLinear", material, "-strain", *edge.backbone.d.tolist(),
                             "-stress", *edge.backbone.force_points.tolist())
        # The element deforms by u(second node) - u(first node) along a global axis, and the
        # bearing node does not move. With the support node first that is minus the support's
        # displacement, the closing of an edge that points along +x or +y. Only the right
        # abutment's horizontal edge points along -x, so there the bearing node comes first.
        first, second = (bearing, support) if edge.direction[0] < 0 else (support, bearing)
        ops.element("zeroLength", element, first, second, "-mat", material,
                    "-dir", 1 if edge.axis == "horizontal" else 2)
        tags.append(element)
    return tuple(tags)


def _settle_under_gravity(bridge) -> None:
    """Static step with the weight of every node, Newton on the bearing laws."""
    ops.timeSeries("Linear", 1)
    ops.pattern("Plain", 1, 1)
    for node, mass in enumerate(bridge.masses):
        ops.load(node + 1, 0.0, -float(mass) * linear.G)
    ops.system("BandGeneral")
    ops.numberer("RCM")
    ops.constraints("Plain")
    ops.integrator("LoadControl", 1.0 / _GRAVITY_STEPS)
    ops.test("NormDispIncr", 1.0e-10, 50)
    ops.algorithm("Newton")
    ops.analysis("Static")
    if ops.analyze(_GRAVITY_STEPS) != 0:
        raise RuntimeError(f"the gravity step of {bridge.name} did not converge")
    ops.loadConst("-time", 0.0)
    ops.wipeAnalysis()


def _element_state(element_of_edge) -> tuple[np.ndarray, np.ndarray]:
    """Deformation [m] and force [N] of the bearing elements in the current state of OpenSees,
    each (n_edges,). By the orientation of the elements these are the closing of the edge and
    its force on the support node. A free edge has no element: its force is zero and its
    closing is left as NaN for the caller to fill from the displacements."""
    closing = np.full(len(element_of_edge), np.nan)
    force = np.zeros(len(element_of_edge))
    for k, tag in enumerate(element_of_edge):
        if tag is not None:
            closing[k] = ops.basicDeformation(tag)[0]
            force[k] = ops.basicForce(tag)[0]
    return closing, force


def _node_displacements(n_nodes: int) -> np.ndarray:
    """Displacement of the bridge's nodes in the current state of OpenSees, (2 n_nodes,)."""
    return np.array([ops.nodeDisp(node + 1) for node in range(n_nodes)]).ravel()


def build_model(variant: variants.Variant, mode: str) -> Model:
    """Build ``variant`` in OpenSees in ``mode`` (``horizontal | vertical | both``, or
    ``linear``, which is for checks only), settle it under its own weight and switch on its Rayleigh damping.
    Whatever model OpenSees held before is gone."""
    bridge = variant.bridge
    system = bearings.build(bridge, variant.values, mode)      # refuses an unknown mode

    build_truss(bridge)
    element_of_edge = _build_bearings(bridge, system)
    _settle_under_gravity(bridge)

    u_static = _node_displacements(bridge.n_nodes)
    closing, force = _element_state(element_of_edge)
    for k, edge in enumerate(system.edges):
        if element_of_edge[k] is None:
            closing[k] = edge.closing(u_static)

    # Alpha on all nodes of the bridge and beta on the member elements only. A
    # region made of the members sets beta on them and alpha on the nodes they connect, which are
    # all nodes of the bridge. The third coefficient is the one that acts on the initial stiffness.
    # Alpha and beta are the variant's own, from the numpy tangent model, not
    # from an eigen analysis of this model.
    ops.region(1, "-ele", *range(1, bridge.n_members + 1),
               "-rayleigh", float(variant.rayleigh.alpha), 0.0, float(variant.rayleigh.beta), 0.0)

    u_static.setflags(write=False)
    closing.setflags(write=False)
    force.setflags(write=False)
    global _settled
    _settled = Model(variant=variant, mode=mode, system=system, element_of_edge=element_of_edge,
                     u_static=u_static, static_closing=closing, static_force=force)
    return _settled


def _take_settled(model: Model) -> None:
    """Make sure ``model`` is the settled model OpenSees holds, and mark it as used."""
    global _settled
    held = [tag for tag in model.element_of_edge if tag is not None]
    if model is not _settled or len(ops.getNodeTags()) != model.n_nodes + len(held):
        raise RuntimeError("this model is not the settled model OpenSees holds (it was run or read, another "
                           "one was built since, or OpenSees was wiped): call build_model again")
    _settled = None


# =========================================================================== #
#  Running
# =========================================================================== #
def _advance(dt: float, fallbacks: dict) -> bool:
    """One Newmark step of ``dt``. If Newton fails, retry with KrylovNewton and then with smaller
    steps. ``fallbacks`` counts the steps each of them rescued."""
    if ops.analyze(1, dt) == 0:
        return True
    ops.algorithm("KrylovNewton")
    converged = ops.analyze(1, dt) == 0
    ops.algorithm("Newton")
    if converged:
        fallbacks["krylov"] += 1
        return True
    if all(ops.analyze(1, dt / _RESCUE_SUBSTEPS) == 0 for _ in range(_RESCUE_SUBSTEPS)):
        fallbacks["substepped"] += 1
        return True
    return False


def run(model: Model, ground: np.ndarray, dt: float, substeps: int) -> Run:
    """Shake the settled ``model`` and record it.

    ``ground`` is the ground acceleration (n_steps, 2) [m/s^2], horizontal and vertical, sampled
    every ``dt`` [s], the model step. OpenSees takes ``substeps`` steps per model step
    (``time.sim_substeps``), with the ground motion interpolated linearly in between.
    The run has as many samples as ``ground``.
    """
    ground = np.asarray(ground, dtype=float)
    if ground.ndim != 2 or ground.shape[1] != 2:
        raise ValueError(f"ground has to be (n_steps, 2), horizontal and vertical; got {ground.shape}")
    _take_settled(model)

    n_steps, n_nodes, edges = len(ground), model.n_nodes, model.system.edges
    for direction, series in ((1, 2), (2, 3)):        # x and y; time series and pattern 1 are gravity
        # One sample more than the run needs, a repeat of the last. OpenSees returns 0 beyond the
        # end of a Path series, and the summed time of the last step can land a rounding error
        # beyond it: the last sample would then be computed without ground acceleration.
        values = ground[:, direction - 1].tolist()
        ops.timeSeries("Path", series, "-dt", float(dt), "-values", *values, values[-1])
        ops.pattern("UniformExcitation", series, direction, "-accel", series)
    ops.system("BandGeneral")
    ops.numberer("RCM")
    ops.constraints("Plain")
    ops.test("NormDispIncr", _STEP_TOLERANCE, _STEP_ITERATIONS)
    ops.algorithm("Newton")
    ops.integrator("Newmark", 0.5, 0.25)              # average acceleration
    ops.analysis("Transient")

    # Displacements are recorded from the unloaded position, relative to the
    # ground, and the dead-load state is returned with them as u_static.
    disp, vel, accel = (np.zeros((n_steps, n_nodes, 2)) for _ in range(3))
    force = np.zeros((n_steps, len(edges)))
    fallbacks = {"krylov": 0, "substepped": 0}
    started = time.perf_counter()
    for k in range(n_steps):
        # The state is recorded before the step, so sample k is the state at t = k dt.
        for node in range(n_nodes):
            disp[k, node] = ops.nodeDisp(node + 1)
            vel[k, node] = ops.nodeVel(node + 1)
            accel[k, node] = ops.nodeAccel(node + 1)
        force[k] = _element_state(model.element_of_edge)[1]
        # One OpenSees step per model step unless `substeps` says otherwise.
        if k < n_steps - 1 and not all(_advance(dt / substeps, fallbacks) for _ in range(substeps)):
            raise RuntimeError(f"the run failed at step {k} (t = {k * dt:.4f} s) and no fallback converged")
    wall_s = time.perf_counter() - started
    ops.wipeAnalysis()

    flat_disp, flat_vel = disp.reshape(n_steps, -1), vel.reshape(n_steps, -1)
    closing = np.stack([edge.closing(flat_disp) for edge in edges], axis=1)
    closing_rate = np.stack([edge.closing(flat_vel) for edge in edges], axis=1)
    state = np.stack([edge.state(closing[:, k]) for k, edge in enumerate(edges)], axis=1).astype(np.int8)
    # Against this bridge's own linear part, along the edge direction.
    difference = np.stack([force[:, k] - edge.linear_part(closing[:, k]) for k, edge in enumerate(edges)], axis=1)
    log = contacts.episodes([edge.kind for edge in edges], state, closing, force)
    return Run(dt=float(dt), disp=disp, vel=vel, accel=accel, accel_total=accel + ground[:, None, :],
               ground=ground, closing=closing, closing_rate=closing_rate, force=force, state=state,
               difference_force=difference, u_static=model.u_static.reshape(-1, 2), contacts=tuple(log),
               solver={"steps": n_steps - 1, "fallbacks": sum(fallbacks.values()), **fallbacks, "wall_s": wall_s})


# =========================================================================== #
#  Reading the model
# =========================================================================== #
def frequencies(n_modes: int) -> np.ndarray:
    """The lowest ``n_modes`` natural frequencies [Hz] of the model OpenSees holds, at the
    tangent of its current state."""
    return np.sqrt(np.array(ops.eigen(n_modes))) / (2.0 * np.pi)


def read_matrices(model: Model) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """``(M, C, K)`` of the model at its current state, each (2 n_nodes, 2 n_nodes), in the DOF
    order of :mod:`vsgnn.linear`.

    For checks (:mod:`vsgnn.verify`). It replaces the analysis objects, so the model cannot be
    run afterwards.
    """
    _take_settled(model)
    ops.wipeAnalysis()
    ops.system("FullGeneral")
    ops.numberer("Plain")
    ops.constraints("Plain")
    ops.algorithm("Linear")
    ops.integrator("GimmeMCK", 1.0, 0.0, 0.0)
    ops.analysis("Transient")

    def assembled(mass: float, damping: float, stiffness: float) -> np.ndarray:
        ops.integrator("GimmeMCK", mass, damping, stiffness)
        ops.analyze(1, 0.0)
        size = ops.systemSize()
        return np.array(ops.printA("-ret")).reshape(size, size)

    matrices = [assembled(1.0, 0.0, 0.0), assembled(0.0, 1.0, 0.0), assembled(0.0, 0.0, 1.0)]
    equation = np.array([ops.nodeDOFs(node + 1) for node in range(model.n_nodes)]).ravel()
    ops.wipeAnalysis()
    return tuple(matrix[np.ix_(equation, equation)] for matrix in matrices)

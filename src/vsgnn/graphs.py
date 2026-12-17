"""Graphs and features: what a model is given of a bridge at one step.

    features = graphs.Features(cfg, norm)                 # which inputs a model of this config gets, and their scales
    graph = features.graph(sample.static, sensor_nodes)   # the two graphs of one bridge, with all that stays the same
    batch = graphs.join([graph, another])                 # several bridges as one batch
    live = features.live(sample, step)                    # what changes: the state and the measurements of one step
    inputs = features.assemble(batch, live)               # the inputs of the message passing, normalised
    bridge = graph.structure(alpha, beta)                 # the same bridge for the physics core, in SI units

``Features.assemble`` is the one function that turns a state into model inputs. Training calls
it with the true state of stored units (:meth:`vsgnn.rollout.Histories.live`) and a rollout with
the model's own estimates, so the two cannot drift apart.

The two graphs
--------------
- The **main graph**: a joint per node of the truss, and two member edges per bar, one each way.
- The **support graph**: two bearing nodes per support, one below it and one beside it (on the
  outside at an abutment). A bearing node has exactly one edge, its support edge, which leads to
  its support node: the force of a bearing acts on that joint, along the edge.

What is given
-------------
``Features.columns`` names every column. Step ``k`` is the step being estimated. A model may use
what was measured up to and including ``k``, and its own state up to ``k - 1``. The
hybrid is given one thing of step ``k`` itself: how far every bearing has closed.

- **A joint:** its mass; whether it carries a sensor; if it does, its total acceleration at the
  steps ``model.temporal_pool`` selects (:func:`lags`), and zero otherwise; and its own
  displacement history, relative to the ground and from the dead-load position: its
  displacement after each of its last ``data.history`` steps, or, with
  ``graph.state_history: increments``, the last of them and its last ``data.history``
  increments. With ``graph.hop_distance`` how near it is to an abutment and to a pier.
- **A member edge:** rest length, nominal cos and sin, EA, EA over length, and the member group.
  With ``graph.live_edge_features`` how far its two ends have moved apart along and across the
  bar, and how fast along it.
- **A bearing node:** the kind of its bearing and, where it has them, its gap, the stiffness of
  its linear part, its force scale and the stiffness of its substructure.
- **A support edge:** its direction, and the signed distance to contact of its bearing:
  zero where contact starts and the nonlinear force sets in (an elastomer's lift-off point, a
  stop's touching point), positive when pressed in, negative when open by that much. With
  ``graph.closing_from: unloaded`` or ``dead_load`` the closing of the bearing in its place:
  how far the support node sits towards the bearing node from the unloaded position, or how
  far it has moved since the dead-load state. The black box is given it of step ``k - 1``,
  from its own state. The hybrid is given it of step ``k``, the step being solved: the
  true one in training, its own estimate in a rollout (``Live.closing``). With
  ``graph.live_bearing_state`` the gap that is left and two contact flags, of step ``k - 1``.
  For the hybrid alone the real force of the bearing at ``k - 1``, relative to its dead load.
- **Globals** (``graph.globals``): the Rayleigh alpha and beta of the parameter source, and the
  ground acceleration at ``k``.

No coordinate is an input: the joints enter as differences only (bar lengths and directions),
so the same weights run on the 1-, the 2- and the 3-span.

Masses, EA and the Rayleigh pair are the variant's own or the design bridge's
(``graph.parameter_source``: stage 1 and stage 2), and so are the bearing values
(``graph.bearing_source``; as built in both stages). Every number is normalised by the
normaliser, with the scale of its quantity (:class:`vsgnn.dataset.Normaliser`); directions,
flags and one-hots are not scaled. What the physics core needs it gets in SI units from the
same graph (``Graph.core``).
"""

from __future__ import annotations

import dataclasses
from collections.abc import Sequence
from dataclasses import dataclass
from typing import NamedTuple

import numpy as np
import torch
from torch import Tensor

from vsgnn import bearings, runfile
from vsgnn.models import physics_core

#: What the features of a bridge are the features of: its joints, bearing nodes, member edges and
#: support edges, and the bridge as a whole. The fields of :class:`Graph` and :class:`Inputs`
#: that hold them, and the keys of ``Features.columns`` and ``Features.groups``.
PARTS = ("joint", "bearing", "member", "support", "globals")

#: The kinds of bearing a bearing node can be (``edge/kind`` of a run file), in the order of their columns.
KINDS = ("elastomer", "linear", "spring", "stop", "free")

#: The member groups of a bar (``bridge/member_group``) in the order of their columns, and their column names.
MEMBER_GROUPS = {"bottom_chord": "bottom chord", "top_chord": "top chord", "diagonal": "web"}

#: What `model.temporal_pool` selects of the acceleration a sensor measured: dense the last 10
#: steps, sparse 10 samples about 100 ms apart.
DENSE_STEPS, SPARSE_SAMPLES, SPARSE_SPACING_S = 10, 10, 0.1


# =========================================================================== #
#  Small pieces
# =========================================================================== #
def edges_to_a_bearing(bridge) -> np.ndarray:
    """How many edges lie between every joint of ``bridge`` and the nearest bearing node,
    (n_nodes,) of int: the bars to the nearest support node, and the one support edge of a
    bearing node. What a bearing node holds needs that many layers of local message passing
    (``model.layers``) to reach the joint."""
    return hop_distance(bridge.n_nodes, bridge.members, [support.node for support in bridge.supports]) + 1


def hop_distance(n_nodes: int, members: np.ndarray, sources: Sequence[int]) -> np.ndarray:
    """How many bars lie between every joint and the nearest of ``sources``, (n_nodes,) of int:
    0 for a source itself, -1 for a joint no bar leads to. ``members`` (n_members, 2) names
    every bar once."""
    hops = np.full(n_nodes, -1)
    hops[np.asarray(sources, dtype=int)] = 0
    members = np.asarray(members, dtype=int).reshape(-1, 2)
    for distance in range(1, n_nodes):
        reached = hops >= 0
        # A bar with one end reached and the other not carries the front one joint further.
        onwards = np.concatenate([members[reached[members[:, 0]] & ~reached[members[:, 1]], 1],
                                  members[reached[members[:, 1]] & ~reached[members[:, 0]], 0]])
        if len(onwards) == 0:
            break
        hops[onwards] = distance
    return hops


def lags(temporal_pool: str, dt: float) -> tuple[int, ...]:
    """The steps back from the step being estimated at which the acceleration of a sensor is
    given, rising from 0 (``model.temporal_pool``): `off` the step itself; `dense` the last 10
    steps; `sparse` 10 samples about 100 ms apart; `multiscale` both."""
    dense = tuple(range(DENSE_STEPS))
    apart = max(1, int(round(SPARSE_SPACING_S / dt)))
    sparse = tuple(apart * k for k in range(SPARSE_SAMPLES))
    chosen = {"off": (0,), "dense": dense, "sparse": sparse, "multiscale": tuple(sorted({*dense, *sparse}))}
    if temporal_pool not in chosen:
        raise ValueError(f"temporal_pool = {temporal_pool!r}; expected one of {', '.join(chosen)}")
    return chosen[temporal_pool]


def closing(direction, support_node, u):
    """How far the support node of every support edge has moved towards its bearing node under
    the displacements ``u`` [m], (..., n_support_edges). For ``u`` from the unloaded position
    that is the closing ``d`` of :mod:`vsgnn.bearings`; for ``u`` from the dead-load position,
    as a model has them, it is the closing beyond the closing at dead load. ``u`` is (...,
    n_joints, 2), ``direction`` (n_support_edges, 2) the unit vectors from bearing node to
    support node. Arrays or tensors."""
    return -(direction * u[..., support_node, :]).sum(-1)


def member_motion(index, cosine, u):
    """How far the two ends of every member edge have moved apart [m], each (..., n_edges):
    along the nominal direction of the bar (its extension) and across it (its transverse offset,
    positive to the left of the direction). ``index`` (2, n_edges) names the two joints of every
    edge, ``cosine`` (n_edges, 2) its direction from the first to the second, ``u`` (...,
    n_joints, 2) the displacements. Given velocities, the first is the extension rate. Both
    edges of a bar give the same two numbers. Arrays or tensors."""
    apart = u[..., index[1], :] - u[..., index[0], :]
    return (apart * cosine).sum(-1), apart[..., 1] * cosine[..., 0] - apart[..., 0] * cosine[..., 1]


# =========================================================================== #
#  What goes in and what comes out
# =========================================================================== #
class Group(NamedTuple):
    """Columns of the features that belong together."""

    what: str                       # in words
    columns: tuple[str, ...]        # their names, in order
    live: bool                      # whether they change from step to step, or stay the same over a run
    scales: tuple[str, ...] = ()    # the quantities of the normaliser they are scaled by; none for a flag, a
    #                                 direction or a one-hot


class Live(NamedTuple):
    """What changes from step to step, in SI units, when step ``k`` is estimated."""

    state: Tensor                   # (n_joints, H + 1, 2) [m] the displacements of steps k-1, k-2, ..., k-1-H, relative
    #                                 to the ground and from the dead-load position: the model's own, or the true
    #                                 ones. The ends of the last H steps, and the start of the first of them
    acceleration: Tensor            # (n_joints, n_lags, 2) [m/s^2] total acceleration at the steps k - lag. Given for
    #                                 every joint; only that of a sensor node reaches a model
    ground: Tensor                  # (n_graphs, 2) [m/s^2] ground acceleration at step k, horizontal and vertical
    bearing_force: Tensor | None    # (n_support_edges,) [N] real force of every bearing at step k-1, less its force
    #                                 at dead load; for the hybrid, None for the black box
    closing: Tensor | None = None   # (n_support_edges,) [m] how far every bearing has closed at step k itself, beyond
    #                                 its closing at dead load: the true one, or the model's own estimate of the
    #                                 step it is solving; for the hybrid, None for the black box


class Inputs(NamedTuple):
    """The inputs of a model for one step: the features of both graphs, normalised, and the graphs."""

    joint: Tensor           # (n_joints, ·)
    bearing: Tensor         # (n_bearing_nodes, ·)
    member: Tensor          # (n_member_edges, ·)
    support: Tensor         # (n_bearing_nodes, ·): the one edge of every bearing node
    globals: Tensor         # (n_graphs, ·)
    member_index: Tensor    # (2, n_member_edges) the two joints of every member edge, from and to
    support_node: Tensor    # (n_bearing_nodes,) the support node of every bearing node: the joint its one edge leads to
    joint_graph: Tensor     # (n_joints,) the graph of every joint
    bearing_graph: Tensor   # (n_bearing_nodes,) the graph of every bearing node
    sensor: Tensor          # (n_joints,) bool: the joints that carry a sensor


@dataclass(frozen=True, eq=False)
class Graph:
    """The two graphs of one bridge, or of several as one batch, with all that stays the same
    over a run: the static features, normalised, and the bridge in SI units."""

    core: physics_core.Structure    # the bridge for the physics core: masses, member edges and support edges, with the
    #                                 Rayleigh pair of the parameter source, which is what a model is given
    sensor: Tensor                  # (n_joints,) bool: the joints that carry a sensor
    joint: Tensor                   # the static columns of every joint, bearing node, member edge, support edge and graph
    bearing: Tensor
    member: Tensor
    support: Tensor
    globals: Tensor
    d_static: Tensor                # (n_bearing_nodes,) [m] closing of every bearing at dead load
    gap: Tensor                     # (n_bearing_nodes,) [m] gap of a stop; 0 for every other bearing
    lifts: Tensor                   # (n_bearing_nodes,) bool: an elastomer, which can lift off
    stops: Tensor                   # (n_bearing_nodes,) bool: a stop, which can close
    features: Features              # what made it; the graphs of one batch share it

    @property
    def n_joints(self) -> int:
        return len(self.core.mass)

    @property
    def n_member_edges(self) -> int:
        return self.core.edge_index.shape[1]

    @property
    def n_bearing_nodes(self) -> int:
        return len(self.core.support_node)

    @property
    def n_graphs(self) -> int:
        return self.core.n_graphs

    @property
    def member_index(self) -> Tensor:
        """(2, n_member_edges): the two joints of every member edge, every bar in both directions."""
        return self.core.edge_index

    @property
    def support_node(self) -> Tensor:
        """(n_bearing_nodes,): the support node of every bearing node, where its one edge leads."""
        return self.core.support_node

    @property
    def joint_graph(self) -> Tensor:
        return self.core.batch

    @property
    def bearing_graph(self) -> Tensor:
        return self.core.batch[self.core.support_node]

    def structure(self, alpha, beta) -> physics_core.Structure:
        """The bridge for the physics core with the Rayleigh pair ``alpha`` and ``beta`` in the
        place of its own, one value per graph: the pair a model estimated (in stage 2)."""
        dtype = self.core.mass.dtype
        return dataclasses.replace(self.core, alpha=torch.as_tensor(alpha, dtype=dtype).reshape(-1),
                                   beta=torch.as_tensor(beta, dtype=dtype).reshape(-1))


def join(graphs: Sequence[Graph]) -> Graph:
    """Several bridges as one batch, as PyG batches graphs: joints, bearing nodes and edges one
    after another, the joint numbers and the graph numbers shifted. All of them have to come
    from one :class:`Features`."""
    made_by = graphs[0].features
    if any(graph.features is not made_by for graph in graphs):
        raise ValueError("the graphs of one batch have to have the same features: all made by one Features")

    def joined(name: str) -> Tensor:
        return torch.cat([getattr(graph, name) for graph in graphs])

    return Graph(core=physics_core.join([graph.core for graph in graphs]), features=made_by,
                 **{name: joined(name) for name in (*PARTS, "sensor", "d_static", "gap", "lifts", "stops")})


class Stack:
    """The graphs of one bridge in several versions (its design and its variants: the same
    joints, bars and supports), stacked, so that a batch of them, in any order and with repeats,
    is made by indexing and not by joining graphs one at a time: the batches of a training
    loop, the events of a rollout.

        stack = graphs.Stack([features.graph(static, sensor_nodes) for static in versions])
        batch = stack.take([0, 3, 3, 1])                    # graphs.join of those four

    ``device`` is where the stack lives; ``dtype`` the precision of the SI values of the bridge
    (the default leaves them as they are; the Metal backend needs float32). The features keep
    the precision they were made in."""

    _OF_A_GRAPH = (*PARTS, "sensor", "d_static", "gap", "lifts", "stops")
    _OF_ITS_CORE = ("mass", "stiffness", "cosine", "direction", "k_lin", "f_static", "alpha", "beta")
    _IN_SI_UNITS = ("d_static", "gap", *_OF_ITS_CORE)

    def __init__(self, graphs: Sequence[Graph], device: torch.device | str | None = None, dtype: torch.dtype | None = None):
        if not graphs:
            raise ValueError("a stack holds at least one graph")
        first = graphs[0]
        if any(graph.features is not first.features for graph in graphs):
            raise ValueError("the graphs of one stack have to have the same features: all made by one Features")
        for graph in graphs:
            if graph.n_graphs != 1 or graph.n_joints != first.n_joints or not (
                    torch.equal(graph.member_index, first.member_index) and torch.equal(graph.support_node, first.support_node)):
                raise ValueError("a stack holds single graphs of the same bridge: the same joints, bars and supports in every version")

        def stacked(name: str, values: Sequence[Tensor]) -> Tensor:
            return torch.stack(list(values)).to(device=device, dtype=dtype if name in self._IN_SI_UNITS else None)

        self.features = first.features
        self.n_joints = first.n_joints
        self._of_a_graph = {name: stacked(name, [getattr(graph, name) for graph in graphs]) for name in self._OF_A_GRAPH}
        self._of_its_core = {name: stacked(name, [getattr(graph.core, name) for graph in graphs]) for name in self._OF_ITS_CORE}
        self._member_index, self._support_node = first.member_index.to(device), first.support_node.to(device)

    def __len__(self) -> int:
        return len(self._of_a_graph["sensor"])

    def to(self, device: torch.device | str, dtype: torch.dtype | None = None) -> Stack:
        """The same stack on ``device``, its SI values in ``dtype`` (default: as they are)."""
        moved = object.__new__(Stack)
        moved.features, moved.n_joints = self.features, self.n_joints
        for name in ("_of_a_graph", "_of_its_core"):
            setattr(moved, name, {key: values.to(device=device, dtype=dtype if key in self._IN_SI_UNITS else None)
                                  for key, values in getattr(self, name).items()})
        moved._member_index, moved._support_node = self._member_index.to(device), self._support_node.to(device)
        return moved

    def take(self, index) -> Graph:
        """The batch of the graphs ``index`` names, one after another, as :func:`join` makes it."""
        device = self._member_index.device
        index = torch.as_tensor(index, dtype=torch.long, device=device)
        first_joint = torch.arange(len(index), device=device) * self.n_joints      # of every graph of the batch
        core = physics_core.Structure(
            edge_index=(self._member_index[:, None, :] + first_joint[None, :, None]).reshape(2, -1),
            support_node=(self._support_node[None, :] + first_joint[:, None]).reshape(-1),
            batch=torch.arange(len(index), device=device).repeat_interleave(self.n_joints),
            **{name: values[index].flatten(0, 1) for name, values in self._of_its_core.items()})
        return Graph(core=core, features=self.features, **{name: values[index].flatten(0, 1) for name, values in self._of_a_graph.items()})


# =========================================================================== #
#  The features of a config
# =========================================================================== #
class Features:
    """Which inputs a model of the config ``cfg`` is given, and how they are made from a bridge
    and a state. ``norm`` holds the scale of every quantity (:class:`vsgnn.dataset.Normaliser`);
    the features come out in ``dtype``.

    ``columns`` names every column, per part of :data:`PARTS`, and ``groups`` says which of
    them belong together, which change from step to step and which scales they are on.
    ``lags`` are the steps back at which the acceleration of a sensor is given and ``history``
    the number of steps of its own state a joint is given.
    """

    def __init__(self, cfg, norm, dtype: torch.dtype = torch.float32):
        # One object per config and normaliser makes the graphs and the inputs.
        if cfg.model.rung == "reduced_physics":
            raise NotImplementedError("the reduced-physics rung is not implemented: it has no features")
        switches = cfg.graph
        self.parameter_source, self.bearing_source = switches.parameter_source, switches.bearing_source
        self.with_hops, self.with_live_edges = switches.hop_distance, switches.live_edge_features
        self.with_bearing_state, self.with_globals = switches.live_bearing_state, switches.globals
        # What a support edge of the hybrid is given and one of the black box is not: the last bearing force,
        # and the closing of the step being solved where the black box has that of the step before.
        self.with_force = self.closing_of_the_step = cfg.model.rung == "full_physics"
        self.state_history, self.closing_from = switches.state_history, switches.closing_from
        self.history, self.dt = cfg.data.history, cfg.time.model_dt
        self.lags = lags(cfg.model.temporal_pool, self.dt)
        self.norm, self.dtype = norm, dtype
        if self.with_live_edges and self.history < 1:
            raise ValueError("graph.live_edge_features needs data.history of at least 1: the extension rate of a bar is "
                             "taken from the last increment")
        self.groups = self._groups()
        self.columns = {kind: [name for group in groups for name in group.columns] for kind, groups in self.groups.items()}
        #: How many inputs a joint, a bearing node, a member edge, a support edge and a graph have.
        self.widths = {kind: len(names) for kind, names in self.columns.items()}
        missing = sorted({name for groups in self.groups.values() for group in groups for name in group.scales} - set(norm.scales))
        if missing:
            raise ValueError(f"this normaliser has no scale for {', '.join(missing)}, which these features need; fit it "
                             "again on the data set with this code (`vsgnn dataset`)")

    def _groups(self) -> dict[str, list[Group]]:
        """Every column of every part, in order: first what stays the same over a run, then
        what changes."""
        def at(steps_back: int) -> str:
            return "[k]" if steps_back == 0 else f"[k-{steps_back}]"

        def given(switch: bool, *groups: Group) -> tuple[Group, ...]:
            return groups if switch else ()

        def of_steps(name: str) -> tuple[str, ...]:
            return tuple(f"{name} {axis} {at(back)}" for back in range(1, self.history + 1) for axis in "xy")

        if self.state_history == "displacements":
            # A joint's own displacement history: the displacement after each of the last H steps.
            own = given(self.history > 0, Group("own last displacements", of_steps("displacement"), True, ("displacement",)))
        else:
            # The last displacement and the last H increments.
            own = (Group("own displacement", ("displacement x [k-1]", "displacement y [k-1]"), True, ("displacement",)),
                   *given(self.history > 0, Group("own last increments", of_steps("increment"), True, ("displacement_increment",))))
        joint = [Group("mass", ("mass",), False, ("node_mass",)), Group("carries a sensor", ("sensor",), False),
                 *given(self.with_hops, Group("nearness to abutment and pier", ("near an abutment", "near a pier"), False)),
                 Group("acceleration, if it has a sensor", tuple(f"acceleration {axis} {at(lag)}" for lag in self.lags for axis in "xy"),
                       True, ("sensor_acceleration",)),
                 *own]
        member = [Group("rest length", ("length",), False, ("member_length",)), Group("nominal direction", ("cos", "sin"), False),
                  Group("EA", ("EA",), False, ("member_EA",)), Group("EA over length", ("EA/L",), False, ("member_EA_over_L",)),
                  Group("member group", tuple(MEMBER_GROUPS.values()), False),
                  *given(self.with_live_edges, Group("stretch, offset, stretch rate", ("extension [k-1]", "offset [k-1]", "extension rate [k-1]"),
                                                     True, ("member_extension", "member_offset", "member_extension_rate")))]
        bearing = [Group("kind of bearing", KINDS, False), Group("gap", ("gap",), False, ("gap",)),
                   Group("stiffness of the linear part", ("stiffness",), False, ("bearing_stiffness",)),
                   Group("force scale", ("force scale",), False, ("bearing_force_scale",)),
                   Group("stiffness of the substructure", ("substructure",), False, ("substructure_stiffness",))]
        what = "distance to contact" if self.closing_from == "contact" else "closing of the bearing"
        of_bearing = Group(what, (self.closing_column,), True, ("bearing_closing",))
        support = [Group("direction", ("direction x", "direction y"), False), of_bearing,
                   *given(self.with_bearing_state, Group("gap left and contact flags", ("gap left [k-1]", "lifted [k-1]", "closed [k-1]"),
                                                         True, ("bearing_closing",))),
                   *given(self.with_force, Group("last force, beyond dead load", ("force [k-1]",), True, ("bearing_force",)))]
        pair = {"as_built": Group("alpha and beta, as built", ("alpha (as built)", "beta (as built)"), False, ("rayleigh_alpha", "rayleigh_beta")),
                "design": Group("design alpha and beta", ("alpha (design)", "beta (design)"), False, ("rayleigh_alpha", "rayleigh_beta"))}
        globals_ = given(self.with_globals, pair[self.parameter_source],
                         Group("ground acceleration", ("ground acceleration h [k]", "ground acceleration v [k]"), True, ("ground_acceleration",)))
        return {"joint": joint, "bearing": bearing, "member": member, "support": support, "globals": list(globals_)}

    def live_columns(self, part: str, scales: tuple[str, ...] | None = None) -> list[int]:
        """The columns of ``part`` ("joint", "member", "support", ...) that change from step to
        step, in order; with ``scales``, those among them that are on the scale of one of these
        quantities of the normaliser (a group of columns counts as a whole)."""
        return [self.columns[part].index(column) for group in self.groups[part]
                if group.live and (scales is None or set(group.scales) & set(scales)) for column in group.columns]

    def columns_on(self, part: str, quantities: Sequence[str]) -> dict[int, str]:
        """The columns of ``part`` that are each on the scale of one of ``quantities`` of the
        normaliser, column -> its quantity: those of the groups that name a scale per column
        (the two damping inputs; the extension of a bar, its offset and its extension rate). A group whose
        columns share a scale, or have none, has no column here."""
        return {self.columns[part].index(column): quantity for group in self.groups[part] if len(group.scales) == len(group.columns)
                for column, quantity in zip(group.columns, group.scales) if quantity in quantities}

    def at_rest(self, graph: Graph) -> Inputs:
        """What a model is given of the bridges of ``graph`` at rest under dead load: nothing in
        its displacement history, nothing measured, no ground motion, and for the hybrid no
        bearing force and no closing beyond those at dead load. The distance to contact of a
        bearing is not zero there: an elastomer is pressed in, a stop is open by its gap."""
        # What "taken away" puts in the place of an input (:func:`vsgnn.train.leaning`).
        def nothing(*shape: int) -> Tensor:
            return graph.d_static.new_zeros(shape)                                      # on the device of the graph, in its precision

        on_the_edges = nothing(graph.n_bearing_nodes) if self.with_force else None
        return self.assemble(graph, Live(state=nothing(graph.n_joints, self.history + 1, 2), acceleration=nothing(graph.n_joints, len(self.lags), 2),
                                         ground=nothing(graph.n_graphs, 2), bearing_force=on_the_edges, closing=on_the_edges))

    @property
    def closing_column(self) -> str:
        """The column of a support edge that says how far its bearing has closed: the distance
        to contact, or the closing in the form ``graph.closing_from`` names, of the step being
        estimated for the hybrid and of the step before for the black box."""
        return f"{'distance to contact' if self.closing_from == 'contact' else 'closing'} {'[k]' if self.closing_of_the_step else '[k-1]'}"

    def column(self, of, part: str, name: str) -> Tensor:
        """The column ``name`` of the features of ``part`` (one of :data:`PARTS`) in ``of``: the
        inputs of a step, or a graph, which holds the columns that stay the same over a run."""
        return getattr(of, part)[:, self.columns[part].index(name)]

    def closing_given(self, graph: Graph, inputs: Inputs) -> Tensor:
        """How far every bearing has closed beyond its closing at dead load [m], (n_support_edges,)
        in float64, as the support edges of ``inputs`` say it: :attr:`closing_column` read back,
        whatever form ``graph.closing_from`` gave the closing in. ``graph`` is the batch the
        inputs were assembled for."""
        given = self.column(inputs, "support", self.closing_column).double()
        if self.closing_from == "dead_load":
            return self.norm.to_physical("bearing_closing", given)
        in_metres = self.norm.unscaled("bearing_closing", given)
        if self.closing_from == "unloaded":
            return in_metres - graph.d_static.double()
        # A stop is given what it has closed since dead load less its gap; every other bearing its closing from
        # the unloaded position.
        return torch.where(graph.stops, in_metres + graph.gap.double(), in_metres - graph.d_static.double())

    # ----------------------------------------------------------------------- scaling
    def _property(self, quantity: str, values) -> np.ndarray:
        """A property of a bearing, normalised where the bearing has it (a finite value that is
        not zero) and 0 where it has not: its kind says which of the two a 0 is."""
        values = np.asarray(values, dtype=float)
        defined = np.isfinite(values) & (values != 0.0)
        scaled = np.zeros(values.shape)
        if defined.any():
            scaled[defined] = self.norm.normalise(quantity, values[defined])
        return scaled

    # ----------------------------------------------------------------------- what stays the same
    def _joints(self, static: dict, mass: np.ndarray, sensor: np.ndarray) -> np.ndarray:
        """The static columns of every joint: its mass, whether it carries a sensor and, with
        ``graph.hop_distance``, how near it is to an abutment and to a pier."""
        columns = [self.norm.normalise("node_mass", mass), sensor.astype(float)]
        if self.with_hops:
            # 1 / (1 + hops), and 0 where the bridge has no such support.
            supports = np.asarray(static["bridge/support_node"], dtype=int)
            for role in ("abutment", "pier"):
                hops = hop_distance(len(mass), static["bridge/members"], supports[np.asarray(static["bridge/support_role"]) == role])
                columns.append(np.where(hops >= 0, 1.0 / (1.0 + np.maximum(hops, 0)), 0.0))
        return np.column_stack(columns)

    def _members(self, static: dict, EA: np.ndarray) -> np.ndarray:
        """The static columns of every member edge, in the order of the core's edges: every bar
        from its first joint to its second, then every bar on its way back."""
        length, cosine = physics_core.bar_geometry(static["bridge/nodes"], static["bridge/members"])
        groups = np.asarray(static["bridge/member_group"])
        if set(groups.tolist()) - set(MEMBER_GROUPS):
            raise ValueError(f"a bar of a member group that has no column: {sorted(set(groups.tolist()) - set(MEMBER_GROUPS))}")
        forward = np.column_stack([self.norm.normalise("member_length", length), cosine, self.norm.normalise("member_EA", EA),
                                   self.norm.normalise("member_EA_over_L", EA / length),
                                   groups[:, None] == np.array(list(MEMBER_GROUPS))[None, :]])
        back = forward.copy()
        back[:, 1:3] *= -1.0                                        # the same bar on its way back: the direction turns
        return np.concatenate([forward, back])

    def _bearings(self, kinds: np.ndarray, of_edge: dict[str, np.ndarray]) -> np.ndarray:
        """The columns of every bearing node: its kind, and the properties its bearing has."""
        if set(kinds.tolist()) - set(KINDS):
            raise ValueError(f"a bearing of a kind that has no column: {sorted(set(kinds.tolist()) - set(KINDS))}")
        return np.column_stack([kinds[:, None] == np.array(KINDS)[None, :], self._property("gap", of_edge["gap"]),
                                self._property("bearing_stiffness", of_edge["k_lin"]),
                                self._property("bearing_force_scale", of_edge["f_ref"]),
                                self._property("substructure_stiffness", of_edge["k_sub"])])

    def graph(self, static: dict, sensor_nodes: Sequence[int]) -> Graph:
        """The two graphs of the bridge a run file describes (``static`` as
        :func:`vsgnn.dataset.load` gives it, or :func:`vsgnn.dataset.static_of` without a run),
        with sensors on the joints ``sensor_nodes``."""
        mass = np.asarray(static[runfile.stored_name("bridge/mass", self.parameter_source)], dtype=float)
        EA = np.asarray(static[runfile.stored_name("bridge/EA", self.parameter_source)], dtype=float)
        # Everything a model and the core know of a bearing comes from one source.
        of_edge = {name: np.asarray(static[runfile.stored_name(f"edge/{name}", self.bearing_source)], dtype=float)
                   for name in ("k_lin", "f_static", "d_static", "gap", "f_ref", "k_sub")}
        kinds = np.asarray(static["edge/kind"])
        sensor = np.zeros(len(mass), dtype=bool)
        sensor[np.asarray(sensor_nodes, dtype=int)] = True
        on_supports = sorted(set(np.flatnonzero(sensor).tolist()) & set(np.asarray(static["bridge/support_node"]).tolist()))
        if on_supports:
            raise ValueError(f"a sensor is never on a support node; the layout names {on_supports}")
        # The Rayleigh pair a model and the core are given is the variant's own in stage 1, the design pair in stage 2.
        alpha, beta = (static[runfile.stored_name(name, self.parameter_source)] for name in ("alpha", "beta"))
        core = physics_core.Structure.from_arrays(
            nodes=static["bridge/nodes"], members=static["bridge/members"], EA=EA, mass=mass, support_node=static["edge/node"],
            direction=static["edge/direction"], k_lin=of_edge["k_lin"], f_static=of_edge["f_static"], alpha=alpha, beta=beta)
        given_pair = ([[float(self.norm.normalise("rayleigh_alpha", alpha)), float(self.norm.normalise("rayleigh_beta", beta))]]
                      if self.with_globals else np.zeros((1, 0)))

        def columns(values) -> Tensor:
            return torch.as_tensor(np.asarray(values, dtype=float), dtype=self.dtype)

        stops = kinds == "stop"
        return Graph(core=core, sensor=torch.from_numpy(sensor), joint=columns(self._joints(static, mass, sensor)),
                     bearing=columns(self._bearings(kinds, of_edge)), member=columns(self._members(static, EA)),
                     support=columns(static["edge/direction"]), globals=columns(given_pair),
                     d_static=torch.as_tensor(of_edge["d_static"]), gap=torch.as_tensor(np.where(stops, of_edge["gap"], 0.0)),
                     lifts=torch.from_numpy(kinds == "elastomer"), stops=torch.from_numpy(stops), features=self)

    # ----------------------------------------------------------------------- what changes
    def live(self, sample, step: int) -> Live:
        """The state and the measurements of step ``step`` of a stored unit (``sample`` of
        :func:`vsgnn.dataset.load`): what :meth:`assemble` is given when a model is trained on
        the true history. Step 0 is the first sample of the unit.

        The state history stays inside the unit, so the first step that can be estimated is
        ``history + 1`` (the first H steps are warm-up). The sensor history may reach back
        before the unit: the sample then has to be loaded with as many samples in front as the
        largest lag (``lead``). Before sample 0 of a run the bridge was at rest and nothing was
        measured, which is zero."""
        unit, histories, static = sample.unit, sample.histories, sample.static
        if not self.history + 1 <= step <= unit.steps:
            raise ValueError(f"step {step}: a unit of {unit.steps} steps can be estimated from step {self.history + 1} on, "
                             f"its first {self.history} steps being warm-up, up to step {unit.steps}")
        row = sample.lead + step                                    # the row of the loaded histories that is estimated
        if row - self.lags[-1] < 0 and unit.first > sample.lead:
            raise ValueError(f"the sensor history of step {step} reaches {self.lags[-1]} samples back, before the unit; load it "
                             f"with lead={self.lags[-1]} (it was loaded with {sample.lead})")
        # The files hold the displacement from the unloaded position, and the dead-load state.
        state = histories["disp"][row - 1 - self.history:row][::-1].astype(np.float64) - static["static/disp"]
        acceleration = np.zeros((len(self.lags), *histories["accel_total"].shape[1:]))
        for at, lag in enumerate(self.lags):
            if row - lag >= 0:
                acceleration[at] = histories["accel_total"][row - lag]
        force = closing_now = None
        if self.with_force:
            at_dead_load = static[runfile.stored_name("edge/f_static", self.bearing_source)]
            force = torch.from_numpy(histories["bearing/force"][row - 1].astype(np.float64) - at_dead_load)
            # In training the closing of the step itself is the true one, from the stored displacement.
            now = histories["disp"][row].astype(np.float64) - static["static/disp"]
            closing_now = torch.from_numpy(closing(np.asarray(static["edge/direction"], dtype=np.float64), np.asarray(static["edge/node"]), now))
        return Live(state=torch.from_numpy(np.ascontiguousarray(state.transpose(1, 0, 2))),
                    acceleration=torch.from_numpy(acceleration.transpose(1, 0, 2).copy()),
                    ground=torch.from_numpy(histories["ground"][row].astype(np.float64))[None, :], bearing_force=force, closing=closing_now)

    def assemble(self, graph: Graph, live: Live) -> Inputs:
        """The inputs of a model for one step: the static features of ``graph`` and, beside
        them, what ``live`` says of the step, normalised. The one function that does this, for
        training and for a rollout alike."""
        core = graph.core
        if graph.features is not self:
            raise ValueError("this graph was made by other features than these")
        if self.with_force != (live.bearing_force is not None):
            raise ValueError("the hybrid is given the bearing force of the step before on every support edge, and the "
                             "black box none: a bearing force is an input of the hybrid only")
        if self.closing_of_the_step != (live.closing is not None):
            raise ValueError("the hybrid is given the closing of the step being solved on every support edge, and the "
                             "black box none: its support edges are given the closing of the step before, from its state")
        expected = {"state": (graph.n_joints, self.history + 1, 2), "acceleration": (graph.n_joints, len(self.lags), 2),
                    "ground": (graph.n_graphs, 2), **({"bearing_force": (graph.n_bearing_nodes,)} if self.with_force else {}),
                    **({"closing": (graph.n_bearing_nodes,)} if live.closing is not None else {})}
        for name, shape in expected.items():
            if tuple(getattr(live, name).shape) != shape:
                raise ValueError(f"live.{name} has to be {shape}; got {tuple(getattr(live, name).shape)}")

        norm = self.norm

        def beside(static: Tensor, *live_columns: Tensor) -> Tensor:
            return torch.cat([static, *(columns.to(self.dtype) for columns in live_columns)], dim=1)

        u = live.state[:, 0]                                        # the displacement of step k - 1
        increments = live.state[:, :-1] - live.state[:, 1:]         # those of steps k - 1, k - 2, ..., k - H
        measured = norm.normalise("sensor_acceleration", live.acceleration) * graph.sensor[:, None, None]
        if self.state_history == "displacements":
            own = [norm.normalise("displacement", live.state[:, :self.history]).flatten(1)]
        else:
            own = [norm.normalise("displacement", u), norm.normalise("displacement_increment", increments).flatten(1)]
        joint = beside(graph.joint, measured.flatten(1), *own)

        member = graph.member
        if self.with_live_edges:
            cosine = core.cosine.to(u.dtype)
            extension, offset = member_motion(core.edge_index, cosine, u)
            rate = member_motion(core.edge_index, cosine, increments[:, 0])[0] / self.dt
            member = beside(member, torch.stack([norm.normalise("member_extension", extension), norm.normalise("member_offset", offset),
                                                 norm.normalise("member_extension_rate", rate)], dim=1))

        before = closing(core.direction.to(u.dtype), core.support_node, u)       # of step k - 1, beyond dead load
        # The hybrid's support edge is given the closing of the step being solved; the black box that of the step before.
        since_dead_load = before if live.closing is None else live.closing.to(u.dtype)
        from_unloaded = graph.d_static.to(u.dtype) + since_dead_load
        gap = graph.gap.to(u.dtype)                                 # of a stop, measured from dead load; 0 elsewhere
        if self.closing_from == "contact":
            # Zero where contact starts. An elastomer lifts off at its unloaded position; a stop touches when it
            # has closed by its gap since dead load. Over the scale of a closing, with no mean taken off.
            # A bearing without contact (a spring, a free direction) keeps its closing from the
            # unloaded position.
            closed_by = norm.scaled("bearing_closing", torch.where(graph.stops, since_dead_load - gap, from_unloaded))
        elif self.closing_from == "unloaded":
            # The closing from the unloaded position, over the scale of a closing and with
            # no mean taken off, so that zero stays where an elastomer lifts off.
            closed_by = norm.scaled("bearing_closing", from_unloaded)
        else:
            closed_by = norm.normalise("bearing_closing", since_dead_load)
        support = [closed_by[:, None]]
        if self.with_bearing_state:
            # The gap that is left on the scale of a closing; the flags as a run file tells
            # the states apart (:meth:`vsgnn.bearings.SupportEdge.state`).
            # They stay of the step before, from the state, for the hybrid too: only the closing is of the step being solved.
            left = norm.scaled("bearing_closing", torch.where(graph.stops, gap - before, torch.zeros_like(gap)))
            lifted = graph.lifts & (graph.d_static.to(u.dtype) + before <= -bearings.KINK_EPS)
            closed = graph.stops & (before > gap)
            support.append(torch.stack([left, lifted.to(u.dtype), closed.to(u.dtype)], dim=1))
        if self.with_force:
            # Relative to dead load, which takes the place of the mean.
            support.append(norm.scaled("bearing_force", live.bearing_force)[:, None])

        globals_ = graph.globals
        if self.with_globals:
            globals_ = beside(globals_, norm.normalise("ground_acceleration", live.ground))
        return Inputs(joint=joint, bearing=graph.bearing, member=member, support=beside(graph.support, *support), globals=globals_,
                      member_index=core.edge_index, support_node=core.support_node, joint_graph=core.batch,
                      bearing_graph=graph.bearing_graph, sensor=graph.sensor)

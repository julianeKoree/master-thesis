"""The hybrid: the linear dynamics in the physics core, and a network for what the bearings do
beyond it.

    model = hybrid.Hybrid(cfg, features)
    core = model.core(graph)                        # the physics core of the bridges of a batch, factorised once
    core = model.core(graph, warm_up)               # in stage 2: with the Rayleigh pair the model estimates from a warm-up
    core = model.core(graph, pair=model.estimated_pair(graph, live))    # in stage 2, later in an event: estimated again
    made = model.step(core, state, graph, live)     # one pass, from the motion `state` of the step before: a step of training
    made = model.solve(core, state, graph, live)    # a step of a rollout: the look-ahead, then the inner iterations
    made.state                                      # the motion of every joint at the step that was estimated (u, v, a), SI
    made.increment, made.support_force, made.damping    # what the loss reads, normalised
    made.bearing_force                              # [N] the force of every bearing at that step, beyond its dead load

**The network** is the message passing for the hybrid (``model.rung: full_physics``)
(:func:`vsgnn.models.message_passing.build`). Of a joint, a member and a bearing node it is
given what the black box is given. Of a support edge it is given the closing of the step being
solved where the black box has that of the step before, and the force of the bearing at the
step before, relative to its dead load (:meth:`vsgnn.graphs.Features.assemble`). It gives one
scalar per support edge and the damping estimate, in normalised units.

**The scalar** (``model.hybrid.support_force``). `difference`, the baseline: the force of
the bearing beyond its linear part, on the scale of the quantity `difference_force`; the core
keeps its bearing springs. `real`: the real force of the bearing, on the scale of
`bearing_force`; the core takes its own linear part off. Either is turned into
newtons by the normaliser before it reaches the core (:meth:`Hybrid.newtons`): the core works
in SI units and never sees a normalised number.

**One step.** The network is given the model's own state up to step k - 1, the measurements up
to step k, and on every support edge the closing of step k itself, the step being solved. Its
scalar acts in the core's step from k - 1 to k, with the ground acceleration of step k.

- In training the closing of step k is the true one, and one pass makes the step
  (:meth:`Hybrid.step`). The core starts from the true state, and the noise is on what the
  network is given of the state of the steps before and nowhere else.
- In a rollout the state is the core's own, and the closing of step k is the model's estimate
  (:meth:`Hybrid.solve`): first the closing carried one step on along a straight line through
  the last two, then the closing the step arrived at, for ``model.hybrid.inner_iterations``
  passes more, each made again from the state of step k - 1. Two in the baseline.

**The bearing force a network is given** (that of the step before, beyond dead load) is in a
rollout the model's own: with the difference force, the linear part at its own closing and the
scalar it gave on top; with the real force, the scalar less the dead load. In training it is
the stored one, moved as the state noise moves what the model would have derived
(:meth:`Hybrid.force_under_noise`).

**The two stages** (``graph.parameter_source``). In stage 1, `as_built`, the core has the
masses, the bars and the Rayleigh pair of every bridge as built, and the damping estimate of
the network does not reach the core. In stage 2, `design`, the core has the design
masses and bars, and the pair is the model's own estimate, made once per window from the
warm-up history and then used in the core's damping matrix C. The network is run once on what
it is given at the first step after the warm-up of a window, and the two numbers it gives of
the damping there make the pair of the core of that window (:meth:`Hybrid.core`,
:func:`vsgnn.models.message_passing.rayleigh`). The bearings are as built in both stages.

**An event in stage 2** (``model.hybrid.damping_update``). An event is longer than a window,
and it starts from rest, where a warm-up shows a bridge that does not move yet. With
`every_window`, the baseline, a rollout takes the pair again every span of a training window
(:attr:`Hybrid.pair_every` steps): at the first step of every further span the network is run
once more on what it is given there, as at the warm-up (:meth:`Hybrid.estimated_pair`), and
the core goes on from where it is with the new pair (:func:`vsgnn.rollout.rollout`). The first
span keeps the estimate of the warm-up. With `off` an event has the pair of its warm-up to its
end. A training window is one span, so training is the same under both.

The network gives forces on the support edges only: there is no correction per bar (a scalar
force of the network per member edge, along the bar).
"""

from __future__ import annotations

from typing import NamedTuple

import torch
from torch import Tensor, nn

from vsgnn import graphs
from vsgnn.models import message_passing, physics_core

#: The quantity of the normaliser whose scale the scalar of a support edge is on, per meaning of the scalar.
QUANTITY = {"difference": "difference_force", "real": "bearing_force"}


class Step(NamedTuple):
    """What the hybrid makes of one step."""

    state: physics_core.State   # the motion of every joint at the step that was estimated, in SI units
    increment: Tensor           # (n_joints, 2) its displacement since the step before, normalised
    support_force: Tensor       # (n_support_edges,) the scalar the network gave, normalised
    damping: Tensor             # (n_graphs, 2) the damping estimate, normalised
    bearing_force: Tensor       # (n_support_edges,) [N] the force of every bearing at the step, beyond its dead load

    @property
    def displacement(self) -> Tensor:
        """(n_joints, 2) [m] of every joint at the step that was estimated, from the dead-load position."""
        return self.state.u


def carried_on(graph: graphs.Graph, live: graphs.Live) -> Tensor:
    """The closing of every bearing at the step ``live`` is of, carried one step on along a
    straight line through the model's own last two displacements: what a model has of the
    closing of a step before it has made it."""
    ahead = 2.0 * live.state[:, 0] - live.state[:, 1]
    return graphs.closing(graph.core.direction, graph.core.support_node, ahead.to(graph.core.direction.dtype))


class Hybrid(nn.Module):
    """The hybrid of the config ``cfg`` for the inputs of ``features``."""

    def __init__(self, cfg, features: graphs.Features):
        super().__init__()
        if cfg.model.rung != "full_physics" or not features.with_force:
            raise ValueError(f"model.rung is {cfg.model.rung!r}: this is the hybrid, with the features of the hybrid")
        if features.history < 1:
            raise ValueError("the hybrid carries the closing of a bearing one step on along a straight line through the last two"
                             ", which needs data.history of at least 1: two displacements of its own")
        self.features, self.forces, self.dt = features, cfg.model.hybrid.support_force, cfg.time.model_dt
        self.inner_iterations = cfg.model.hybrid.inner_iterations
        # The span after which a rollout takes the pair again is the training window of the config, in steps.
        # None: the pair of the warm-up for a whole rollout.
        self.pair_every = round(cfg.data.window_s / cfg.time.model_dt) if cfg.model.hybrid.damping_update == "every_window" else None
        self.network = message_passing.build(cfg, features.columns)

    @property
    def quantity(self) -> str:
        """The quantity of the normaliser the network's scalar is on the scale of."""
        return QUANTITY[self.forces]

    def forward(self, inputs: graphs.Inputs) -> message_passing.Outputs:
        return self.network(inputs)

    def newtons(self, scalar: Tensor) -> Tensor:
        """The scalar of every support edge as the core takes it [N], from what the network gave. The normalised value of 0 N comes back as 0 N, whatever the scale and its mean."""
        return self.features.norm.to_physical(self.quantity, scalar)

    @property
    def pair_from_the_warm_up(self) -> bool:
        """Whether the core takes the Rayleigh pair the model itself estimates from the warm-up
        of a window (stage 2), and not the pair of the bridge as built (stage 1)."""
        return self.features.parameter_source != "as_built"

    def estimated_pair(self, graph: graphs.Graph, given: graphs.Live) -> tuple[Tensor, Tensor]:
        """The Rayleigh pair the model estimates of every bridge of ``graph``, alpha [1/s] and
        beta [s], each (n_graphs,): what its network gives of the damping in one pass on
        ``given``, which is what it has at a step before it makes it, without a closing, which
        the model carries on itself as in a rollout. At the first step after a warm-up
        its state is the true one of the warm-up; at the first step of a further
        span of an event it is the model's own."""
        # The estimate is the network's damping output on the look-ahead pass of the step, and it
        # reaches the core as a number: nothing is trained through the core's damping matrix.
        with torch.no_grad():
            estimate = self.network(self.features.assemble(graph, given._replace(closing=carried_on(graph, given)))).damping
        return message_passing.rayleigh(estimate.to(graph.core.alpha.dtype), graph.core.alpha, graph.core.beta, self.features.norm)

    def core(self, graph: graphs.Graph, warm_up: graphs.Live | None = None, pair: tuple[Tensor, Tensor] | None = None) -> physics_core.PhysicsCore:
        """The physics core of the bridges of ``graph``, factorised once: once per window. In
        stage 1 it has the masses, the bars and the Rayleigh pair of every bridge as built, and
        neither ``warm_up`` nor ``pair`` is read. In stage 2 it has the design masses and bars,
        and the pair the model estimates once per window from the warm-up history: ``warm_up``
        is what the network is given at the first step after the warm-up of every window of
        ``graph`` (:meth:`estimated_pair`). With ``pair`` (alpha, beta), an estimate made
        already, the core has that pair: the pair of a further span of an event."""
        if not self.pair_from_the_warm_up:
            return physics_core.PhysicsCore(graph.core, self.dt, self.forces)
        if pair is None:
            if warm_up is None:
                raise ValueError("graph.parameter_source is design (stage 2): the hybrid's core takes the model's own estimate of the "
                                 "Rayleigh pair, which is made from the warm-up of a window; no warm-up was given")
            pair = self.estimated_pair(graph, warm_up)
        return physics_core.PhysicsCore(graph.structure(*pair), self.dt, self.forces)

    def apply(self, core: physics_core.PhysicsCore, state: physics_core.State, ground: Tensor, made: message_passing.Outputs) -> Step:
        """The step of ``core`` from ``state`` under the ground acceleration ``ground``
        (n_graphs, 2) of the new step, with the scalars the network gave in ``made``."""
        # The scalar acts in the core's step from k - 1 to k, and the force of every bearing at the
        # new step is kept for the network's next step.
        structure, dtype = core.structure, state.u.dtype
        scalar = self.newtons(made.support_force).to(dtype)
        new = core.step(state, ground.to(dtype), scalar)
        if self.forces == "real":
            beyond_dead_load = scalar - structure.f_static
        else:
            # The force of a bearing is its linear part at the closing of the step, and the scalar on top.
            beyond_dead_load = structure.k_lin * core.closing(new.u) + scalar
        return Step(state=new, increment=self.features.norm.normalise("displacement_increment", new.u - state.u),
                    support_force=made.support_force, damping=made.damping, bearing_force=beyond_dead_load)

    def force_under_noise(self, graph: graphs.Graph, force: Tensor, offset: Tensor) -> Tensor:
        """The bearing force a network is given in training, [N] beyond dead load, when the
        state it is given of the step before is off by ``offset`` (n_joints, 2) [m]: the stored
        ``force``, moved as that offset would have moved the force the model derives from its
        own state in a rollout. With the difference force that is the linear part at the closing
        of the offset; with the real force nothing, because there the force is the scalar the
        network gave."""
        # The noise touches the fed-back state and what is derived from it.
        if self.forces == "real":
            return force
        structure = graph.core
        return force + structure.k_lin * graphs.closing(structure.direction, structure.support_node, offset)

    def step(self, core: physics_core.PhysicsCore, state: physics_core.State, graph: graphs.Graph, live: graphs.Live) -> Step:
        """The step that ``live`` holds the network's state and the measurements of, on the
        bridges of ``graph``, made by ``core`` from the motion ``state`` of the step before, in
        one pass: ``live.closing`` is the closing of the step itself, the true one in
        training."""
        return self.apply(core, state, live.ground, self.network(self.features.assemble(graph, live)))

    def solve(self, core: physics_core.PhysicsCore, state: physics_core.State, graph: graphs.Graph, live: graphs.Live) -> Step:
        """A step of a rollout: ``live`` holds the model's own state of the steps before
        and no closing. The step is made first with the closing of every bearing carried one
        step on along a straight line through its last two, and then again from ``state`` with
        the closing the pass before arrived at, ``model.hybrid.inner_iterations`` times. The
        last pass is the step."""
        made = self.step(core, state, graph, live._replace(closing=carried_on(graph, live)))
        for _ in range(self.inner_iterations):
            made = self.step(core, state, graph, live._replace(closing=core.closing(made.state.u)))
        return made


class NoForce(nn.Module):
    """In the place of the hybrid's network: zero newtons on every support edge, and a damping
    estimate of "the pair I am given", each as the normalised value of that."""

    def __init__(self, features: graphs.Features, quantity: str):
        super().__init__()
        nothing = torch.zeros(1, dtype=torch.float64)
        self.zero_newtons = float(features.norm.normalise(quantity, nothing))
        self.same_pair = float(features.norm.normalise("damping_log_ratio", nothing))

    def forward(self, inputs: graphs.Inputs) -> message_passing.Outputs:
        return message_passing.Outputs(increment=None, support_force=inputs.support.new_full((inputs.support.shape[0],), self.zero_newtons),
                                       damping=inputs.globals.new_full((inputs.globals.shape[0], 2), self.same_pair))


def core_alone(cfg, features: graphs.Features) -> Hybrid:
    """The hybrid of ``cfg`` with a network that gives zero newtons: its physics core alone, the
    bridge on the linear part of its bearings. It is what a trained hybrid is read against:
    what its network adds. In stage 2 it is the core of the design bridge with the design pair.
    Only where the scalar is the difference force: with the real force a network that gives
    nothing leaves the bridge no bearing at all."""
    if cfg.model.hybrid.support_force != "difference":
        raise ValueError("the physics core alone is the hybrid whose network gives no difference force; with the real force "
                         "(model.hybrid.support_force: real) the core has no bearing spring of its own")
    model = Hybrid(cfg, features)
    model.network = NoForce(features, model.quantity)
    return model

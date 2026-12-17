"""What a model is rolled out on, the rollout, and its result in real units.

    samples = [data.load(unit, rollout.needed(features), lead=features.lags[-1]) for unit in data.val]
    sets = rollout.histories(samples, features, layouts, support_radius)     # per bridge and length: tensors
    rolled = rollout.rollout(model, sets[0])                                 # every event of the set at once
    in_mm = rollout.displacements_mm(rolled.increments, sets[0].state[:, 0], features.norm)

**Histories.** Stored units of one bridge and one length, in whatever version, as one set of
tensors: what drives a model over them (the accelerations, the ground acceleration) and the truth
beside it (the displacements about the dead-load state). A batch of single steps is cut from it
by indexing (:meth:`Histories.live`), which is what the training loop does; a rollout runs over
all of its units at once. For the hybrid a set also holds the velocity and the acceleration its
core starts a step from, and the forces of the bearings (:func:`needed`).

**A rollout** is autoregressive. The first ``data.history`` steps of a unit are warm-up: the
model is given the true state of the samples 0 to H. From step H + 1 on it is given its own
estimates of the steps before, and the measurements up to the step it estimates. The hybrid's
core goes on from the true motion at the end of the warm-up, in stage 2 with the Rayleigh pair
the model estimates from that warm-up (:func:`core_of`) and, over an event, estimates again
every span of a training window, and its network is given the force of every bearing as the
model itself had it at the step before, and the closing of the step it is solving: first
carried on from its own state, then where the step arrived
(:meth:`vsgnn.models.hybrid.Hybrid.solve`). A unit that runs away is stopped
(:data:`RAN_AWAY_M`).

**Real units.** A rollout is kept as the normalised increment of every step, which is what
a model gives. :func:`displacements_mm` turns increments and the state they start from into the
displacement of every joint at every step, in mm. The same function serves the truth.
"""

from __future__ import annotations

import dataclasses
from collections.abc import Sequence
from dataclasses import dataclass
from typing import NamedTuple

import numpy as np
import torch
from torch import Tensor

from vsgnn import contacts, dataset, geometry, graphs, metrics
from vsgnn.models import physics_core

#: A unit of a rollout is stopped where one of its joints is this far from its dead-load position [m], in x or in y
#: (the oracle of :mod:`vsgnn.verify` stops at the same limit).
RAN_AWAY_M = 10.0

#: The histories of a run file that a black box is driven by and scored on.
NEEDED = ("disp", "accel_total", "ground", "bearing/state")

#: What the hybrid reads beside them: the velocity and the acceleration its core starts a step from, and the real
#: force and the difference force of every bearing (the network's input of the step before, and what it is asked for).
OF_THE_HYBRID = ("vel", "accel", "bearing/force", "bearing/difference_force")


def needed(features) -> tuple[str, ...]:
    """The histories of a run file that the model of ``features`` is driven by and scored on."""
    return (*NEEDED, *OF_THE_HYBRID) if features.with_force else NEEDED


@dataclass(frozen=True, eq=False)
class Histories:
    """Stored units of one bridge and one length as tensors."""

    geometry: str
    units: tuple[dataset.Unit, ...]
    stack: graphs.Stack     # the graph of every version of the bridge these units run on
    version: Tensor         # (n_units,) the graph of the stack a unit runs on
    state: Tensor           # (n_units, steps + 1, n_joints, 2) [m] true displacement about the dead-load state
    acceleration: Tensor    # (n_units, lead + steps + 1, n_joints, 2) [m/s^2] total acceleration, with `lead` samples in front
    ground: Tensor          # (n_units, steps + 1, 2) [m/s^2] ground acceleration, horizontal and vertical
    in_contact: Tensor      # (n_units, steps + 1) whether a bearing is lifted or a stop is closed
    damping: Tensor         # (n_versions, 2) the damping estimate a model is asked for on every graph of the stack, normalised
    lead: int               # samples before a unit that `acceleration` holds: the sensor history may reach back
    layouts: tuple[tuple[int, ...], ...]            # the sensor layouts of these units: of each the joints that carry a sensor
    layout: tuple[int, ...]                         # (n_units,) which of them a unit has
    groups_by_layout: tuple[dict[str, np.ndarray], ...]     # per layout the groups of joints the metrics are reported for
    support_region: Tensor  # (n_joints,) the joints of the support region, which has a term of its own in the loss
    # --- for the hybrid alone (None for the black box)
    velocity: Tensor | None = None                  # (n_units, steps + 1, n_joints, 2) [m/s] relative to the ground
    relative_acceleration: Tensor | None = None     # (n_units, steps + 1, n_joints, 2) [m/s^2] relative to the ground
    force: Tensor | None = None                     # (n_units, steps + 1, n_support_edges) [N] real force of every bearing
    difference_force: Tensor | None = None          # (n_units, steps + 1, n_support_edges) [N] its force beyond its linear part

    @property
    def steps(self) -> int:
        return self.state.shape[1] - 1

    @property
    def features(self) -> graphs.Features:
        return self.stack.features

    def sensors_of(self, row: int) -> np.ndarray:
        """The joints that carry a sensor on the unit in row ``row``."""
        return np.array(self.layouts[self.layout[row]], dtype=int)

    def groups_of(self, row: int) -> dict[str, np.ndarray]:
        """The groups of joints the unit in row ``row`` is scored on (`metrics.node_groups`):
        those of its own sensors."""
        return self.groups_by_layout[self.layout[row]]

    @property
    def groups(self) -> dict[str, np.ndarray]:
        """The groups of joints of these units, where they all have the same sensors."""
        if len(self.layouts) != 1:
            raise ValueError(f"these units have {len(self.layouts)} sensor layouts (sensors.draw: per_run): the groups of a unit "
                             "are groups_of(row)")
        return self.groups_by_layout[0]

    def upto(self, steps: int | None) -> int:
        """The number of steps a rollout over these units covers when ``steps`` are asked for: all of them at most."""
        return self.steps if steps is None else min(int(steps), self.steps)

    def to(self, device: torch.device | str) -> Histories:
        """The same set on ``device``."""
        moved = {field.name: getattr(self, field.name).to(device) for field in dataclasses.fields(self)
                 if isinstance(getattr(self, field.name), (Tensor, graphs.Stack))}
        return dataclasses.replace(self, **moved)

    def _indices(self, unit, step) -> tuple[Tensor, Tensor]:
        unit, step = (torch.as_tensor(values, dtype=torch.long, device=self.state.device) for values in (unit, step))
        first = self.features.history + 1
        if bool(((step < first) | (step > self.steps)).any()):
            raise ValueError(f"a step of these units can be estimated from step {first} on, its first {first - 1} steps being "
                             f"warm-up, up to step {self.steps}")
        return unit, step

    def _given(self, graph: graphs.Graph, unit: Tensor, step: Tensor) -> graphs.Live:
        """What a model has at the steps ``step`` of the units ``unit`` (``graph`` is their
        batch) before it makes them, with the true history given: its state of the steps
        before, the measurements up to the step, and for the hybrid the force of every bearing
        at the step before. No closing of the step itself."""
        features = self.features
        back = torch.arange(features.history + 1, device=step.device)
        lags = torch.as_tensor(features.lags, device=step.device)
        state = self.state[unit[:, None], step[:, None] - 1 - back[None, :]]                         # (batch, H + 1, joints, 2)
        acceleration = self.acceleration[unit[:, None], self.lead + step[:, None] - lags[None, :]]   # (batch, lags, joints, 2)
        force = self.force_beyond_dead_load(unit, step - 1, graph) if features.with_force else None
        return graphs.Live(state=state.transpose(1, 2).flatten(0, 1), acceleration=acceleration.transpose(1, 2).flatten(0, 1),
                           ground=self.ground[unit, step], bearing_force=force)

    def live(self, unit, step) -> tuple[graphs.Graph, graphs.Live]:
        """A batch of single steps with the true history given: graph k of the batch is step
        ``step[k]`` of unit ``unit[k]``. For the hybrid with the true closing of every bearing
        at the step itself."""
        unit, step = self._indices(unit, step)
        graph = self.stack.take(self.version[unit])
        given = self._given(graph, unit, step)
        if not self.features.closing_of_the_step:
            return graph, given
        # The hybrid's support edges are given the closing of the step itself: in training the true one.
        closing_now = graphs.closing(graph.core.direction, graph.core.support_node, self.state[unit, step].flatten(0, 1))
        return graph, given._replace(closing=closing_now)

    def warm_up(self, graph: graphs.Graph, unit) -> graphs.Live:
        """What a model is given of the warm-up of the units ``unit`` (``graph`` is their
        batch): what it has at the first step after it, step H + 1, before it makes that step.
        Its state is the true one of the samples 0 to H; of the closing of step H + 1 it has
        nothing yet. The hybrid of stage 2 estimates the damping of a window from this
        (:func:`core_of`)."""
        unit = torch.as_tensor(unit, dtype=torch.long, device=self.state.device)
        return self._given(graph, unit, torch.full_like(unit, self.features.history + 1))

    def increment(self, unit, step) -> Tensor:
        """The true increment from step ``step - 1`` to step ``step`` of the units ``unit`` [m], (batch x n_joints, 2)."""
        unit, step = self._indices(unit, step)
        return (self.state[unit, step] - self.state[unit, step - 1]).flatten(0, 1)

    def force_beyond_dead_load(self, unit, step, graph: graphs.Graph) -> Tensor:
        """The stored force of every bearing of the units ``unit`` at their steps ``step``, less
        its force at dead load [N], (batch x n_support_edges,): what the hybrid's network is
        given of the step before. ``graph`` is the batch of those units."""
        return self.force[unit, step].flatten() - graph.core.f_static

    def core_state(self, unit, step) -> physics_core.State:
        """The true motion of the units ``unit`` at their steps ``step``, as the hybrid's core
        takes it: displacement, velocity and acceleration, each (batch x n_joints, 2)."""
        unit, step = (torch.as_tensor(values, dtype=torch.long, device=self.state.device) for values in (unit, step))
        return physics_core.State(*(history[unit, step].flatten(0, 1) for history in (self.state, self.velocity, self.relative_acceleration)))

    def given_pair(self) -> Tensor:
        """The Rayleigh pair a model is given of the bridge of every unit, (n_units, 2) [1/s, s]:
        the pair as built in stage 1, the design pair in stage 2."""
        of_bridge = self.stack.take(self.version).core
        return torch.stack([of_bridge.alpha, of_bridge.beta], dim=1)

    def actual_pair(self) -> Tensor:
        """The Rayleigh pair of the bridge of every unit as built, (n_units, 2) [1/s, s]. What a
        model is asked for of the damping is the logarithm of this pair over the one it is
        given."""
        return self.given_pair() * torch.exp(self.features.norm.to_physical("damping_log_ratio", self.damping[self.version]))

    def scalars(self, forces: str) -> Tensor:
        """The stored scalar of every support edge at every sample of every unit [N], (n_units,
        steps + 1, n_support_edges): the difference force of a bearing, or with ``forces``
        "real" its real force (``model.hybrid.support_force``)."""
        return self.force if forces == "real" else self.difference_force

    def scalar(self, unit, step, forces: str) -> Tensor:
        """What the hybrid's network is asked for at the steps ``step`` of the units ``unit``
        [N], (batch x n_support_edges,): the stored scalar of every bearing at the step
        (:meth:`scalars`)."""
        unit, step = self._indices(unit, step)
        return self.scalars(forces)[unit, step].flatten()


def histories(samples: Sequence[dataset.Sample], features: graphs.Features, layouts: dict[str, Sequence[int]], support_radius: int,
              device: torch.device | str | None = None, dtype: torch.dtype = torch.float32) -> list[Histories]:
    """The units ``samples`` (loaded with the histories :func:`needed` of ``features`` and with
    ``lead`` the largest lag of ``features``) as tensors on ``device``: one :class:`Histories` per bridge and
    length, in the order in which they first appear. ``layouts`` names the joints that carry a
    sensor: by the name of a bridge, or by the file of a run where every run has a layout of its
    own (``sensors.draw: per_run``), which is looked up first. ``support_radius`` is
    ``training.support_radius``."""
    lead, wanted = features.lags[-1], needed(features)
    by_bridge_and_length: dict[tuple[str, int], list[dataset.Sample]] = {}
    for sample in samples:
        missing = [name for name in wanted if name not in sample.histories]
        if missing:
            raise ValueError(f"a unit is loaded with the histories {', '.join(wanted)}; {', '.join(missing)} is missing")
        if sample.lead != min(lead, sample.unit.first):
            raise ValueError(f"a unit is loaded with lead={lead}, the largest lag of the features (this one with {sample.lead})")
        by_bridge_and_length.setdefault((sample.unit.run.geometry, sample.unit.steps), []).append(sample)

    def tensor(values: Sequence[np.ndarray], kind: torch.dtype | None = dtype) -> Tensor:
        return torch.as_tensor(np.stack(values), dtype=kind).to(device)

    def sensors_of(sample: dataset.Sample) -> tuple[int, ...]:
        run = sample.unit.run
        return tuple(int(node) for node in (layouts[run.file] if run.file in layouts else layouts[run.geometry]))

    found = []
    for (name, _), of_group in by_bridge_and_length.items():
        # A graph of the stack is a version of the bridge with one sensor layout.
        versions: dict[tuple, dataset.Sample] = {}
        for sample in of_group:
            versions.setdefault((sample.unit.run.mode, sample.unit.run.seed, sensors_of(sample)), sample)
        stack = graphs.Stack([features.graph(sample.static, sensors) for (_, _, sensors), sample in versions.items()], device=device, dtype=dtype)
        order = list(versions)
        of_units = list(dict.fromkeys(sensors_of(sample) for sample in of_group))
        state, acceleration, ground, in_contact = [], [], [], []
        for sample in of_group:
            held = sample.histories
            # The files hold the displacement from the unloaded position, and the dead-load state.
            state.append(held["disp"][sample.lead:].astype(np.float64) - sample.static["static/disp"])
            before = np.zeros((lead - sample.lead, *held["accel_total"].shape[1:]), dtype=held["accel_total"].dtype)
            acceleration.append(np.concatenate([before, held["accel_total"]]))       # before sample 0 of a run nothing was measured
            ground.append(held["ground"][sample.lead:])
            lifted, pounding = contacts.active(sample.static["edge/kind"], held["bearing/state"][sample.lead:])
            in_contact.append(lifted | pounding)
        asked = [features.norm.normalise("damping_log_ratio", dataset.damping_log_ratio(sample.static, features.parameter_source))
                 for sample in versions.values()]
        groups = tuple(metrics.node_groups(geometry.get(name), sensors, support_radius) for sensors in of_units)
        of_the_hybrid = {}
        if features.with_force:
            stored = {"velocity": "vel", "relative_acceleration": "accel", "force": "bearing/force", "difference_force": "bearing/difference_force"}
            of_the_hybrid = {field: tensor([sample.histories[history][sample.lead:] for sample in of_group]) for field, history in stored.items()}
        found.append(Histories(
            geometry=name, units=tuple(sample.unit for sample in of_group), stack=stack,
            version=torch.as_tensor([order.index((sample.unit.run.mode, sample.unit.run.seed, sensors_of(sample))) for sample in of_group]).to(device),
            state=tensor(state), acceleration=tensor(acceleration), ground=tensor(ground), in_contact=tensor(in_contact, None),
            damping=tensor(asked), lead=lead, layouts=tuple(of_units), layout=tuple(of_units.index(sensors_of(sample)) for sample in of_group),
            groups_by_layout=groups, support_region=torch.as_tensor(groups[0]["support"]).to(device), **of_the_hybrid))
    return found


class Rolled(NamedTuple):
    """What a model gave over a rollout, normalised."""

    increments: Tensor      # (n_units, steps, n_joints, 2) the increment of every step: the true ones of the warm-up, then the model's
    damping: Tensor         # (n_units, steps, 2) its damping estimate at every step it estimated; NaN in the warm-up and once a unit is stopped
    ran_away_at: Tensor     # (n_units,) the step at which a unit was stopped because it ran away (`RAN_AWAY_M`); -1 if it was not
    support_force: Tensor | None = None     # the hybrid: (n_units, steps, n_support_edges) the scalar its network gave at every step it
    #                                         estimated, in the last pass of the step; NaN like the damping. None for the black box
    core_pair: Tensor | None = None         # the hybrid of stage 2: (n_units, steps, 2) [1/s, s] the Rayleigh pair its core had at every
    #                                         step it made, the model's own estimate; NaN in the warm-up and at the
    #                                         steps a stopped unit does not make, like `damping`. None where a core is given its pair
    estimated_at: tuple[int, ...] | None = None     # the hybrid of stage 2: the steps at which the model estimated that pair: the first
    #                                                 step after the warm-up, and the first step of every further span


@torch.no_grad()
def rollout(model, held: Histories, steps: int | None = None) -> Rolled:
    """``model`` rolled out over every unit of ``held`` at once, over its first ``steps`` steps
    (default: all of them). Returns what it gave at every step, normalised: the increments, with
    the true ones in the place of the warm-up steps 1 to H, and its damping estimates.
    ``model.step(graph, live)`` makes one step of the black box
    (:class:`vsgnn.models.black_box.Step`). The hybrid makes it with its core
    (:meth:`vsgnn.models.hybrid.Hybrid.solve`), which is factorised once for the rollout and
    goes on from the true motion at the end of the warm-up. In stage 2 the pair of that core is
    the model's estimate from the warm-up, and with ``model.pair_every`` steps to a span (the
    span of a training window) the model estimates it again at the first step of every further
    span, from what its network is given there, which is its own state of the steps before and
    the measurements up to that step; the core is factorised again with the new pair and goes
    on from where it is. A unit that was stopped keeps the pair it had, and so does a unit whose
    new estimate is not a number.

    A unit that runs away is stopped (:data:`RAN_AWAY_M`): from the step at which one of its
    joints is that far from dead load it stays where it is, and a unit whose step is not a
    number stays where it was. Its displacements stay finite, its score is as bad as where it
    stands, it estimates nothing of the damping any more, and the other units go on.
    ``ran_away_at`` names the step. (A unit that was stopped because a step was not a number
    stands where it last was, so from there on it scores like a bridge that does not move:
    its stop is what says that the rollout failed.)"""
    features = held.features
    history = features.history
    steps = held.upto(steps)
    if steps < history + 1:
        raise ValueError(f"a rollout over {steps} steps has nothing to estimate: the first {history} are warm-up")
    n_units, n_joints = len(held.units), held.stack.n_joints
    graph = held.stack.take(held.version)
    lags = torch.as_tensor(features.lags, device=held.state.device)
    increments = features.norm.normalise("displacement_increment", held.state[:, 1:steps + 1] - held.state[:, :steps]).clone()
    damping = torch.full((n_units, steps, 2), float("nan"), dtype=increments.dtype, device=increments.device)
    ran_away_at = torch.full((n_units,), -1, dtype=torch.long, device=held.state.device)
    state = held.state[:, :history + 1].flip(1).transpose(1, 2).flatten(0, 1)           # (units x joints, H + 1, 2), the newest first
    model.eval()
    core = moving = force = scalars = core_pair = estimated_at = None
    if features.with_force:
        scalars = torch.full((n_units, steps, graph.n_bearing_nodes // n_units), float("nan"), dtype=increments.dtype, device=increments.device)
        every = torch.arange(n_units, device=held.state.device)
        core, moving = core_of(model, held, graph, every), held.core_state(every, torch.full_like(every, history))
        force = held.force_beyond_dead_load(every, torch.full_like(every, history), graph)     # of the last warm-up step
        if model.pair_from_the_warm_up:
            core_pair = torch.full((n_units, steps, 2), float("nan"), dtype=core.structure.alpha.dtype, device=increments.device)
            estimated_at = [history + 1]
    for step in range(history + 1, steps + 1):
        acceleration = held.acceleration[:, held.lead + step - lags].transpose(1, 2).flatten(0, 1)
        live = graphs.Live(state=state, acceleration=acceleration, ground=held.ground[:, step], bearing_force=force)
        if core_pair is not None and model.pair_every and step > history + 1 and (step - history - 1) % model.pair_every == 0:
            # At the first step of every further span of a training window the model estimates the pair of its core
            # again, as at the warm-up: one pass on what the first pass of this step is given.
            core = model.core(graph, pair=_estimated_again(model, graph, live, core, stopped=ran_away_at >= 0))
            estimated_at.append(step)
        made = model.step(graph, live) if core is None else model.solve(core, moving, graph, live)
        position, moved, estimate = made.displacement.reshape(n_units, n_joints, 2), made.increment.reshape(n_units, n_joints, 2), made.damping
        # A unit that runs away is stopped, and stays where it is from there on.
        finite = torch.isfinite(position).flatten(1).all(dim=1)
        gone = (ran_away_at < 0) & ~(finite & (position.abs().flatten(1).amax(dim=1) < RAN_AWAY_M))
        held_back = (ran_away_at >= 0) | (gone & ~finite)                                # these do not move at this step
        ran_away_at[gone] = step
        if bool(held_back.any()):
            where = held_back[:, None, None]
            position = torch.where(where, state[:, 0].reshape(n_units, n_joints, 2), position)
            # What a unit that does not move estimates of the damping is nothing, as in the warm-up.
            moved, estimate = torch.where(where, torch.zeros_like(moved), moved), torch.where(held_back[:, None], torch.full_like(estimate, float("nan")), estimate)
        if core_pair is not None:
            # Like its damping estimate, a unit that does not move has no pair at this step.
            had = torch.stack([core.structure.alpha, core.structure.beta], dim=1)
            core_pair[:, step - 1] = torch.where(held_back[:, None], torch.full_like(had, float("nan")), had)
        if core is not None:
            scalar = made.support_force.reshape(n_units, -1)
            scalars[:, step - 1] = torch.where(held_back[:, None], torch.full_like(scalar, float("nan")), scalar)
            moving, force = made.state, made.bearing_force
            if bool((ran_away_at >= 0).any()):
                # A unit that was stopped is at rest where it stands, and its bearings carry what they carried.
                at_rest = (ran_away_at >= 0).repeat_interleave(n_joints)[:, None]
                moving = physics_core.State(position.flatten(0, 1), *(torch.where(at_rest, torch.zeros_like(part), part) for part in (moving.v, moving.a)))
                force = torch.where((ran_away_at >= 0)[graph.bearing_graph], live.bearing_force, force)
        increments[:, step - 1], damping[:, step - 1] = moved, estimate
        state = torch.cat([position.flatten(0, 1)[:, None], state[:, :-1]], dim=1)
    return Rolled(increments, damping, ran_away_at, scalars, core_pair, None if estimated_at is None else tuple(estimated_at))


def _estimated_again(model, graph: graphs.Graph, live: graphs.Live, core: physics_core.PhysicsCore, stopped: Tensor) -> tuple[Tensor, Tensor]:
    """The pair of every unit of a rollout from this step on: the model's new estimate
    (:meth:`vsgnn.models.hybrid.Hybrid.estimated_pair`), and the pair ``core`` has for a unit
    that was ``stopped`` and for one whose new estimate is not a number."""
    # A stopped unit estimates nothing, and an estimate that is not a number is no pair for a core.
    alpha, beta = model.estimated_pair(graph, live)
    kept = stopped | ~(torch.isfinite(alpha) & torch.isfinite(beta))
    return torch.where(kept, core.structure.alpha, alpha), torch.where(kept, core.structure.beta, beta)


def core_of(model, held: Histories, graph: graphs.Graph, unit) -> physics_core.PhysicsCore:
    """The hybrid's physics core for the windows ``unit`` of ``held`` (``graph`` is their
    batch), factorised once. In stage 2 the model estimates the Rayleigh pair of every window
    from its warm-up, once per window: whichever step of a window is made, in a rollout or one
    at a time in training, its core has the pair of that one estimate."""
    # The window of a training step is the unit it is a step of.
    return model.core(graph, held.warm_up(graph, unit) if model.pair_from_the_warm_up else None)


def start_of_the_step(model, held: Histories, graph: graphs.Graph, unit, step) -> tuple[physics_core.PhysicsCore, physics_core.State]:
    """What the hybrid makes a single step from when the true history is given: the core of the
    windows ``unit`` (:func:`core_of`), and their true motion at the step before their steps
    ``step``, whatever state the network is given."""
    return core_of(model, held, graph, unit), held.core_state(unit, torch.as_tensor(step, device=held.state.device) - 1)


def from_the_truth(model, held: Histories, graph: graphs.Graph, live: graphs.Live, unit, step):
    """What ``model`` makes of the steps ``step`` of the units ``unit`` of ``held`` when its
    network is given ``live`` (of :meth:`Histories.live`, or that with noise on it): the black
    box from that alone; the hybrid with its core started from the true motion of the step
    before (:func:`start_of_the_step`)."""
    if held.features.with_force:
        return model.step(*start_of_the_step(model, held, graph, unit, step), graph, live)
    return model.step(graph, live)


def displacements_mm(increments, start, norm) -> np.ndarray:
    """The displacement of every joint at every step, in mm: from the normalised
    ``increments`` a model gave, (..., steps, n_joints, 2), and the state ``start`` they start
    from, (..., n_joints, 2) [m]. Returns (..., steps + 1, n_joints, 2), the start included, in
    float64. Tensors or arrays."""
    increments, start = (values.detach().cpu().numpy() if torch.is_tensor(values) else np.asarray(values) for values in (increments, start))
    if start.shape != (*increments.shape[:-3], *increments.shape[-2:]):
        raise ValueError(f"start holds one state per rollout, {(*increments.shape[:-3], *increments.shape[-2:])}; got {start.shape}")
    start = start.astype(np.float64)[..., None, :, :]
    moved = np.cumsum(norm.to_physical("displacement_increment", increments.astype(np.float64)), axis=-3)
    return 1e3 * np.concatenate([start, start + moved], axis=-3)


def stored_mm(held: Histories, steps: int | None = None) -> np.ndarray:
    """What the run files store of the units of ``held``, over their first ``steps`` steps
    (default: all): the displacement of every joint in mm, (n_units, steps + 1, n_joints, 2).
    The true increments through :func:`displacements_mm`, which serves the truth as it serves
    a model."""
    state = held.state[:, :held.upto(steps) + 1].cpu().double()
    return displacements_mm(held.features.norm.normalise("displacement_increment", state[:, 1:] - state[:, :-1]), state[:, 0], held.features.norm)


@torch.no_grad()
def one_step(model, held: Histories, steps: int | None = None, batch: int = 2048) -> Tensor:
    """Every step of every unit of ``held`` estimated by ``model`` from the true state of the
    steps before, as in training: the displacements it gives [m], (n_units, steps + 1, n_joints,
    2), with the truth in the place of the warm-up. Their error is the model's one-step error."""
    history = held.features.history
    steps = held.upto(steps)
    n_units, n_joints = len(held.units), held.stack.n_joints
    found = held.state[:, :steps + 1].clone()
    unit, step = torch.meshgrid(torch.arange(n_units, device=found.device), torch.arange(history + 1, steps + 1, device=found.device),
                                indexing="ij")
    model.eval()
    for units, of_steps in zip(unit.reshape(-1).split(batch), step.reshape(-1).split(batch)):
        made = from_the_truth(model, held, *held.live(units, of_steps), units, of_steps)
        found[units, of_steps] = made.displacement.reshape(len(units), n_joints, 2)
    return found

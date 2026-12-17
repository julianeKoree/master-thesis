"""The split hybrid: an oracle test.

    zones = split.zones(structure)                      # the boundary zone and the interior of a bridge
    inner = split.Interior(core, zones)                 # the interior of the core's bridge, its boundary motion prescribed
    history = inner.rollout(start, ground, boundary)    # the motion of the interior over an event
    found = split.oracle(cfg)                           # over the validation events of a config: exactly, and under noise
    found = split.with_the_boundary_of(run_dir)         # a finished run's own boundary zone given to the interior

The idea of the split hybrid: the bridge is split into a boundary zone (the support nodes and
their direct neighbours) and the interior. The physics core solves only the interior; the
network gives the motion of the boundary zone and still sees all sensors. Nothing is trained
here. The oracle test asks what the interior would make of a boundary motion: the true OpenSees
motion of the boundary zone is fed into the core as prescribed motion, the interior is solved,
and the error of the interior is measured, first exactly (a check of the coupling: in stage 1
it should be close to zero), then with noise of a few sizes added to the boundary motion (how
much of a boundary error reaches the interior).

The equations
-------------
The core integrates ``M a + C v + K u = load`` over all joints (:mod:`vsgnn.models.physics_core`).
With the joints sorted into the interior (I) and the boundary zone (B), the rows of the interior
are

    M_II a_I + C_II v_I + K_II u_I = -M_II (ground acceleration) - C_IB v_B - K_IB u_B

These are the condensed equations of motion with the boundary terms on the right-hand side.
The mass is lumped at the joints, so the acceleration of the boundary zone has no term: of the
prescribed motion the interior reads the displacement and the velocity. A bearing acts on its
support node, and every support node is in the boundary zone: the interior has no bearing and no
nonlinearity, whatever the supports do. It is stepped by Newmark's rule as the whole core is, solved for the acceleration of the new step with ``u_B`` and ``v_B`` of that step;
given the boundary motion the whole core itself had, it gives the whole core's interior to rounding.

The noise
---------
A random displacement is added to every direction of every joint of the boundary zone, with the
root mean square asked for over an event: white (every step a draw of its own) or smoothed (white
noise through a Gaussian window along time). The velocity that goes with a displacement error is
its slope, so the slope of the noise is added to the velocity (central differences).
"""

from __future__ import annotations

import dataclasses
import math
import pathlib
from collections.abc import Sequence
from typing import NamedTuple

import numpy as np
import torch
from torch import Tensor

from vsgnn import dataset, metrics, seeds, train
from vsgnn.models import physics_core

#: The sizes of the noise on the boundary displacement [m], root mean square: 0.1, 0.5, 1 and 5 mm.
SIZES_M = (0.1e-3, 0.5e-3, 1.0e-3, 5.0e-3)

#: The kinds of noise: None is white; a number is the standard deviation [s] of the Gaussian window white noise is smoothed with.
# Two windows, 0.1 s and 1 s: an error that changes within a cycle of the bridge, and one that drifts over several.
SMOOTHINGS_S = (None, 0.1, 1.0)

#: How many draws of the noise an event is given per size and kind.
DRAWS = 4


class Zones(NamedTuple):
    """The joints of one bridge, sorted into two."""

    boundary: Tensor    # (n_boundary,) the support nodes and their direct neighbours, ascending
    interior: Tensor    # (n_interior,) every other joint, ascending


def zones(structure: physics_core.Structure) -> Zones:
    """The boundary zone and the interior of the bridge ``structure``: the support nodes
    and their direct neighbours, the joints a support node shares a bar with, and the rest."""
    n_nodes = len(structure.mass)
    in_zone = torch.zeros(n_nodes, dtype=torch.bool, device=structure.mass.device)
    in_zone[structure.support_node] = True
    source, target = structure.edge_index
    in_zone[target[in_zone[source]]] = True                                             # every bar is there in both directions
    joints = torch.arange(n_nodes, device=in_zone.device)
    return Zones(boundary=joints[in_zone], interior=joints[~in_zone])


def _dofs(joints: Tensor) -> Tensor:
    """The two degrees of freedom of every joint of ``joints``, in the order of the core: x and y of the first, then of the next."""
    return (2 * joints[:, None] + torch.arange(2, device=joints.device)).reshape(-1)


class Interior:
    """The interior of the bridge of ``core`` with the motion of its boundary zone prescribed (see
    the module text). One bridge; ``zones`` are its two zones (:func:`zones`, or any split of
    its joints that leaves no support node in the interior)."""

    def __init__(self, core: physics_core.PhysicsCore, zones: Zones):
        structure = core.structure
        if structure.n_graphs != 1:
            raise ValueError(f"the interior is that of one bridge; the core holds {structure.n_graphs}")
        n_nodes = len(structure.mass)
        if sorted(torch.cat([zones.boundary, zones.interior]).tolist()) != list(range(n_nodes)):
            raise ValueError(f"the two zones hold every joint of the bridge once, {n_nodes} joints; got {len(zones.boundary)} and {len(zones.interior)}")
        inside = sorted(set(structure.support_node.tolist()) & set(zones.interior.tolist()))
        if inside:
            raise ValueError(f"a support node is in the interior (joint {', '.join(map(str, inside))}): a bearing acts on its support node, "
                             "and the interior has none")
        self.core, self.zones, self.dt = core, zones, core.dt
        inner, outer = _dofs(zones.interior), _dofs(zones.boundary)
        mass, damping, stiffness = core.M[0], core.C[0], core.K[0]
        self._mass = mass[inner, inner]                                                 # lumped: the diagonal
        self._C_II, self._K_II = damping[inner][:, inner], stiffness[inner][:, inner]
        self._C_IB, self._K_IB = damping[inner][:, outer], stiffness[inner][:, outer]
        effective = torch.diag(self._mass) + 0.5 * self.dt * self._C_II + 0.25 * self.dt**2 * self._K_II
        self._factor = torch.linalg.cholesky(effective)

    def rollout(self, start: physics_core.State, ground: Tensor, boundary: physics_core.State) -> physics_core.State:
        """The motion of the interior at every instant of an event, from ``start`` (its motion at
        the first instant, each (n_interior, 2)), under the ground acceleration ``ground``
        (n_steps + 1, 2) [m/s^2] and the motion ``boundary`` of the boundary zone: its
        displacement ``u`` and its velocity ``v``, each (..., n_steps + 1, n_boundary, 2), relative
        to the ground as the core has them; its acceleration is not read (lumped mass). Row k is
        the instant k, as the data set stores it. Dimensions in front of ``boundary`` are several
        boundary motions solved side by side. Returns ``u``, ``v`` and ``a`` of the interior,
        each (..., n_steps + 1, n_interior, 2)."""
        dt, lead = self.dt, boundary.u.shape[:-3]
        steps = boundary.u.shape[-3]
        if ground.shape != (steps, 2) or boundary.v.shape != boundary.u.shape or boundary.u.shape[-2:] != (len(self.zones.boundary), 2):
            raise ValueError(f"ground is (n_steps + 1, 2) and the displacement and the velocity of the boundary zone (..., n_steps + 1, "
                             f"{len(self.zones.boundary)}, 2); got {tuple(ground.shape)}, {tuple(boundary.u.shape)} and {tuple(boundary.v.shape)}")
        # What acts on the interior at every instant: the ground on its masses, and the boundary zone through the bars.
        from_the_ground = -self._mass * ground.repeat_interleave(len(self.zones.interior), dim=0).view(steps, -1)
        from_the_boundary = boundary.v.flatten(-2) @ self._C_IB.T + boundary.u.flatten(-2) @ self._K_IB.T
        load = from_the_ground - from_the_boundary                                      # (..., n_steps + 1, interior DOFs)
        u, v, a = (values.reshape(-1).expand(*lead, -1) for values in start)
        history = [(u, v, a)]
        for k in range(1, steps):
            u_predicted = u + dt * v + 0.25 * dt * dt * a
            v_predicted = v + 0.5 * dt * a
            resisting = u_predicted @ self._K_II.T + v_predicted @ self._C_II.T
            a = torch.cholesky_solve((load[..., k, :] - resisting)[..., None], self._factor)[..., 0]
            u, v = u_predicted + 0.25 * dt * dt * a, v_predicted + 0.5 * dt * a
            history.append((u, v, a))
        return physics_core.State(*(torch.stack(values, dim=-2).unflatten(-1, (-1, 2)) for values in zip(*history)))


def noise(shape: Sequence[int], rms_m: float, smoothing_s: float | None, dt: float, generator: torch.Generator) -> Tensor:
    """A random displacement [m] of the shape ``shape`` = (n_steps, ...), time first, with the
    root mean square ``rms_m`` over all of it, exactly. With ``smoothing_s`` None it is white:
    every value a draw of its own. Otherwise white noise passed along time through a Gaussian
    window of the standard deviation ``smoothing_s`` [s] (cut at four of them; an event is taken
    as if it went on around, so its ends are like its middle), and scaled to the size asked for."""
    if smoothing_s is not None and not smoothing_s > 0.0:
        raise ValueError(f"smoothing_s is the standard deviation of the smoothing window [s], positive, or None for white noise; got {smoothing_s!r}")
    drawn = torch.randn(*shape, generator=generator, dtype=torch.float64)
    if smoothing_s is not None:
        sigma, steps = smoothing_s / dt, shape[0]
        reach = min(int(math.ceil(4.0 * sigma)), (steps - 1) // 2)
        lags = torch.arange(-reach, reach + 1)
        window = torch.zeros(steps, dtype=torch.float64)
        window[lags % steps] = torch.exp(-0.5 * (lags.double() / sigma) ** 2)
        # The sum over the window around every instant, as the product of the two transforms: a window of 1 s has 5,335
        # values at 1.5 ms, and laid out once per instant of an event (as a convolution lays it out) it does not fit in memory.
        transformed = torch.fft.rfft(drawn, dim=0) * torch.fft.rfft(window).reshape(-1, *[1] * (drawn.ndim - 1))
        drawn = torch.fft.irfft(transformed, n=steps, dim=0)
    return drawn * (rms_m / drawn.square().mean().sqrt())


def _slope(values: Tensor, dt: float) -> Tensor:
    """The slope along time (the first dimension) of ``values``: central differences, one-sided at the two ends."""
    return torch.gradient(values, spacing=dt, dim=0)[0]


def _squares_mm(found: Tensor, true: Tensor) -> tuple[float, int]:
    """The sum of the squared differences [mm^2] and the number of values: what a pooled RMSE is made of."""
    return float((1e3 * (found - true)).square().sum()), found.numel()


def of_event(core: physics_core.PhysicsCore, true: physics_core.State, ground: Tensor, generator: torch.Generator,
             sizes_m: Sequence[float] = SIZES_M, smoothings_s: Sequence[float | None] = SMOOTHINGS_S, draws: int = DRAWS) -> dict:
    """The oracle test of the split hybrid on one event: the interior of the bridge of ``core`` under the true
    motion ``true`` of its boundary zone (``u``, ``v`` and ``a`` of every joint, each (n_steps + 1,
    n_joints, 2)) and the ground acceleration ``ground`` (n_steps + 1, 2), scored against the true
    motion of the interior over the steps after the first instant. The noise is drawn from ``generator``.

    - ``joints``: how many joints the ``boundary`` zone and the ``interior`` have; ``steps``, the
      steps that are scored; ``draws``, the draws of the noise per size and kind;
    - ``exact``: with the boundary motion as it is: ``interior_rmse_mm``, beside
      ``interior_rms_mm``, the root mean square of the true displacement of the interior itself;
    - ``noise``: one row per kind of noise (``smoothing_s``; None is white) and size
      (``size_mm``), over ``draws`` draws: ``boundary_rmse_mm``, how far the boundary
      displacement was off; ``interior_rmse_mm``, how far the interior then was; and
      ``reaches``, the second over the first. The draws of one kind are the same for every size,
      scaled (:func:`noise`), and the slope of the noise is added to the velocity;
    - ``sums``: the squared errors and the counts all of that is made of, to pool events.
    """
    of_zones = zones(core.structure)
    inner = Interior(core, of_zones)
    kind = core.M.dtype
    true = physics_core.State(*(values.to(kind) for values in true))
    ground = ground.to(kind)
    boundary = physics_core.State(*(values[:, of_zones.boundary] for values in true))
    start = physics_core.State(*(values[0, of_zones.interior] for values in true))
    truth = true.u[1:, of_zones.interior]

    exact = _squares_mm(inner.rollout(start, ground, boundary).u[1:], truth)
    moved = _squares_mm(truth, torch.zeros_like(truth))
    sums = {"exact": exact, "moved": moved, "noise": {}}
    for smoothing in smoothings_s:
        # One set of draws per kind, of unit size: a size scales it, so the sizes of a kind differ in nothing else.
        unit = torch.stack([noise(boundary.u.shape, 1.0, smoothing, core.dt, generator) for _ in range(draws)])
        for size in sizes_m:
            off = size * unit
            shaken = physics_core.State(boundary.u + off, boundary.v + torch.stack([_slope(one, core.dt) for one in off]), None)
            found = inner.rollout(start, ground, shaken).u[..., 1:, :, :]
            sums["noise"][(smoothing, size)] = (_squares_mm(off[:, 1:], torch.zeros_like(off[:, 1:])), _squares_mm(found, truth.expand_as(found)))
    return {"joints": {"boundary": len(of_zones.boundary), "interior": len(of_zones.interior)}, "steps": true.u.shape[0] - 1, "draws": draws,
            **_numbers(sums), "sums": sums}


def _numbers(sums: dict) -> dict:
    """``exact`` and ``noise`` of :func:`of_event`, from the sums of squared errors and the counts of one event or of several."""
    def root(of: tuple[float, int]) -> float:
        return math.sqrt(of[0] / of[1])

    rows = []
    for (smoothing, size), (boundary, interior) in sums["noise"].items():
        rows.append({"smoothing_s": smoothing, "size_mm": 1e3 * size, "boundary_rmse_mm": root(boundary), "interior_rmse_mm": root(interior),
                     "reaches": root(interior) / root(boundary)})
    return {"exact": {"interior_rmse_mm": root(sums["exact"]), "interior_rms_mm": root(sums["moved"])}, "noise": rows}


def _pooled(of_events: Sequence[dict]) -> dict:
    """The sums of several events added up: a mean square is a sum over values, so the sums of the events add."""
    def added(parts: Sequence[tuple[float, int]]) -> tuple[float, int]:
        return sum(part[0] for part in parts), sum(part[1] for part in parts)

    first = of_events[0]["noise"]
    return {"exact": added([sums["exact"] for sums in of_events]), "moved": added([sums["moved"] for sums in of_events]),
            "noise": {key: tuple(added([sums["noise"][key][which] for sums in of_events]) for which in (0, 1)) for key in first}}


def oracle(cfg, folder=None, whole=None, sizes_m: Sequence[float] = SIZES_M, smoothings_s: Sequence[float | None] = SMOOTHINGS_S,
           draws: int = DRAWS) -> dict:
    """The oracle test of the split hybrid over the validation events of the experiment of
    ``cfg``, a hybrid of stage 1: the interior of every bridge as built, in float64, given
    the motion OpenSees stored of its boundary zone (:func:`of_event`). Returns
    the ``stage``, the ``units``, the sizes and kinds of the noise, per event (``events``: its
    run file, its ``bridge`` and ``version``, and what :func:`of_event` gives without its sums)
    and over all events pooled (``exact``, ``noise``). The noise of an event is drawn from the
    stream `checks` of the seed registry, keyed by its run file. ``folder`` and ``whole`` as
    for :func:`vsgnn.train.train`."""
    if cfg.graph.parameter_source != "as_built" or cfg.model.rung != "full_physics":
        raise ValueError("the oracle test of the split hybrid is that of stage 1, on a hybrid's config (graph.parameter_source: as_built, "
                         f"model.rung: full_physics); got {cfg.graph.parameter_source} and {cfg.model.rung}")
    prepared = train.prepare(cfg, folder, whole)
    events, sums = [], []
    for held in train.sets_of(prepared, prepared.data.val):
        for row, unit in enumerate(held.units):
            structure = held.stack.take(held.version[[row]]).core
            core = physics_core.PhysicsCore(_in_float64(structure), cfg.time.model_dt, "difference")
            true = physics_core.State(held.state[row], held.velocity[row], held.relative_acceleration[row])
            found = of_event(core, true, held.ground[row], seeds.torch_generator("checks", "split_oracle", unit.run.file), sizes_m, smoothings_s, draws)
            sums.append(found.pop("sums"))
            events.append({**dataset.described(unit), **found})
    return {"stage": cfg.graph.parameter_source, "units": len(events), "sizes_mm": [1e3 * size for size in sizes_m], "smoothings_s": list(smoothings_s),
            "draws": draws, "events": events, **_numbers(_pooled(sums))}


def _in_float64(structure: physics_core.Structure) -> physics_core.Structure:
    """The same bridge with its numbers in float64: the oracle test is not a test of float32."""
    return dataclasses.replace(structure, **{field.name: getattr(structure, field.name).double() for field in dataclasses.fields(structure)
                                             if getattr(structure, field.name).is_floating_point()})


def with_the_boundary_of(run_dir: str | pathlib.Path, folder=None, whole=None) -> dict:
    """What the split would give with the network of a finished run for its boundary zone, without
    training anything. The kept checkpoint of the stage-1 run in ``run_dir`` is rolled out over
    each of its validation events, over as many steps as it validated on; the displacement it
    has in the boundary zone, with its slope as the velocity, is given to the interior of the
    bridge as built (:class:`Interior`, in float64), which starts at rest as an event does; and
    the two are put together.

    Per event (``events``, named as :func:`vsgnn.dataset.described` names it, with the
    ``joints`` of its two zones) and over all events (``pooled``): the score per group of
    joints of the ``model`` itself and of the ``split`` (the model's boundary zone and the
    core's interior), and by ``zones``: the ``boundary`` zone, which is the model's own in
    both, and the ``interior`` of each. A black box or a hybrid: what counts is its rollout. A
    run of stage 2 is refused: its bridge is given with design values."""
    prepared, model = train.restored(run_dir, folder, whole)
    cfg = prepared.cfg
    if cfg.graph.parameter_source != "as_built":
        raise ValueError(f"the boundary zone of a run is given to the interior of the bridge as built, stage 1; the run {pathlib.Path(run_dir).name} "
                         f"has graph.parameter_source {cfg.graph.parameter_source}")
    steps, events, pooled = cfg.training.validation.rollout_steps, [], None
    for unit in prepared.data.val:
        (event,) = train.events(prepared, model, [unit], steps=steps)
        (held,) = train.sets_of(prepared, [unit])
        core = physics_core.PhysicsCore(_in_float64(held.stack.take(held.version[[0]]).core), cfg.time.model_dt, "difference")
        of_zones = zones(core.structure)
        boundary, interior = of_zones.boundary.numpy(), of_zones.interior.numpy()
        given = torch.as_tensor(1e-3 * event.predicted[:, boundary], dtype=torch.float64)
        at_rest = torch.zeros(len(interior), 2, dtype=torch.float64)
        inner = Interior(core, of_zones).rollout(physics_core.State(at_rest, at_rest, at_rest), held.ground[0, :len(event.time)].double(),
                                                 physics_core.State(given, _slope(given, core.dt), None))
        together = np.array(event.predicted, dtype=float)
        together[:, interior] = 1e3 * inner.u.numpy()
        scores = {"model": metrics.scores(event.predicted, event.true, event.groups), "split": metrics.scores(together, event.true, event.groups),
                  "zones": {"boundary": {"model": metrics.score(event.predicted[:, boundary], event.true[:, boundary])},
                            "interior": {"model": metrics.score(event.predicted[:, interior], event.true[:, interior]),
                                         "split": metrics.score(together[:, interior], event.true[:, interior])}}}
        pooled = scores if pooled is None else _sum(pooled, scores)
        events.append({**dataset.described(unit), "joints": {"boundary": len(boundary), "interior": len(interior)}, **metrics.as_numbers(scores)})
    return {"run": pathlib.Path(run_dir).name, "units": len(events), "events": events, "pooled": metrics.as_numbers(pooled)}


def _sum(one, other):
    """Two nested mappings of scores of the same shape, added leaf by leaf."""
    return {name: _sum(of, other[name]) for name, of in one.items()} if isinstance(one, dict) else one + other

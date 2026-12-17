"""Rollout error and network force by contact phase: three measures of why the hybrid is worse away from contact.

On a finished run; none of them trains anything:

1. :func:`error_by_phase`: its rollout error over the phases of an event
   (:data:`vsgnn.metrics.PHASES`): before the first contact, during contact, and at the steps
   without contact after the first one. For a black box, a hybrid, or a hybrid's core alone.
2. :func:`force_by_edge`: the scalar the hybrid's network gave on every support edge against the
   stored one, over the same phases; :func:`force_of_event` gives the two step by step for one
   event.
3. :func:`swapped`: the hybrid rolled out with the stored scalar in the place of its network's
   at some of the steps (:data:`WHERE`): at the steps without contact, at the steps with
   contact, or at every step, which is the core with the stored scalar throughout.

"Contact" is what the scores of a run call it: a step of an event at which a bearing
of the bridge is lifted or a stop is closed, as the run file has it. The events are those a
run validated on, or those of the final evaluation it has had (:data:`EVENTS`); nothing is
chosen on either here.
"""

from __future__ import annotations

import math
import pathlib
from collections.abc import Sequence

import numpy as np
import torch
from torch import Tensor

from vsgnn import dataset, metrics, rollout, train
from vsgnn.models import hybrid, message_passing

#: Which events of a run a measure is taken over: those it validated on, or those of the final evaluation it has had
#: (:func:`vsgnn.train.restored_with_its_final_events`).
EVENTS = ("validation", "final")

#: The steps at which the stored scalar stands in the place of the network's (:func:`swapped`): at none (the hybrid
#: itself), at the steps without contact, at the steps with contact, at every step (the core with the stored scalar).
WHERE = ("nowhere", "elsewhere", "during", "throughout")

#: The stretches of steps the scores are given over: all of them, the two a run records by contact, and the two that
#: `elsewhere` falls into (:data:`vsgnn.metrics.PHASES`).
OVER = ("rollout", "during", "elsewhere", "before", "after")


def _run(run_dir: str | pathlib.Path, events: str, folder, whole) -> tuple[train.Prepared, object, list[dataset.Unit]]:
    """The run in ``run_dir`` with its weights, and the units of its ``events``."""
    if events not in EVENTS:
        raise ValueError(f"events is one of {', '.join(EVENTS)}; got {events!r}")
    if events == "final":
        prepared, model = train.restored_with_its_final_events(run_dir, folder, whole)
        return prepared, model, list(prepared.data.test)
    prepared, model = train.restored(run_dir, folder, whole)
    return prepared, model, list(prepared.data.val)


def _hybrid_of(run_dir: str | pathlib.Path, model) -> hybrid.Hybrid:
    if not isinstance(model, hybrid.Hybrid):
        raise ValueError(f"the run {pathlib.Path(run_dir).name} is no hybrid: it has no physics core and no force on its support edges")
    return model


def _in_stretches(in_contact: np.ndarray) -> dict[str, np.ndarray]:
    """Per stretch of :data:`OVER`, the steps of an event that lie in it, from its flags ``in_contact`` (n_steps + 1,)."""
    by_phase = metrics.steps_by_phase(in_contact)
    return {"rollout": np.ones_like(in_contact), "during": by_phase["during"], "elsewhere": ~in_contact, "before": by_phase["before"],
            "after": by_phase["after"]}


# =========================================================================== #
#  The stored scalar in the place of the network's
# =========================================================================== #
class _WithTheStoredForce:
    """A hybrid whose scalar is the stored one of the step at the steps ``at`` names, (n_units,
    steps + 1), and its network's at every other: the step the hybrid made is made again
    from the same state with the stored scalar on the support edges of the units that are named
    at it. A rollout makes its steps in turn from the first one after the warm-up, and this
    counts them; it serves one rollout over ``held``."""

    def __init__(self, model: hybrid.Hybrid, held: rollout.Histories, at: Tensor):
        self.model, self.at = model, at
        self.stored = held.features.norm.normalise(model.quantity, held.scalars(model.forces))       # (n_units, steps + 1, n_support_edges)
        self.next_step = held.features.history + 1

    def __getattr__(self, name: str):
        return getattr(self.model, name)

    def eval(self):
        self.model.eval()
        return self

    def step(self, *given):
        raise NotImplementedError("the stored force is swapped in where a rollout solves a step of the hybrid; nothing else is made with it")

    def solve(self, core, state, graph, live) -> hybrid.Step:
        made = self.model.solve(core, state, graph, live)
        step, self.next_step = self.next_step, self.next_step + 1
        here = self.at[:, step]
        if not bool(here.any()):
            return made
        given = made.support_force.reshape(len(here), -1)
        scalar = torch.where(here[:, None], self.stored[:, step].to(given.dtype), given).flatten()
        return self.model.apply(core, state, live.ground, message_passing.Outputs(increment=None, support_force=scalar, damping=made.damping))


def rolled_with_the_stored_force(model: hybrid.Hybrid, held: rollout.Histories, where: str, steps: int | None = None) -> rollout.Rolled:
    """The rollout of the hybrid ``model`` over the units of ``held`` (over their first ``steps``
    steps; default: all) with the stored scalar of a step in the place of its network's at the
    steps ``where`` names (:data:`WHERE`): at none, only at the steps without contact, only at
    the steps with contact, or at every step. A step is in contact where the run file has a
    bearing lifted or a stop closed at the step that is being made. The scalars of the rollout
    are those that were applied. Stage 1 only: in stage 2 the network's damping estimate feeds
    the core as well."""
    # The swap is by the step of the event, for every support edge of the bridge at once.
    if where not in WHERE:
        raise ValueError(f"where is one of {', '.join(WHERE)}; got {where!r}")
    if model.pair_from_the_warm_up:
        raise ValueError("the stored force is swapped in for a stage-1 hybrid; in stage 2 the network also gives the core its damping pair")
    if where == "nowhere":
        return rollout.rollout(model, held, steps)
    in_contact = held.in_contact
    at = {"elsewhere": ~in_contact, "during": in_contact, "throughout": torch.ones_like(in_contact)}[where]
    return rollout.rollout(_WithTheStoredForce(model, held, at), held, steps)


# =========================================================================== #
#  The error of a rollout by phase
# =========================================================================== #
def _scored(prepared: train.Prepared, units: Sequence[dataset.Unit], roll) -> dict:
    """The scores of a rollout over ``units``, per stretch of :data:`OVER`, for the model and a
    bridge that does not move, per group of joints: the units ``pooled``, and ``per_event``.
    ``roll(held, steps)`` gives the rollout of a set."""
    steps = prepared.cfg.training.validation.rollout_steps
    nothing = {over: {who: dict.fromkeys(metrics.GROUPS, metrics.NOTHING) for who in ("model", "frozen")} for over in OVER}
    pooled, per_event, ran_away, longest = nothing, {}, {}, 0
    for held in train.sets_of(prepared, units):
        rolled = roll(held, steps)
        predicted, true = rollout.displacements_mm(rolled.increments, held.state[:, 0], held.features.norm), rollout.stored_mm(held, steps)
        longest = max(longest, true.shape[1] - 1)
        stopped = [int(step) for step in rolled.ran_away_at.tolist()]
        for row, unit in enumerate(held.units):
            in_contact = held.in_contact[row, :true.shape[1]].cpu().numpy()
            stretches, groups = _in_stretches(in_contact), held.groups_of(row)
            of_event = {over: {who: {name: metrics.score(found, true[row], joints, stretches[over]) for name, joints in groups.items()}
                               for who, found in (("model", predicted[row]), ("frozen", metrics.frozen(true[row])))} for over in OVER}
            pooled = {over: {who: {name: pooled[over][who][name] + of_event[over][who][name] for name in metrics.GROUPS} for who in ("model", "frozen")}
                      for over in OVER}
            first = np.nonzero(in_contact)[0]
            per_event[unit] = {"run": unit.run.file, "bridge": unit.run.geometry, "version": "design" if unit.run.seed is None else unit.run.seed,
                               "record": unit.run.record, "steps": int(true.shape[1] - 1),
                               "first_contact_step": int(first[0]) if len(first) else None,
                               "first_contact_s": float(first[0] * held.features.dt) if len(first) else None,
                               "by_phase": metrics.as_numbers(of_event)}
            ran_away[unit] = {"run": unit.run.file, "at_step": stopped[row] if stopped[row] >= 0 else None,
                              "at_s": stopped[row] * held.features.dt if stopped[row] >= 0 else None}
    return {"units": len(units), "steps": longest, "pooled": metrics.as_numbers(pooled), "per_event": [per_event[unit] for unit in units],
            "ran_away": [ran_away[unit] for unit in units]}


def error_by_phase(run_dir: str | pathlib.Path, events: str, folder=None, whole=None, *, core_alone: bool = False) -> dict:
    """The rollout error of a run by the phases of an event: the error at the steps without
    contact, split into before the first contact of an event and after it, beside that during
    contact. The rollout of the kept checkpoint of the run in ``run_dir``, a black box or a
    hybrid, over its ``events`` (:data:`EVENTS`), over as many steps as it validated on, scored
    per stretch of :data:`OVER` for the ``model`` and a bridge that does not move (``frozen``),
    per group of joints: ``pooled`` over the events, and ``per_event`` with the step and the
    time of the first contact of each. `during` and `elsewhere` are what a run records by
    contact; `before` and `after` add up to `elsewhere`. With ``core_alone`` the model is the
    hybrid's physics core with no network force (:func:`vsgnn.models.hybrid.core_alone`)."""
    prepared, model, units = _run(run_dir, events, folder, whole)
    if core_alone:
        model = hybrid.core_alone(prepared.cfg, _hybrid_of(run_dir, model).features)
    found = _scored(prepared, units, lambda held, steps: rollout.rollout(model, held, steps))
    return {"run": pathlib.Path(run_dir).name, "events": events, "core_alone": core_alone, "stored_force": "nowhere", **found}


def swapped(run_dir: str | pathlib.Path, events: str, where: str, folder=None, whole=None) -> dict:
    """The hybrid run in ``run_dir`` rolled out over its ``events`` with the stored scalar in the
    place of its network's at the steps ``where`` names (:func:`rolled_with_the_stored_force`),
    scored as :func:`error_by_phase` scores a rollout. The swap only outside contact and the
    swap only during contact show which of the two removes what makes the hybrid worse away
    from contact; they stand beside the hybrid itself (`nowhere`) and the core with the stored
    scalar at every step (`throughout`)."""
    if where not in WHERE:
        raise ValueError(f"where is one of {', '.join(WHERE)}; got {where!r}")
    prepared, model, units = _run(run_dir, events, folder, whole)
    model = _hybrid_of(run_dir, model)
    found = _scored(prepared, units, lambda held, steps: rolled_with_the_stored_force(model, held, where, steps))
    return {"run": pathlib.Path(run_dir).name, "events": events, "core_alone": False, "stored_force": where, **found}


# =========================================================================== #
#  The force of the network on its support edges
# =========================================================================== #
def _edges_of(held: rollout.Histories) -> list[dict]:
    """The support edges of the bridge of a set, in their order: the support node each is on and whether it acts
    vertically or horizontally."""
    of_one = held.stack.take(held.version[[0]]).core
    return [{"edge": edge, "node": int(node), "direction": "vertical" if abs(float(along[1])) > abs(float(along[0])) else "horizontal"}
            for edge, (node, along) in enumerate(zip(of_one.support_node.tolist(), of_one.direction.tolist()))]


def _force_numbers(sums: np.ndarray) -> dict:
    """Four sums as numbers: the squared error, the squared given scalar and the squared stored scalar [N^2], and how many values."""
    squared_error, squared_given, squared_stored, values = sums

    def kn(squares: float) -> float | None:
        return 1e-3 * math.sqrt(squares / values) if values else None

    return {"rmse_kn": kn(squared_error), "given_rms_kn": kn(squared_given), "stored_rms_kn": kn(squared_stored), "values": int(values)}


def force_by_edge(run_dir: str | pathlib.Path, events: str, folder=None, whole=None) -> dict:
    """The scalar a hybrid's network gave on its support edges against the stored one, at the
    steps without contact and, beside them, during contact. Over a rollout of the hybrid run in
    ``run_dir`` over its ``events``: per bridge (``bridges``) and support edge (``edges``, each
    with its support ``node`` and its ``direction``), per stretch of :data:`OVER` (``phases``),
    the root mean square of what the scalar its network gave is off the stored one of the same
    step by (``rmse_kn``), of that scalar itself (``given_rms_kn``) and of the stored one
    (``stored_rms_kn``), in kN, with the number of ``values``; and the same over all edges and
    bridges (``pooled``), which for `rollout`, `during` and `elsewhere` is the force block a
    run records (:func:`vsgnn.train.evaluate`). A step that was not estimated gives nothing."""
    prepared, model, units = _run(run_dir, events, folder, whole)
    model = _hybrid_of(run_dir, model)
    steps = prepared.cfg.training.validation.rollout_steps
    bridges, pooled = {}, {over: np.zeros(4) for over in OVER}
    for held in train.sets_of(prepared, units):
        (bridge,) = {unit.run.geometry for unit in held.units}
        rolled = rollout.rollout(model, held, steps)
        history, made = held.features.history, rolled.support_force.shape[1]
        # The scalar of a step stands one row before it in what a rollout gave, and at its own row in what is stored.
        given = model.newtons(rolled.support_force[:, history:]).cpu().double().numpy()                  # (units, steps - H, edges)
        stored = held.scalars(model.forces)[:, history + 1:made + 1].cpu().double().numpy()
        in_contact = held.in_contact[:, :made + 1].cpu().numpy()
        edges = bridges.setdefault(bridge, {"edges": [{**edge, "sums": {over: np.zeros(4) for over in OVER}} for edge in _edges_of(held)]})["edges"]
        for row in range(len(held.units)):
            stretches = _in_stretches(in_contact[row])
            for over in OVER:
                counted = np.isfinite(given[row]) & stretches[over][history + 1:, None]
                for edge in edges:
                    of_edge = counted[:, edge["edge"]]
                    mine, theirs = given[row, of_edge, edge["edge"]], stored[row, of_edge, edge["edge"]]
                    sums = np.array([np.sum((mine - theirs) ** 2), np.sum(mine**2), np.sum(theirs**2), of_edge.sum()], dtype=float)
                    edge["sums"][over] += sums
                    pooled[over] += sums
    for of_bridge in bridges.values():
        of_bridge["edges"] = [{"edge": edge["edge"], "node": edge["node"], "direction": edge["direction"],
                               "phases": {over: _force_numbers(edge["sums"][over]) for over in OVER}} for edge in of_bridge["edges"]]
    return {"run": pathlib.Path(run_dir).name, "events": events, "scalar": model.forces, "units": len(units), "bridges": bridges,
            "pooled": {over: _force_numbers(pooled[over]) for over in OVER}}


def force_of_event(run_dir: str | pathlib.Path, events: str, bridge: str, seed: int | None, record: str, folder=None, whole=None) -> dict:
    """The scalar a hybrid's network gave against the stored one, step by step for one event.
    Of the event ``record`` on the variant ``seed`` of ``bridge`` (None: the design
    bridge) among the ``events`` of the hybrid run in ``run_dir``: per step and support edge
    the scalar its network gave over a rollout (``given_kn``; None at the steps of the
    warm-up, which have none) and the stored one (``stored_kn``), in kN; the flag of every
    step (``in_contact``); the ``edges``; the number of ``steps`` rolled out; and the step ``dt`` [s]."""
    prepared, model, _ = _run(run_dir, events, folder, whole)
    model = _hybrid_of(run_dir, model)
    unit = train.unit_of(prepared, "test" if events == "final" else "val", bridge, seed, record)
    (held,) = train.sets_of(prepared, [unit])
    rolled = rollout.rollout(model, held, prepared.cfg.training.validation.rollout_steps)
    made = rolled.support_force.shape[1]
    given = np.full((made + 1, rolled.support_force.shape[2]), np.nan)
    given[1:] = 1e-3 * model.newtons(rolled.support_force[0]).cpu().double().numpy()
    return {"run": unit.run.file, "events": events, "scalar": model.forces, "dt": held.features.dt, "steps": made, "edges": _edges_of(held),
            "given_kn": [[None if math.isnan(value) else value for value in row] for row in given.tolist()], "stored_kn": (1e-3 * held.scalars(model.forces)[0, :made + 1].cpu().double().numpy()).tolist(),
            "in_contact": held.in_contact[0, :made + 1].cpu().numpy().tolist()}

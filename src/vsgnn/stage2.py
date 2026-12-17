"""The stage-2 hybrid, diagnosed without training.

    stage2.by_event(run_dir)                        # every event of a finished run scored alone: per version of the bridge
    stage2.by_event(run_dir, core_alone=True)       # the same for the core of its config, with no network force
    stage2.with_the_true_laws(run_dir)              # the hybrid of its config with the true bearing laws in the place of its network
    stage2.floor_of_a_step(run_dir)                 # one step at a time: with its network, and with the stored scalar in its place
    stage2.leaning_on(run_dir, "held_back")         # what it leans on over the events on the versions it held back
    stage2.leaves(event, [1.0, 5.0, 20.0])          # where a rollout leaves the truth
    stage2.where_it_leaves(run_dir, "held_back", [1.0, 5.0, 20.0])     # the same of a run's events, with its scalar at that step
    stage2.force_over_the_first(run_dir, "held_back", [300, 1000])     # its scalar against the stored one, early in an event

The diagnosis is that of the stage-2 hybrid of package 3: its core alone with design values;
where its rollout leaves the truth on variant 4, the version it holds back; what it leans on
there; and each stage-1 run of package 3 scored on variant 4 alone.

Everything here looks at a finished run (:func:`vsgnn.train.restored`) over the events it was
scored on with the record that chose its checkpoint: its validation events, and the events on
the versions it held back. No function trains, and none reads a test record.

**What stage 2 gives the core** (:meth:`vsgnn.models.hybrid.Hybrid.core`): the design
masses and bars, the bearings as built, and the Rayleigh pair the model estimates. A
training step is asked for the true increment of the bridge as built. So on every version but
the design bridge the core of a step is not the bridge the increment comes from, and the only
thing the network can move is one scalar per support edge. Two measures say how much that
leaves: :func:`floor_of_a_step` one step at a time, and :func:`with_the_true_laws` over a
rollout, each with exact bearing forces in the place of the trained network's. Neither is a
bound on what a network can score: a force that is not the bearing's can go below them.
"""

from __future__ import annotations

import pathlib
from collections.abc import Mapping, Sequence

import numpy as np

from vsgnn import config, dataset, metrics, rollout, simulate, table, train, variants, verify
from vsgnn.models import hybrid

#: The sets of events a finished run is looked at over: those that chose its checkpoint, and those on the versions it held back.
ROLES = ("val", "held_back")


def _events(prepared: train.Prepared) -> list[tuple[str, dataset.Unit]]:
    """Every event of :data:`ROLES` of the experiment of ``prepared``, with its role."""
    return [(role, unit) for role in ROLES for unit in getattr(prepared.data, role)]


def _named(role: str, unit: dataset.Unit) -> dict:
    """What an event is called (:func:`vsgnn.dataset.described`), with its role."""
    return {"role": role, **dataset.described(unit)}


def _hybrid(run_dir: str | pathlib.Path, folder, whole, changes: Mapping[str, object] | None = None) -> tuple[train.Prepared, hybrid.Hybrid]:
    """The hybrid run in ``run_dir`` as :func:`vsgnn.train.restored` gives it; a black box is refused."""
    prepared, model = train.restored(run_dir, folder, whole, changes=changes)
    if not isinstance(model, hybrid.Hybrid):
        raise ValueError(f"the run {pathlib.Path(run_dir).name} is no hybrid: it has no physics core and no scalar")
    return prepared, model


def by_event(run_dir: str | pathlib.Path, folder=None, whole=None, *, core_alone: bool = False, changes: Mapping[str, object] | None = None) -> dict:
    """The kept checkpoint of the run in ``run_dir`` evaluated over each of its events alone
    (:data:`ROLES`), over as many steps as it validated on: ``events``, each with its run file,
    its ``role``, its ``bridge``, ``version`` and ``record``, and its ``evaluation``
    (:func:`vsgnn.train.evaluate`, without the error over the horizon, which a run records of
    a set and a comparison of the versions does not read). A run records its events pooled;
    here every version of a bridge stands by itself, and ``pooled`` has per set of events the
    rollout over all of its events again (:func:`vsgnn.table.together`). With ``core_alone``
    it is the physics core of the run's config with a network that gives no force
    (:func:`vsgnn.train.core_of`), which the weights of the run have no part in; a black box
    has none. With ``changes`` the run is looked at under changed fields of its config
    (:func:`vsgnn.train.changed_config`): with those of
    :func:`vsgnn.train.changes_to_hold_back`, over further versions it holds back too.
    ``damping_update`` is what the config the run is scored under has of the damping update
    (`model.hybrid.damping_update`), which a hybrid of stage 2 follows and no other model
    reads."""
    prepared, model = (train.core_of(run_dir, folder, whole, changes=changes) if core_alone
                       else train.restored(run_dir, folder, whole, changes=changes))
    steps = prepared.cfg.training.validation.rollout_steps
    events = []
    for role, unit in _events(prepared):
        evaluation = train.evaluate(model, train.sets_of(prepared, [unit]), steps)
        events.append({**_named(role, unit), "evaluation": {name: of for name, of in evaluation.items() if name != "by_horizon"}})
    pooled = {role: table.together([event["evaluation"] for event in events if event["role"] == role]) for role in ROLES if getattr(prepared.data, role)}
    return {"run": pathlib.Path(run_dir).name, "core_alone": core_alone, "changes": dict(changes or {}),
            "damping_update": prepared.cfg.model.hybrid.damping_update, "events": events, "pooled": pooled}


def damping_pairs(run_dir: str | pathlib.Path, folder=None, whole=None, *, changes: Mapping[str, object] | None = None) -> dict:
    """The Rayleigh pair (alpha [1/s], beta [s]) of every event of the run in ``run_dir``
    (:data:`ROLES`), over a rollout of as many steps as it validated on: the estimated pair
    against the true one and the one the model is given. Per event,
    named as in :func:`by_event`: ``actual``, the pair of the bridge as built; ``given``, the
    pair the model is given (in stage 2 the design pair, in stage 1 the bridge's own);
    ``estimated``, the pair the model estimates over the rollout, as
    :func:`vsgnn.train.evaluate` scores it (:attr:`vsgnn.train.Event.estimate`); and
    ``of_the_core``, for the hybrid of stage 2 the mean over the steps after the warm-up of
    the pair its core had, which is the estimate it ran on (None for any other model).
    ``changes`` as in :func:`by_event`."""
    prepared, model = train.restored(run_dir, folder, whole, changes=changes)
    steps, history, events = prepared.cfg.training.validation.rollout_steps, prepared.features.history, []
    for role, unit in _events(prepared):
        (event,) = train.events(prepared, model, [unit], steps=steps)
        of_the_core = None if event.core_pair is None else np.nanmean(event.core_pair[history:], axis=0).tolist()
        events.append({**_named(role, unit), "actual": np.asarray(event.pair).tolist(), "given": np.asarray(event.given_pair).tolist(),
                       "estimated": np.asarray(event.estimate).tolist(), "of_the_core": of_the_core})
    return {"run": pathlib.Path(run_dir).name, "stage": prepared.cfg.graph.parameter_source, "changes": dict(changes or {}), "events": events}


def with_the_true_laws(run_dir: str | pathlib.Path, folder=None, whole=None, *, pair: str = "given") -> dict:
    """The hybrid of the config of the run in ``run_dir`` rolled out over each of its events
    (:data:`ROLES`) with the true bearing laws in the place of its network
    (:func:`vsgnn.verify.laws_as_a_model`): what that hybrid gives with a network that is
    right. In stage 1 that is the hybrid's coupling on the bridge as built. In stage 2 its core
    has the design masses and bars, and what is left is what those leave, with the Rayleigh
    pair ``pair`` in the core: `given`, the pair the model is given (the design pair), or
    `actual`, the pair of the bridge as built. Returns the ``run``, the ``stage``, the
    ``pair`` and the ``events``, each named as in :func:`by_event` with the score of its
    ``rollout`` per group of joints and whether it ``ran_away``; and ``pooled``, per set of
    events the score over all of its events. The weights of the run have no part in it; a
    black box has no core."""
    if pair not in verify.PAIRS:
        raise ValueError(f"pair is one of {', '.join(verify.PAIRS)}; got {pair!r}")
    prepared, _ = _hybrid(run_dir, folder, whole)
    cfg, steps, events, pooled = prepared.cfg, prepared.cfg.training.validation.rollout_steps, [], {}
    for role, unit in _events(prepared):
        (held,) = train.sets_of(prepared, [unit])
        of_bridge = config.with_overrides(cfg, {"data.geometry": unit.run.geometry, "data.mode": unit.run.mode})
        bridge = simulate.build_model(variants.of_seed(of_bridge, unit.run.seed), unit.run.mode)
        scored, ran_away = train.validated(verify.laws_as_a_model(cfg, held, [bridge], pair), [held], steps)
        events.append({**_named(role, unit), "rollout": metrics.as_numbers(scored), "ran_away": ran_away})
        pooled[role] = {group: pooled.get(role, {}).get(group, metrics.NOTHING) + score for group, score in scored.items()}
    return {"run": pathlib.Path(run_dir).name, "stage": cfg.graph.parameter_source, "pair": pair, "events": events,
            "pooled": {role: metrics.as_numbers(scores) for role, scores in pooled.items()}}


def floor_of_a_step(run_dir: str | pathlib.Path, folder=None, whole=None) -> dict:
    """The loss of the hybrid run in ``run_dir`` one step at a time over each of its events
    (:data:`ROLES`), as a training batch scores it, with the true history given and without
    noise (:func:`vsgnn.train.one_step_loss`): ``with_its_network``, and
    ``with_the_stored_scalar``, the same model with the stored scalar of every step in the place
    of what its network gives. The second is what this module calls the floor of a step: what
    the core of the run leaves of the increments when the bearing forces are exactly right. It
    is a level and not a bound: a network can score below it with a force that is not the
    bearing's. In stage 1 the core is the bridge and next to nothing is left; in stage 2 on a
    version that is not the design bridge the design masses and bars leave orders more: the
    core is given design values, and its loss compares to as-built values."""
    prepared, model = _hybrid(run_dir, folder, whole)
    weights, steps, events = prepared.cfg.training.loss_weights, prepared.cfg.training.validation.rollout_steps, []
    for role, unit in _events(prepared):
        sets = train.sets_of(prepared, [unit])
        events.append({**_named(role, unit), "with_its_network": train.one_step_loss(model, sets, weights, steps),
                       "with_the_stored_scalar": train.one_step_loss(model, sets, weights, steps, stored_scalar=True)})
    return {"run": pathlib.Path(run_dir).name, "stage": prepared.cfg.graph.parameter_source, "events": events}


def _of_role(prepared: train.Prepared, role: str) -> list[dataset.Unit]:
    """The events of the set ``role`` of the experiment of ``prepared``; a set it does not have is refused."""
    if role not in ROLES:
        raise ValueError(f"role is one of {', '.join(ROLES)}; got {role!r}")
    units = list(getattr(prepared.data, role))
    if not units:
        raise ValueError(f"{prepared.cfg.experiment.name} has no {role} events")
    return units


def leaning_on(run_dir: str | pathlib.Path, role: str, folder=None, whole=None) -> dict:
    """What the run in ``run_dir`` leans on (:func:`vsgnn.train.leaning`) over the events of its
    set ``role`` (:data:`ROLES`), over as many steps as it validated on. Returns the ``run``,
    the ``role``, the number of ``units`` and the ``leaning``."""
    prepared, model = train.restored(run_dir, folder, whole)
    units = _of_role(prepared, role)
    found = train.leaning(model, train.sets_of(prepared, units), prepared.cfg.training.validation.rollout_steps)
    return {"run": pathlib.Path(run_dir).name, "role": role, "units": len(units), "leaning": found}


def leaves(event: train.Event, limits_mm: Sequence[float]) -> list[dict]:
    """Where the rollout of ``event`` leaves the truth: per limit of ``limits_mm`` the first
    ``step`` at which a joint is further off than the limit
    (:func:`vsgnn.metrics.first_beyond`), its ``time_s``, the ``joint`` that is furthest off
    then and its ``distance_mm``, whether a bearing is ``in_contact`` at that step, and how
    long after the first contact of the event it is (``since_first_contact_s``; negative
    before it, None for an event without contact). A limit that is never passed has None
    throughout."""
    contact = np.nonzero(event.in_contact)[0]
    found = []
    for limit in limits_mm:
        passed = metrics.first_beyond(event.predicted, event.true, limit)
        if passed is None:
            found.append({"limit_mm": float(limit), "step": None, "time_s": None, "joint": None, "distance_mm": None, "in_contact": None,
                          "since_first_contact_s": None})
            continue
        step, joint, distance = passed
        found.append({"limit_mm": float(limit), "step": step, "time_s": float(event.time[step]), "joint": joint, "distance_mm": distance,
                      "in_contact": bool(event.in_contact[step]),
                      "since_first_contact_s": float(event.time[step] - event.time[contact[0]]) if len(contact) else None})
    return found


def where_it_leaves(run_dir: str | pathlib.Path, role: str, limits_mm: Sequence[float], folder=None, whole=None, *, core_alone: bool = False,
                    changes: Mapping[str, object] | None = None) -> dict:
    """Where the rollout of the hybrid run in ``run_dir`` leaves the truth over each event of its
    set ``role``, and its scalar there against the stored one. Per event (``events``, named as
    in :func:`by_event`): ``leaves``, what :func:`leaves` gives per limit, each with
    ``scalars``: of every support edge at that step its number (``edge``), the support ``node``
    it is on, the scalar the network gave (``given_kn``) and the stored one (``stored_kn``), in
    kN; None for a limit that is never passed. With ``core_alone`` the rollout is that of the
    core with no network force, whose scalar is zero. ``changes`` as in :func:`by_event`."""
    prepared, model = _hybrid(run_dir, folder, whole, changes)
    if core_alone:
        model = hybrid.core_alone(prepared.cfg, prepared.features)
    steps, events = prepared.cfg.training.validation.rollout_steps, []
    for unit in _of_role(prepared, role):
        (held,) = train.sets_of(prepared, [unit])
        rolled = rollout.rollout(model, held, steps)
        predicted, true = rollout.displacements_mm(rolled.increments, held.state[:, 0], held.features.norm)[0], rollout.stored_mm(held, steps)[0]
        event = train.Event(unit, prepared.cfg.time.model_dt * np.arange(true.shape[0]), predicted, true, held.in_contact[0, :true.shape[0]].cpu().numpy(),
                            held.sensors_of(0), held.groups_of(0))
        # The scalar of a step stands one row before it in what a rollout gave, and at its own row in what is stored.
        given, stored = model.newtons(rolled.support_force[0]).cpu().double().numpy(), held.scalars(model.forces)[0].cpu().double().numpy()
        on_node = held.stack.take(held.version[[0]]).core.support_node.tolist()
        rows = [{**row, "scalars": None if row["step"] is None else [
                    {"edge": edge, "node": int(node), "given_kn": 1e-3 * float(given[row["step"] - 1, edge]), "stored_kn": 1e-3 * float(stored[row["step"], edge])}
                    for edge, node in enumerate(on_node)]} for row in leaves(event, limits_mm)]
        events.append({**_named(role, unit), "leaves": rows})
    return {"run": pathlib.Path(run_dir).name, "role": role, "core_alone": core_alone, "changes": dict(changes or {}), "events": events}


def force_over_the_first(run_dir: str | pathlib.Path, role: str, steps: Sequence[int], folder=None, whole=None) -> dict:
    """The scalar the network of the hybrid run in ``run_dir`` gave over a rollout of the events
    of its set ``role``, against the stored one: per number of ``steps``, the ``force`` block of
    :func:`vsgnn.train.evaluate` over the first that many steps of every event. Early in an
    event it says whether the scalar is off before the displacements are."""
    prepared, model = _hybrid(run_dir, folder, whole)
    units = _of_role(prepared, role)
    sets = train.sets_of(prepared, units)
    return {"run": pathlib.Path(run_dir).name, "role": role, "units": len(units),
            "over": [{"steps": int(upto), "force": train.evaluate(model, sets, int(upto))["force"]} for upto in steps]}

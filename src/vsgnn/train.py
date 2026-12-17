"""Training of both models, and what a run would cost.

    results = train.train(cfg)                      # one run: trains, validates, keeps the best checkpoint
    results = train.train(cfg, run_dir, resume=True)
    measured = train.timing(cfg)                    # what a run would cost, without training it
    train.projected(measured, windows=288, epochs=12)
    train.leaning(model, sets)                      # what a model leans on: its rollout without the sensors, without its own state

**The hybrid** (`model.rung: full_physics`) trains like the black box, with its own
training step (:func:`loss_terms`): its core makes the step, its network is given the true
closing of the step, and its loss has the force term. In stage 2 the core of a step has
the Rayleigh pair the model estimates from the warm-up of the window the step is of
(:func:`vsgnn.rollout.core_of`).

**One step at a time, on the true history**. A training sample is one step of one
training unit: the model is given the true state of the steps before and the measurements up to
the step, and is asked for the increment of the step. An epoch takes every such step of every
unit in use once, and those of a contact window as often as the oversampling repeats it
(:meth:`vsgnn.dataset.DataSet.epoch`), in batches that hold steps of one bridge each. The units
in use are held in memory (:class:`vsgnn.rollout.Histories`).

**State noise**. The state a model is given of itself is off by a random walk
(:func:`with_state_noise`). The black box is asked for the increment corrected by the same
amount, so that it learns to steer back; the hybrid's core starts from the true state and is
asked for the true increment, so the noise reaches only what its network is given
(:func:`loss_terms`). Its standard deviation ``training.state_noise`` is `share`, the
baseline: ``training.state_noise_share`` times the scale the normaliser divides a displacement
by (:func:`state_noise`); or a value in metres; or `auto`: the root mean square of the one-step
error of a model that was first trained without noise for
``training.state_noise_probe_epochs`` epochs.

**The loss** (:mod:`vsgnn.losses`) is taken on normalised values and every term is logged
whatever its weight.

**Repeatable or fast.** With ``infra.threads: 1`` a run gives the same numbers every time, bit
for bit, and a resumed run those of a run in one go. With several threads, sums are split
differently from run to run, and two runs of one config drift apart like two repetitions.

**Validation** is a rollout over every validation unit (whole events from rest), every
``training.validation.every_epochs`` epochs. The checkpoint that is kept is the one with the
lowest NMSE of the displacements of the group ``training.validation.select_on``.

**What a run leaves** in its folder, outside the repo: `run.json` (the config, the seeds, the
experiment with its runs and its normaliser, the stage, the sensors, the device),
`run.log`, TensorBoard events, `last.pt` after every epoch (a run goes on from it with
``resume=True`` and gives what it would have given in one go), `best.pt`, and at its end
`results.json` with the evaluation of the best checkpoint (the one a run keeps): per group of joints the RMSE in mm
and the NMSE of the rollout, beside a bridge that does not move (`frozen` in the result files); the same one step at a time, beside
persistence; the error over the horizon of the rollout and during contact steps; which
rollouts ran away and were stopped; and what the checkpoint leans on (:func:`leaning`). Where
the experiment has a test set (an earthquake or a bridge the model never trained on), the
same evaluation of that checkpoint on its events stands beside it as ``test``; the test set has
no part in the run before that. Where it holds versions of its bridges back, the same on
the validation record on those versions stands there as ``held_back``.

**What a run cost** stands in `run.json` under ``cost``, written again after
every epoch (:func:`cost_of`): the wall time in total and per epoch, the epoch of the best
checkpoint, the training samples per second, the device, the peak memory and the learning
curve, which is the validation rollout error of the group the checkpoint is chosen on.

A repetition (``training.repetition``) keys the initial weights, the order of the samples and
the state noise, and nothing else.

**A run that goes on from another** (``training.continues``, ``training.optimiser.held_epochs``):
``train(cfg, run_dir, continues=<the folder of the other run>)`` starts at the last checkpoint
of a finished run of the same config, weights and optimiser, and trains the epochs its config
adds at the rate the other run ended on. Its history holds the epochs of the other run and its
own, its kept checkpoint is the best of all of them, and the other run is left as it is
(:func:`continued`).
"""

from __future__ import annotations

import argparse
import concurrent.futures
import contextlib
import dataclasses
import json
import logging
import math
import multiprocessing
import os
import pathlib
import resource
import shutil
import sys
import time
from collections.abc import Mapping, Sequence
from typing import NamedTuple

import numpy as np
import torch
from torch import Tensor

from vsgnn import config, dataset, generate, geometry, graphs, losses, metrics, paths, rollout, seeds, sensors, table
from vsgnn import device as devices
from vsgnn.models import black_box, hybrid

log = logging.getLogger("vsgnn")

#: The steps since the start of a rollout at which the stretches of the error over the horizon begin.
HORIZON_EDGES = (0, 10, 30, 100, 300, 1_000, 3_000, 10_000, 30_000, 100_000, 300_000)

#: What the startup trial times on each device: this many training batches, and this many steps of a rollout.
TRIAL_BATCHES, TRIAL_ROLLOUT_STEPS = 10, 50


# =========================================================================== #
#  The pieces of a run
# =========================================================================== #
@contextlib.contextmanager
def run_log(run_dir: str | pathlib.Path):
    """While it is open, what the package logs goes into `run.log` of ``run_dir`` as well: the
    lines of a run, and with them the line the final-evaluation flag leaves when a test record
    is loaded."""
    run_dir = pathlib.Path(run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    package = logging.getLogger("vsgnn")
    handler = logging.FileHandler(run_dir / "run.log", encoding="utf-8")
    handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(message)s"))
    level = package.level
    package.addHandler(handler)
    package.setLevel(logging.INFO if level == logging.NOTSET else min(level, logging.INFO))
    try:
        yield run_dir / "run.log"
    finally:
        package.removeHandler(handler)
        package.setLevel(level)
        handler.close()


@contextlib.contextmanager
def _threads(count: int | None):
    """torch's CPU arithmetic on ``count`` threads while it is open (None: as it is)."""
    # One thread makes a run repeatable bit for bit; the default leaves torch's own number.
    before = torch.get_num_threads()
    if count is not None:
        torch.set_num_threads(count)
    try:
        yield
    finally:
        torch.set_num_threads(before)


class Prepared(NamedTuple):
    """What a run works with: its data set, the inputs of its model and the sensors of every bridge."""

    cfg: config.Config
    data: dataset.DataSet
    features: graphs.Features
    layouts: dict[str, np.ndarray]      # the joints that carry a sensor: by bridge, or by run file where every run has its own


def prepare(cfg, folder=None, whole=None) -> Prepared:
    """The data set of the experiment of ``cfg`` (in ``folder``, default: where the config puts
    it), the features of its model with the normaliser of the data set, and the sensor layouts
    of the experiment: one per bridge, or with ``sensors.draw: per_run`` one per run of its sets."""
    data = dataset.DataSet(cfg, folder, whole=whole)
    of_sets = [spec for runs in data.runs.values() for spec in runs]
    if cfg.sensors.draw == "per_run":
        # The sensor layout is drawn anew for every run of the data set.
        layouts = {spec.file: sensors.sensor_nodes(geometry.get(spec.geometry), cfg.sensors, spec.file) for spec in of_sets}
    else:
        # One fixed layout per bridge (``sensors.draw: fixed``).
        used = {spec.geometry for spec in of_sets}
        # A bridge that is only tested on has its layout by the same rule.
        layouts = {name: sensors.sensor_nodes(geometry.get(name), cfg.sensors) for name in geometry.every() if name in used}
    return Prepared(cfg, data, graphs.Features(cfg, data.normaliser()), layouts)


def sets_of(prepared: Prepared, units: Sequence[dataset.Unit], on: torch.device | str | None = None) -> list[rollout.Histories]:
    """``units`` of the data set in memory, as tensors on the device ``on``."""
    features = prepared.features
    samples = [prepared.data.load(unit, rollout.needed(features), lead=features.lags[-1]) for unit in units]
    return rollout.histories(samples, features, prepared.layouts, prepared.cfg.training.support_radius, device=on)


def with_state_noise(live: graphs.Live, increment: Tensor, sigma: float, generator: torch.Generator | None) -> tuple[graphs.Live, Tensor]:
    """``live`` with the displacements a model is given of itself off by a random walk, and the
    ``increment`` it is asked for [m] corrected by the same amount.

    The walk runs from the oldest displacement to the newest: every displacement is off by the
    one before it plus one more draw, so the newest is off by the sum of all, with standard
    deviation ``sigma`` [m]. The increment that lands on the truth from there is the true one
    less that sum. Measurements stay as they are."""
    if sigma <= 0:
        return live, increment
    if generator is None:
        raise ValueError("the state noise is drawn from a generator of the seed registry (seeds.torch_generator): none was given")
    frames = live.state.shape[1]
    draws = torch.randn(live.state.shape, generator=generator, dtype=live.state.dtype) * (sigma / math.sqrt(frames))
    walk = torch.cumsum(draws.flip(1), dim=1).flip(1).to(live.state.device)         # the newest displacement comes first
    return live._replace(state=live.state + walk), increment - walk[:, 0]


def batches(sets: Sequence[rollout.Histories], units: Sequence, batch_size: int, rng: np.random.Generator) -> list[tuple[int, np.ndarray, np.ndarray]]:
    """The batches of one epoch over ``units`` (a unit that is named twice is taken twice): every
    step of every unit that can be estimated, once, in an order drawn from ``rng``. A batch is
    (which set, the rows of its units, their steps) and holds steps of one bridge; the bridges
    take turns at random."""
    where = {unit: (which, row) for which, held in enumerate(sets) for row, unit in enumerate(held.units)}
    unknown = [unit for unit in units if unit not in where]
    if unknown:
        raise ValueError(f"{len(unknown)} of the {len(units)} units of the epoch are not among the units that were loaded")
    found = []
    for which, held in enumerate(sets):
        rows = np.array([where[unit][1] for unit in units if where[unit][0] == which], dtype=np.int64)
        if not len(rows):
            continue
        steps = np.arange(held.features.history + 1, held.steps + 1)
        unit_of, step_of = np.repeat(rows, len(steps)), np.tile(steps, len(rows))
        order = rng.permutation(len(unit_of))
        found += [(which, unit_of[part], step_of[part]) for part in np.array_split(order, math.ceil(len(order) / batch_size))]
    return [found[at] for at in rng.permutation(len(found))]


def loss_terms(model, held: rollout.Histories, unit, step, sigma: float = 0.0,
               generator: torch.Generator | None = None, stored_scalar: bool = False) -> tuple[losses.Terms, graphs.Inputs]:
    """The terms of the loss of ``model`` on a batch of single steps of ``held`` (step
    ``step[k]`` of unit ``unit[k]``), with state noise of standard deviation ``sigma`` [m]; and
    the inputs its network was given. With ``stored_scalar`` the hybrid's core is given the
    stored scalar of every step in the place of what its network gives: what a network
    that gave the bearing forces exactly would score, the floor of a step.

    The black box is asked for the increment that lands on the truth from the noisy state.
    The hybrid's core makes the step from the true motion of the step before with the scalars
    its network gives, and the noise is on what the network is given and nowhere else; it is
    asked for the true increment, and its network for the stored scalar of the step."""
    features, norm = held.features, held.features.norm
    unit = torch.as_tensor(unit, dtype=torch.long, device=held.state.device)
    graph, clean = held.live(unit, step)
    true_increment = held.increment(unit, step)
    live, increment = with_state_noise(clean, true_increment, sigma, generator)
    if features.with_force:
        # The noise touches the fed-back state and what is derived from it: the bearing force of the
        # step before, which the hybrid derives from its own state in a rollout.
        # The closing of the step being solved stays the true one under the noise.
        live = live._replace(bearing_force=model.force_under_noise(graph, live.bearing_force, live.state[:, 0] - clean.state[:, 0]))
    inputs = features.assemble(graph, live)
    made = model(inputs)
    asked, region = held.damping[held.version[unit]], held.support_region.repeat(len(unit))
    if stored_scalar:
        if not features.with_force:
            raise ValueError("the stored scalar stands in for what a hybrid's network gives; the black box gives no scalar")
        made = made._replace(support_force=norm.normalise(model.quantity, held.scalar(unit, step, model.forces)).to(made.support_force.dtype))
    if not features.with_force:
        return losses.terms(made.increment, made.damping, norm.normalise("displacement_increment", increment), asked, region,
                            graph.support_node, graph.core.direction), inputs
    # The core starts from the clean true state; the targets are the true increment and the
    # stored scalar of the step, and the force term is on the scalar the network gives.
    stepped = model.apply(*rollout.start_of_the_step(model, held, graph, unit, step), live.ground, made)
    return losses.terms(stepped.increment, made.damping, norm.normalise("displacement_increment", true_increment), asked, region,
                        graph.support_node, graph.core.direction, force=made.support_force,
                        force_target=norm.normalise(model.quantity, held.scalar(unit, step, model.forces))), inputs


# =========================================================================== #
#  Validation and evaluation
# =========================================================================== #
def one_step_loss(model, sets: Sequence[rollout.Histories], weights, steps: int | None = None, batch: int = 2048,
                  stored_scalar: bool = False) -> dict[str, float]:
    """The loss of ``model`` and its terms on every step of the units of ``sets`` that can be
    estimated (of their first ``steps`` steps; default: all), with the true history given and
    without noise: what a training batch scores, on units a model is not trained on. With
    ``stored_scalar`` as :func:`loss_terms` has it: the floor of a step."""
    sums, seen = {}, 0
    with torch.no_grad():
        for held in sets:
            unit, step = torch.meshgrid(torch.arange(len(held.units), device=held.state.device),
                                        torch.arange(held.features.history + 1, held.upto(steps) + 1, device=held.state.device), indexing="ij")
            for units, of_steps in zip(unit.reshape(-1).split(batch), step.reshape(-1).split(batch)):
                found, _ = loss_terms(model, held, units, of_steps, stored_scalar=stored_scalar)
                of_batch = _numbers(losses.as_numbers(found), float(losses.total(found, weights)))
                for name, value in of_batch.items():
                    sums[name] = sums.get(name, 0.0) + value * len(units)
                seen += len(units)
    return {name: total / seen for name, total in sums.items()}


def _nothing() -> dict[str, metrics.Score]:
    return dict.fromkeys(metrics.GROUPS, metrics.NOTHING)


def _stopped(held: rollout.Histories, rolled: rollout.Rolled) -> list[dict]:
    """Of every unit of ``held``, whether its rollout ``rolled`` ran away and was stopped
    (:data:`vsgnn.rollout.RAN_AWAY_M`): its run, and the step and the time of the stop, or None."""
    steps = [int(step) for step in rolled.ran_away_at.tolist()]
    return [{"run": unit.run.file, "at_step": step if step >= 0 else None, "at_s": step * held.features.dt if step >= 0 else None}
            for unit, step in zip(held.units, steps)]


def _added(total: dict, found: dict) -> dict:
    return {name: total[name] + found[name] for name in total}


def _rolled_mm(model, held: rollout.Histories, steps: int | None) -> tuple[np.ndarray, np.ndarray, rollout.Rolled]:
    """A rollout of ``model`` over ``held`` and the truth beside it, both (n_units, steps + 1, n_joints, 2) in mm."""
    rolled = rollout.rollout(model, held, steps)
    return rollout.displacements_mm(rolled.increments, held.state[:, 0], held.features.norm), rollout.stored_mm(held, steps), rolled


#: The steps over which the scalars of a hybrid's rollout are held against the stored ones.
FORCE_OVER = ("rollout", "during_contact", "elsewhere")


def _force_off(model, held: rollout.Histories, rolled: rollout.Rolled) -> dict[str, np.ndarray]:
    """What the scalars of a rollout of the hybrid are off by, per stretch of :data:`FORCE_OVER`
    as three sums that add up over sets: the squared error [N^2], the squared stored scalar
    [N^2] and the number of values. Over every support edge and every step that was estimated;
    a unit that was stopped gives nothing from there on."""
    history, steps = held.features.history, rolled.support_force.shape[1]
    given = model.newtons(rolled.support_force[:, history:]).cpu().double().numpy()                     # (units, steps - H, edges)
    stored = held.scalars(model.forces)[:, history + 1:steps + 1].cpu().double().numpy()
    in_contact = held.in_contact[:, history + 1:steps + 1].cpu().numpy()
    found = {}
    for name, of_steps in zip(FORCE_OVER, (np.ones_like(in_contact), in_contact, ~in_contact)):
        counted = np.isfinite(given) & of_steps[:, :, None]
        found[name] = np.array([np.sum((given - stored)[counted] ** 2), np.sum(stored[counted] ** 2), counted.sum()], dtype=float)
    return found


def _force_numbers(scalar: str, sums: dict[str, np.ndarray]) -> dict:
    """The sums of :func:`_force_off` as a run records them: per stretch the root mean square
    of the error and of the stored scalar itself, in kN, and the number of values."""
    def kn(squares: float, values: float) -> float | None:
        return 1e-3 * math.sqrt(squares / values) if values else None

    return {"scalar": scalar, **{name: {"rmse_kn": kn(squared_error, values), "true_rms_kn": kn(squared_truth, values), "values": int(values)}
                                 for name, (squared_error, squared_truth, values) in sums.items()}}


def _estimate(held: rollout.Histories, rolled: rollout.Rolled) -> Tensor:
    """What ``rolled`` estimates of the damping of each of its units, (n_units, 2), as the model gives it (the normalised
    logarithm of the ratio to the pair it is given): the mean of what it gave over its steps after the warm-up."""
    # A unit that was stopped estimates nothing from there on: the mean is over the steps before. (One that was
    # stopped at its first step has no estimate.)
    return rolled.damping[:, held.features.history:].nanmean(dim=1)


def validated(model, sets: Sequence[rollout.Histories], steps: int | None = None) -> tuple[dict[str, metrics.Score], int]:
    """The score of a rollout of ``model`` over every unit of ``sets`` (over its first ``steps``
    steps; default: all), per group of joints, the units pooled; and how many of the units ran
    away and were stopped (:data:`vsgnn.rollout.RAN_AWAY_M`)."""
    found, ran_away = _nothing(), 0
    for held in sets:
        predicted, true, rolled = _rolled_mm(model, held, steps)
        ran_away += int((rolled.ran_away_at >= 0).sum())
        for unit in range(len(held.units)):
            found = _added(found, metrics.scores(predicted[unit], true[unit], held.groups_of(unit)))
    return found, ran_away


def evaluate(model, sets: Sequence[rollout.Histories], steps: int | None = None) -> dict:
    """The evaluation of ``model`` on the units of ``sets``, as plain numbers, the
    units pooled, per group of joints:

    - ``rollout``: the RMSE in mm and the NMSE of its rollout, and of a bridge that does not move;
    - ``one_step``: the same with the true history given at every step, and of persistence;
    - ``by_horizon``: over the stretches of steps since the start (``edges``): the rollout of
      the ``model`` and the ``frozen`` bridge, and one step at a time ``persistence`` and the
      model (``one_step``);
    - ``by_contact``: the rollout ``during`` the steps at which a bearing is lifted or a stop is
      closed, and ``elsewhere``;
    - ``one_step_rms_mm``: the root mean square of the one-step error of a single direction,
      over all joints and all steps that are estimated, which is what the state noise is
      calibrated on (the walk is drawn per direction);
    - ``damping``: how far the mean damping estimate of a rollout is from the actual alpha and
      beta, as a share of them, averaged over the units (``alpha_error``, ``beta_error``); and
      for the hybrid of stage 2 how far the pair its core had was from them, averaged over the
      steps of a rollout and then over the units (``core_alpha_error``, ``core_beta_error``):
      the estimate from the warm-up, which on an event from rest is an estimate from
      a bridge that does not move yet, and, from the second window length of an event on, the
      estimates the model made again;
    - ``ran_away``: of every unit, whether its rollout ran away and was stopped, with the step
      and the time of the stop (:data:`vsgnn.rollout.RAN_AWAY_M`);
    - ``force``, for the hybrid: the scalar its network gave over the rollout against the stored
      one of the same step, over all support edges, as the root mean square of the error beside
      that of the stored scalar itself, in kN: over all steps (``rollout``), over those
      ``during_contact`` and ``elsewhere``. ``scalar`` says which force it is
      (``model.hybrid.support_force``).
    """
    scores = {kind: {who: _nothing() for who in whose} for kind, whose in (("rollout", ("model", "frozen")),
                                                                         ("one_step", ("model", "persistence")))}
    over_the_horizon = {"model": ("rollout", "model"), "frozen": ("rollout", "frozen"), "persistence": ("one_step", "persistence"),
                        "one_step": ("one_step", "model")}
    contact = {when: {who: _nothing() for who in ("model", "frozen")} for when in ("during", "elsewhere")}
    longest = max(held.upto(steps) for held in sets)
    edges = [edge for edge in HORIZON_EDGES if edge <= longest] + [next(edge for edge in HORIZON_EDGES if edge > longest)]
    horizon = {who: {name: [metrics.NOTHING] * (len(edges) - 1) for name in metrics.GROUPS} for who in over_the_horizon}
    estimated, off, of_the_core, units, ran_away, force_off = metrics.NOTHING, [], [], 0, [], {}
    for held in sets:
        predicted, true, rolled = _rolled_mm(model, held, steps)
        ran_away += _stopped(held, rolled)
        if rolled.support_force is not None:
            force_off = {name: force_off.get(name, 0.0) + sums for name, sums in _force_off(model, held, rolled).items()}
        stepwise = 1e3 * rollout.one_step(model, held, steps).cpu().double().numpy()             # it gives metres
        in_contact = held.in_contact[:, :true.shape[1]].cpu().numpy()
        beyond_warm_up = np.arange(true.shape[1]) > held.features.history
        for unit in range(len(held.units)):
            of_unit = {"rollout": {"model": predicted[unit], "frozen": metrics.frozen(true[unit])},
                       "one_step": {"model": stepwise[unit], "persistence": metrics.persistence(true[unit])}}
            groups = held.groups_of(unit)                                               # of the sensors of this unit
            for kind, whose in of_unit.items():
                for who, found in whose.items():
                    scores[kind][who] = _added(scores[kind][who], metrics.scores(found, true[unit], groups))
            for who, found in of_unit["rollout"].items():
                for name, joints in groups.items():
                    during, elsewhere = metrics.by_contact(found, true[unit], in_contact[unit], joints)
                    contact["during"][who][name], contact["elsewhere"][who][name] = (contact["during"][who][name] + during,
                                                                                    contact["elsewhere"][who][name] + elsewhere)
            for who, (kind, whose) in over_the_horizon.items():
                for name, joints in groups.items():
                    stretches = metrics.by_horizon(of_unit[kind][whose], true[unit], edges, joints)
                    horizon[who][name] = [total + one for total, one in zip(horizon[who][name], stretches)]
            estimated = estimated + metrics.score(stepwise[unit], true[unit], steps=beyond_warm_up)
        # A unit that was stopped at its first step has no estimate, and is left out of the two errors below.
        given = held.features.norm.to_physical("damping_log_ratio", _estimate(held, rolled))
        asked = held.features.norm.to_physical("damping_log_ratio", held.damping[held.version])
        off.append(torch.expm1(given - asked).abs().cpu().double().numpy())
        if rolled.core_pair is not None:
            # The pair the core of a unit was given is scored beside the mean of the per-step estimates.
            # As a ratio to the pair the model is given of that bridge, it is an estimate like the others. With the damping
            # update a core has a pair per step; a unit is off by the mean over the steps it made (a stopped unit has
            # none from its stop on).
            used = torch.log(rolled.core_pair[:, held.features.history:] / held.given_pair()[:, None])
            of_the_core.append(torch.expm1(used - asked[:, None]).abs().nanmean(dim=1).cpu().double().numpy())
        units += len(held.units)
    off = np.concatenate(off)

    def averaged(errors: np.ndarray) -> float | None:
        return float(np.mean(errors[np.isfinite(errors)])) if np.isfinite(errors).any() else None

    of_the_pairs = {"alpha_error": off[:, 0], "beta_error": off[:, 1]}
    if of_the_core:                                                                 # a hybrid of stage 2; no other model has such a pair
        of_the_pairs |= dict(zip(("core_alpha_error", "core_beta_error"), np.concatenate(of_the_core).T))
    return {"units": units, "steps": longest, "rollout": metrics.as_numbers(scores["rollout"]), "one_step": metrics.as_numbers(scores["one_step"]),
            "by_horizon": {"edges": edges, **metrics.as_numbers(horizon)}, "by_contact": metrics.as_numbers(contact),
            "one_step_rms_mm": estimated.per_direction_mm,
            "damping": {name: averaged(errors) for name, errors in of_the_pairs.items()},
            "ran_away": ran_away, **({"force": _force_numbers(model.forces, force_off)} if force_off else {})}


#: A model's own state as its network is given it, in parts: name -> the part of the inputs -> the quantities of the
#: normaliser whose columns are taken away, those that change from step to step
#: (:meth:`vsgnn.graphs.Features.live_columns`). The extension of a bar comes from the displacements of its joints and
#: the state of a bearing from its closing, where a model is given them. What a model is not given at all is left
#: out for it: the black box has no bearing force.
OWN_STATE = {"without its own displacements": {"joint": ("displacement", "displacement_increment"),
                                               "member": ("member_extension", "member_offset", "member_extension_rate")},
             "without the closing of its bearings": {"support": ("bearing_closing",)},
             "without its last bearing force": {"support": ("bearing_force",)}}

#: What :func:`leaning` takes away from what the network of a model is given, one thing at a time: what the sensors
#: measure, and each part of its own state. It also takes that state away all at once.
TAKEN_AWAY = {"without the sensors": {"joint": ("sensor_acceleration",)}, **OWN_STATE}


class _Without(torch.nn.Module):
    """The network of a model with some columns of what it is given replaced by what they are on a bridge at rest."""

    def __init__(self, network, at_rest: graphs.Inputs, columns: dict[str, list[int]]):
        super().__init__()
        self.network, self.at_rest, self.columns = network, at_rest, columns

    def forward(self, inputs: graphs.Inputs):
        changed = {}
        for part, columns in self.columns.items():
            changed[part] = getattr(inputs, part).clone()
            changed[part][:, columns] = getattr(self.at_rest, part)[:, columns]
        return self.network(inputs._replace(**changed))


#: The inputs of a network that the diagnosis of the unseen bridge holds within the range of the training set: the
#: Rayleigh pair a model is given, in the order of :meth:`vsgnn.rollout.Histories.given_pair`.
DAMPING_INPUTS = ("rayleigh_alpha", "rayleigh_beta")


class _InRange(torch.nn.Module):
    """The network of a model with some columns of its global inputs held between two ends."""

    def __init__(self, network, columns: list[int], low: Tensor, high: Tensor):
        super().__init__()
        self.network, self.columns, self.low, self.high = network, columns, low, high

    def forward(self, inputs: graphs.Inputs):
        held = inputs.globals.clone()
        held[:, self.columns] = torch.minimum(torch.maximum(held[:, self.columns], self.low.to(held)), self.high.to(held))
        return self.network(inputs._replace(globals=held))


@contextlib.contextmanager
def held_in_range(model):
    """For as long as the block lasts, the network of ``model`` is given its two damping inputs
    (:data:`DAMPING_INPUTS`) held within the range its normaliser was fitted on
    (:meth:`vsgnn.dataset.Normaliser.fitted_range`): a value outside is replaced by the nearest
    end of that range, a value inside is passed on as it is. For the diagnosis of the unseen
    bridge: a model trained on one bridge is given the pair of another far outside anything it
    trained with. Everything else stays, the pair of the hybrid's core included."""
    features = model.features
    found = features.columns_on("globals", DAMPING_INPUTS)
    ends = [features.norm.fitted_range(quantity) for quantity in found.values()]
    its_own = model.network
    model.network = _InRange(its_own, list(found), torch.as_tensor([low for low, _ in ends]), torch.as_tensor([high for _, high in ends]))
    try:
        yield model
    finally:
        model.network = its_own


def leaning(model, sets: Sequence[rollout.Histories], steps: int | None = None) -> dict[str, dict]:
    """What ``model`` leans on, its own state or the sensors: its rollout over the units of
    ``sets`` as it is, and again with something taken away from what its network is given
    (:data:`TAKEN_AWAY`): the accelerations of every sensor, so that nothing is measured; the
    displacements of a joint's own history (and the extension of a bar that comes from them,
    where a model is given it); the closing of every bearing (and its state, where given); the
    bearing force of the step before; and the last three, the model's own state
    (:data:`OWN_STATE`), all at once. Taken away means that the network is given what it would
    be given of the same bridge at rest under dead load (:meth:`vsgnn.graphs.Features.at_rest`):
    zero for an acceleration, a displacement and a force beyond dead load, and for the closing
    of a bearing where it stands at dead load, which is not the point of contact. For each
    rollout: ``rollout``, the score per group of joints as plain numbers, and ``ran_away``, how
    many of its units were stopped.

    Everything else stays. The rollout still carries the model's state, and the hybrid's core
    its motion: what is taken away is what the network reads of it."""
    features = sets[0].features
    whole = model.network

    def columns_of(spec: dict[str, tuple[str, ...]]) -> dict[str, list[int]]:
        found = {part: features.live_columns(part, scales) for part, scales in spec.items()}
        return {part: columns for part, columns in found.items() if columns}

    def rolled(columns: dict[str, list[int]] | None = None) -> dict:
        scores, ran_away = _nothing(), 0
        for held in sets:
            if columns is not None:
                model.network = _Without(whole, features.at_rest(held.stack.take(held.version)), columns)
            of_set, stopped = validated(model, [held], steps)
            scores, ran_away = _added(scores, of_set), ran_away + stopped
        return {"rollout": metrics.as_numbers(scores), "ran_away": ran_away}

    found = {"as it is": rolled()}
    taken = {name: columns_of(spec) for name, spec in TAKEN_AWAY.items()}
    together = {}
    for name in OWN_STATE:
        for part, columns in taken[name].items():
            together[part] = sorted(together.get(part, []) + columns)
    try:
        for name, columns in {**taken, "without its own state": together}.items():
            if columns:
                found[name] = rolled(columns)
    finally:
        model.network = whole
    return found


# =========================================================================== #
#  A run
# =========================================================================== #
def _refuse_what_is_not_built(cfg) -> None:
    if cfg.model.rung not in ("black_box", "full_physics"):
        raise NotImplementedError(f"model.rung is {cfg.model.rung!r}: the reduced-physics rung is not implemented; use black_box or full_physics")
    if cfg.training.rollout_finetune:
        raise NotImplementedError("training.rollout_finetune: short-rollout fine-tuning is not implemented")
    if cfg.training.noise_source != "random_walk":
        raise NotImplementedError(f"training.noise_source is {cfg.training.noise_source!r}: noise from recorded errors is not implemented")


def _a_model(cfg, features: graphs.Features, on: torch.device) -> black_box.BlackBox | hybrid.Hybrid:
    """The model of the rung of ``cfg`` with the weights of its repetition, on the device
    ``on``; torch's own generator is left where it was."""
    with torch.random.fork_rng(devices=[]):
        seeds.seed_torch("torch_init", "repetition", cfg.training.repetition)
        return (hybrid.Hybrid if cfg.model.rung == "full_physics" else black_box.BlackBox)(cfg, features).to(on)


def _synchronised(on: torch.device) -> None:
    if on.type == "mps":
        torch.mps.synchronize()


def _seconds_per_batch(cfg, held: rollout.Histories, on: torch.device) -> float:
    """What one training batch of the config takes on the device ``on`` (after two that are not timed)."""
    held = held.to(on)
    model = _a_model(cfg, held.features, on)
    optimiser = torch.optim.Adam(model.parameters(), lr=cfg.training.optimiser.lr)
    of_trial = batches([held], held.units, cfg.training.optimiser.batch_size, seeds.rng("checks", "benchmark"))[:TRIAL_BATCHES + 2]
    spent = []
    for _, unit, step in of_trial:
        began = time.perf_counter()
        found, _ = loss_terms(model, held, torch.from_numpy(unit).to(on), torch.from_numpy(step).to(on))
        optimiser.zero_grad(set_to_none=True)
        losses.total(found, cfg.training.loss_weights).backward()
        optimiser.step()
        _synchronised(on)
        spent.append(time.perf_counter() - began)
    return float(np.mean(spent[2:] or spent))                                       # the first two warm the device up


def _seconds_per_rollout_step(cfg, held: rollout.Histories, on: torch.device) -> float:
    """What one step of a rollout over ``held`` takes on the device ``on``."""
    held = held.to(on)
    model = _a_model(cfg, held.features, on)
    warm_up = held.features.history
    rollout.rollout(model, held, warm_up + 5)
    _synchronised(on)
    started = time.perf_counter()
    rollout.rollout(model, held, warm_up + TRIAL_ROLLOUT_STEPS)
    _synchronised(on)
    return (time.perf_counter() - started) / TRIAL_ROLLOUT_STEPS


def _stage(cfg) -> dict:
    """The stage a config is in, as a run records it."""
    return {"parameter_source": cfg.graph.parameter_source, "number": {"as_built": 1, "design": 2}[cfg.graph.parameter_source]}


def _numbers(found: dict[str, float], total: float) -> dict[str, float]:
    return {**found, "total": total}


def _written(path: pathlib.Path, content: dict) -> None:
    """``content`` as JSON in ``path``, put there in one move: no reader finds half a file."""
    part = path.with_name(path.name + ".part")
    part.write_text(json.dumps(content, indent=1) + "\n")
    os.replace(part, path)


def _peak_memory_mb(of_the_gpu: int | None) -> dict[str, float | None]:
    """The most memory the process has held since it started, and the most the Metal driver had
    allocated at the end of an epoch (``of_the_gpu`` bytes; None when the run does not use it), in MB."""
    held = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss                       # macOS counts bytes, Linux kilobytes
    return {"process": held / (2**20 if sys.platform == "darwin" else 2**10), "mps": None if of_the_gpu is None else of_the_gpu / 2**20}


def cost_of(history: Sequence[dict], best: dict | None, wall_seconds: float, device: dict, peak_memory_mb: dict, select_on: str) -> dict:
    """What a run has cost so far, from the ``history`` of its epochs:

    - ``wall_seconds``: all of it, in every call that made the run: loading, the trial of the
      devices, the probe of the state noise, training, validation, the last evaluation and
      the rollouts of :func:`leaning` after it;
    - ``seconds_per_epoch``: per epoch, its training and its validation;
    - ``best_epoch``: the epoch of the checkpoint that is kept;
    - ``samples_per_second``: single steps of single units per second of training, validation left out;
    - ``device``, ``peak_memory_mb``: as given;
    - ``learning_curve``: per validated epoch the NMSE and the RMSE in mm of the validation
      rollout of the group ``select_on``.
    """
    trained = sum(epoch["training_seconds"] for epoch in history)
    return {"wall_seconds": wall_seconds, "epochs": len(history), "seconds_per_epoch": [epoch["seconds"] for epoch in history],
            "best_epoch": None if best is None else best["epoch"],
            "samples_per_second": sum(epoch["samples"] for epoch in history) / trained if trained > 0 else None,
            "device": device, "peak_memory_mb": peak_memory_mb,
            "learning_curve": [{"epoch": epoch["epoch"], "nmse": epoch["selected"], "rmse_mm": epoch["validation"][select_on]["rmse_mm"]}
                               for epoch in history if "selected" in epoch]}


def probe_of(cfg):
    """The config of the probe that measures the state noise of ``cfg`` under
    ``training.state_noise: auto``: the same run without noise, for
    ``training.state_noise_probe_epochs`` epochs, validated once at its end."""
    epochs = cfg.training.state_noise_probe_epochs
    return config.with_overrides(cfg, {"training.state_noise": 0.0, "training.optimiser.epochs": epochs, "training.optimiser.patience": epochs,
                                       "training.optimiser.held_epochs": 0, "training.continues": None,
                                       "training.validation.every_epochs": epochs})


def state_noise(cfg, norm: dataset.Normaliser) -> float:
    """The standard deviation of the state noise ``training.state_noise`` asks for [m], where it follows from the config and the normaliser of the run: under `share`
    the share ``training.state_noise_share`` of the displacement scale of ``norm``; a value in
    metres as it is. Under `auto` it is the one-step error of a probe, which has to be trained
    first: refused here."""
    asked = cfg.training.state_noise
    if asked == "auto":
        raise ValueError("training.state_noise is auto: the state noise is the one-step error of a probe, which a run trains first")
    if asked == "share":
        # The displacement scale is what the normaliser divides a displacement by.
        return cfg.training.state_noise_share * norm.scales["displacement"].divisor
    return float(asked)


def _noise_of_a_run(cfg, norm: dataset.Normaliser, run_dir: pathlib.Path, folder, whole) -> float:
    """The standard deviation of the state noise of a new run [m]:
    what :func:`state_noise` gives, or under `auto` the one-step error of its probe. A probe
    that an earlier call of the run finished is taken as it stands, and one that was stopped
    goes on."""
    if cfg.training.state_noise != "auto":
        return state_noise(cfg, norm)
    calibration = run_dir / "calibration"
    found = json.loads((calibration / "results.json").read_text()) if (calibration / "results.json").exists() else {}
    if "validation" not in found:
        log.info("state noise: a probe of %d epochs without noise, to measure the one-step error", cfg.training.state_noise_probe_epochs)
        found = train(probe_of(cfg), calibration, folder, whole, resume=(calibration / "last.pt").exists())
    return 1e-3 * found["validation"]["one_step_rms_mm"]


def _picked(cfg, in_memory: rollout.Histories, held_out: rollout.Histories) -> dict:
    """The startup trial: the device for the training batches and the one for the
    rollouts of ``cfg``, with what a batch and a step of a rollout took on each candidate."""
    on, per_batch = devices.pick(cfg.infra.device, lambda candidate: _seconds_per_batch(cfg, in_memory, candidate))
    rolls_on, per_step = devices.pick(cfg.infra.device, lambda candidate: _seconds_per_rollout_step(cfg, held_out, candidate))
    return {"training": on.type, "rollout": rolls_on.type, "threads": torch.get_num_threads(), "seconds_per_batch": per_batch,
            "seconds_per_rollout_step": per_step}


def _devices(cfg, checkpoint: pathlib.Path | None, in_memory: rollout.Histories, held_out: rollout.Histories) -> dict:
    """Where a run computes: one device for its training batches and one for its rollouts, with what a batch and a step of a rollout took in the trial. A run that goes on from
    a last checkpoint, its own or that of another run, stays where the run in the folder
    ``checkpoint`` was started."""
    if checkpoint is not None:
        return json.loads((checkpoint / "run.json").read_text())["device"]
    return _picked(cfg, in_memory, held_out)


def learning_rates(optimisation) -> list[float] | None:
    """The learning rate of every epoch of a run where it is set in advance:
    ``training.optimiser.schedule: exponential``, a rate that falls over the epochs. It
    falls by the same factor from epoch to epoch, from ``lr`` in the first to ``lr_final`` in
    the last of its ``epochs``; the ``held_epochs`` after them have the rate of that last one,
    held constant. None under `plateau`, where the rate is halved when the validation rollout
    has not improved for more than half the patience."""
    if optimisation.schedule == "plateau":
        return None
    fall = optimisation.lr_final / optimisation.lr
    falling = [optimisation.lr * fall ** (epoch / max(optimisation.epochs - 1, 1)) for epoch in range(optimisation.epochs)]
    # The rate that is held is the one the fall computed for its last epoch, not `lr_final` typed again.
    return falling + [falling[-1]] * optimisation.held_epochs


class Streams(NamedTuple):
    """The random streams of one epoch."""

    order: np.random.Generator      # of the samples
    noise: torch.Generator          # of the state
    seeds: dict[str, int]           # what the two were seeded from, for the history of a run


def streams(repetition: int, epoch: int) -> Streams:
    """The streams that epoch ``epoch`` of repetition ``repetition`` draws the order of its
    samples and its state noise from: `shuffle` and `state_noise` of the seed registry, keyed
    by both numbers. A resumed run therefore draws what a run in one go draws."""
    key = ("repetition", repetition, "epoch", epoch)
    return Streams(seeds.rng("shuffle", *key), seeds.torch_generator("state_noise", *key),
                   {name: seeds.entropy(name, *key) for name in ("shuffle", "state_noise")})


@dataclasses.dataclass
class Progress:
    """How far a run has got, as its last checkpoint keeps it beside the weights."""

    history: list[dict] = dataclasses.field(default_factory=list)      # one entry per epoch
    best: dict | None = None                                           # the epoch of the checkpoint that is kept, and what it scored
    since_best: int = 0                                                # epochs since then
    first_batch: dict | None = None                                    # the loss before the first update
    wall_seconds: float = 0.0                                          # what the calls before this one took
    most_on_the_gpu: int | None = None                                 # bytes the Metal driver had allocated at most; None on the CPU


def _epoch(model, optimiser, in_memory: Sequence[rollout.Histories], of_epoch, sigma: float, noise: torch.Generator, training) -> dict:
    """One epoch of training over the batches ``of_epoch``: the mean of every term of the loss,
    what was watched on the way, and the loss of the first batch before its update."""
    on = next(model.parameters()).device
    sums, seen, first = {}, 0, None
    watch = {"largest_input": dict.fromkeys(graphs.PARTS, 0.0), "largest_gradient": 0.0, "clipped": 0, "largest_batch_loss": 0.0}
    model.train()
    for which, unit, step in of_epoch:
        found, inputs = loss_terms(model, in_memory[which], torch.from_numpy(unit).to(on), torch.from_numpy(step).to(on), sigma, noise)
        loss = losses.total(found, training.loss_weights)
        optimiser.zero_grad(set_to_none=True)
        loss.backward()
        gradient = float(torch.nn.utils.clip_grad_norm_(model.parameters(), training.optimiser.grad_clip))
        optimiser.step()
        of_batch = _numbers(losses.as_numbers(found), float(loss.detach()))
        first = of_batch if first is None else first
        for name, value in of_batch.items():
            sums[name] = sums.get(name, 0.0) + value * len(unit)
        seen += len(unit)
        # The long tails of the inputs are watched, not limited.
        for part in graphs.PARTS:
            values = getattr(inputs, part)
            if values.numel():
                watch["largest_input"][part] = max(watch["largest_input"][part], float(values.abs().max()))
        watch["largest_gradient"] = max(watch["largest_gradient"], gradient)
        watch["clipped"] += gradient > training.optimiser.grad_clip
        watch["largest_batch_loss"] = max(watch["largest_batch_loss"], of_batch["total"])
    _synchronised(on)
    return {"train": {name: total / seen for name, total in sums.items()}, "batches": len(of_epoch), "samples": seen,
            "watch": {**watch, "clipped": watch["clipped"] / len(of_epoch)}, "first_batch": first}


def continued(cfg, source: str | pathlib.Path) -> dict:
    """What a run of ``cfg`` goes on from, the finished run in the folder ``source``, as its
    record names it: the ``run``, the ``commit`` it was started with and the ``epochs`` it had.
    Refused by name where that run is not one to go on from: a folder that holds no run
    (FileNotFoundError); a run of another experiment than ``training.continues`` names, one that
    has not ended by its epochs, one that leaves nothing to add, or one whose config differs
    from ``cfg`` in more than the name of the experiment, the experiment it goes on from and the
    epochs it adds (ValueError). Nothing is loaded for it. Two more refusals need what a run
    loads, and come in the run itself before it writes anything: a run trained with another
    normaliser than the data set of ``cfg`` has, and a last checkpoint that is not of the last
    epoch of its results."""
    source = pathlib.Path(source)
    if cfg.training.continues is None:
        raise ValueError(f"the config of {cfg.experiment.name} goes on from no run (training.continues is null), and was given {source}")
    missing = [name for name in ("run.json", "last.pt", "best.pt") if not (source / name).exists()]
    if missing:
        raise FileNotFoundError(f"{source} holds no run to go on from: {', '.join(missing)} missing")
    told = json.loads((source / "run.json").read_text())
    of_source = config.from_record(told["config"])[0]
    if of_source.experiment.name != cfg.training.continues:
        raise ValueError(f"{source} holds a run of {of_source.experiment.name}; the config of {cfg.experiment.name} goes on from "
                         f"a run of {cfg.training.continues} (training.continues)")
    results = json.loads((source / "results.json").read_text()) if (source / "results.json").exists() else {}
    if results.get("stopped") != "epochs" or "validation" not in results:
        raise ValueError(f"the run in {source} has not ended by its epochs ({results.get('stopped', 'no results')}): a run goes on from "
                         "where another ended")
    differs = [change for change in table.changes(config.to_dict(cfg), config.to_dict(of_source))
               if change.partition("=")[0] not in ("training.continues", "training.optimiser.held_epochs")]
    if differs:
        raise ValueError(f"the config of {cfg.experiment.name} differs from the run it goes on from ({source.name}) in more than the "
                         f"epochs it adds: {'; '.join(differs)}")
    epochs = len(results["history"])
    if cfg.training.optimiser.epochs_in_all <= epochs:
        raise ValueError(f"the run in {source} had {epochs} epochs and the config of {cfg.experiment.name} has "
                         f"{cfg.training.optimiser.epochs_in_all} in all: nothing to add")
    return {"run": source.name, "commit": told["commit"], "epochs": epochs}


def train(cfg, run_dir: str | pathlib.Path | None = None, folder=None, whole=None, resume: bool = False,
          stop_after: int | None = None, continues: str | pathlib.Path | None = None) -> dict:
    """One training run of the model of ``cfg``, the black box or the hybrid (see the module text). ``run_dir`` is its
    folder (default: a new one under the runs directory, named after the experiment);
    ``folder`` and ``whole`` say where the data set is and which runs it has, as for
    :class:`vsgnn.dataset.DataSet`. ``resume`` goes on from the last checkpoint of ``run_dir``;
    ``stop_after`` ends this call after that many epochs. ``continues`` is the folder of the
    finished run a run of a config with ``training.continues`` goes on from (:func:`continued`);
    a resumed run has a checkpoint of its own and does not read it. Returns what `results.json` holds."""
    _refuse_what_is_not_built(cfg)
    if run_dir is None:
        run_dir = paths.runs_dir(cfg.storage.runs_dir) / f"{cfg.experiment.name}_r{cfg.training.repetition}_{time.strftime('%Y%m%d-%H%M%S')}"
    run_dir = paths.outside_repo(run_dir, "a training run")
    if resume and not (run_dir / "last.pt").exists():
        raise FileNotFoundError(f"nothing to resume in {run_dir}: it holds no last.pt")
    if not resume and (run_dir / "last.pt").exists():
        raise FileExistsError(f"{run_dir} holds a run already; resume=True goes on with it")
    source = None if resume or continues is None else pathlib.Path(continues)
    if not resume and continues is None and cfg.training.continues is not None:
        raise ValueError(f"the config of {cfg.experiment.name} goes on from a run of {cfg.training.continues} (training.continues): "
                         "name the folder of that run (continues)")
    with run_log(run_dir), _threads(cfg.infra.threads):
        return _run(cfg, run_dir, folder, whole, resume, stop_after, source)


def _run(cfg, run_dir: pathlib.Path, folder, whole, resume: bool, stop_after: int | None, source: pathlib.Path | None = None) -> dict:
    from torch.utils.tensorboard import SummaryWriter

    started, commit = time.time(), paths.commit()                                   # the code this run is started with
    # What a run that goes on from another (``source``) is refused for by its records is refused here, before the
    # data set is loaded (:func:`continued`). A resumed one says in its record what it went on from.
    went_on_from = continued(cfg, source) if source is not None else None
    if resume:
        went_on_from = json.loads((run_dir / "run.json").read_text()).get("continues")
    training, optimisation, validation = cfg.training, cfg.training.optimiser, cfg.training.validation
    repetition = training.repetition
    prepared = prepare(cfg, folder, whole)
    data, features = prepared.data, prepared.features
    in_memory, held_out = sets_of(prepared, data.in_use), sets_of(prepared, data.val)
    log.info("run %s: experiment %s, stage %s, repetition %d, %d training units in memory, %d validation units", run_dir.name,
             cfg.experiment.name, cfg.graph.parameter_source, repetition, len(data.in_use), len(data.val))
    checkpoint = run_dir if resume else source                                      # the folder whose last checkpoint this call goes on from
    if source is not None and json.loads((source / "run.json").read_text())["normaliser"] != features.norm.hash:
        raise ValueError(f"the run in {source} was trained with the normaliser {json.loads((source / 'run.json').read_text())['normaliser']}; "
                         f"the data set of {cfg.experiment.name} has {features.norm.hash}")
    where = _devices(cfg, checkpoint, in_memory[0], held_out[0])
    on, rolls_on = torch.device(where["training"]), torch.device(where["rollout"])
    in_memory, held_out = [held.to(on) for held in in_memory], [held.to(rolls_on) for held in held_out]

    # ---- the model and what it is trained with
    previous = torch.load(checkpoint / "last.pt", weights_only=False) if checkpoint is not None else None
    sigma = _noise_of_a_run(cfg, features.norm, run_dir, folder, whole) if previous is None else previous["state_noise_m"]
    log.info("state noise: a random walk of %.4f mm on the newest displacement, %s", 1e3 * sigma,
             "on what the network is given; the core starts from the true state" if features.with_force else "the target corrected")
    model = _a_model(cfg, features, on)
    twin = model if rolls_on == on else _a_model(cfg, features, rolls_on)          # the same weights, where the rollouts run
    # Adam, and the learning rate halved when the validation rollout has not improved for more than half the patience.
    optimiser = torch.optim.Adam(model.parameters(), lr=optimisation.lr)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimiser, mode="min", factor=0.5, patience=max(optimisation.patience // 2, 1))
    set_in_advance = learning_rates(optimisation)                                   # Under `exponential`; the plateau rule then rests
    progress = Progress(most_on_the_gpu=0 if "mps" in (on.type, rolls_on.type) else None)
    if previous is not None:
        model.load_state_dict(previous["model"])
        optimiser.load_state_dict(previous["optimiser"])
        scheduler.load_state_dict(previous["scheduler"])
        progress = Progress(**previous["progress"])
    spent_before = progress.wall_seconds
    if source is not None:
        if previous["epoch"] != went_on_from["epochs"]:
            raise ValueError(f"the last checkpoint of the run in {source} is of epoch {previous['epoch']}; its results hold "
                             f"{went_on_from['epochs']} epochs")
        # What the other run had cost at that checkpoint: the cost of this run counts on from it. Its kept checkpoint is
        # the best so far, and stays the best of all the epochs unless a further one is better.
        went_on_from = {**went_on_from, "wall_seconds": spent_before}
        shutil.copyfile(source / "best.pt", run_dir / "best.pt")
        log.info("goes on from %s (commit %s) after its epoch %d, at the learning rate %.3g", went_on_from["run"], went_on_from["commit"],
                 went_on_from["epochs"], set_in_advance[went_on_from["epochs"]])

    def cost() -> dict:
        return cost_of(progress.history, progress.best, spent_before + time.time() - started,
                       {name: where[name] for name in ("training", "rollout", "threads")}, _peak_memory_mb(progress.most_on_the_gpu),
                       validation.select_on)

    stage = _stage(cfg)
    told = {"experiment": data.record(), "stage": stage, "normaliser": features.norm.hash, "repetition": repetition,
            "state_noise_m": sigma, "weights": sum(weights.numel() for weights in model.parameters()), "inputs": features.widths,
            "sensors": {name: [int(node) for node in layout] for name, layout in prepared.layouts.items()}, "device": where,   # by bridge, or by run
            "commit": commit, "seeds": seeds.manifest(), "config": config.to_dict(cfg),
            **({} if went_on_from is None else {"continues": went_on_from})}
    _written(run_dir / "run.json", {**told, "cost": cost()})

    writer = SummaryWriter(str(run_dir / "tensorboard"))
    stopped, done_here = "epochs", 0
    for epoch in range(len(progress.history) + 1, optimisation.epochs_in_all + 1):
        if progress.best is not None and optimisation.patience and progress.since_best >= optimisation.patience:
            stopped = "patience"
            break
        if stop_after is not None and done_here >= stop_after:
            stopped = "stop_after"
            break
        began = time.time()
        drawn = streams(repetition, epoch)
        if set_in_advance is not None:
            for group in optimiser.param_groups:
                group["lr"] = set_in_advance[epoch - 1]
        trained = _epoch(model, optimiser, in_memory, batches(in_memory, data.epoch(epoch), optimisation.batch_size, drawn.order), sigma,
                         drawn.noise, training)
        before_any_update = trained.pop("first_batch")
        progress.first_batch = before_any_update if progress.first_batch is None else progress.first_batch
        of_this = {"epoch": epoch, **trained, "seeds": drawn.seeds, "training_seconds": time.time() - began,
                   "lr": optimiser.param_groups[0]["lr"]}

        if epoch % validation.every_epochs == 0 or epoch in (optimisation.epochs, optimisation.epochs_in_all):
            if twin is not model:
                twin.load_state_dict(model.state_dict())
            scored, ran_away = validated(twin, held_out, validation.rollout_steps)
            selected = scored[validation.select_on].nmse
            if set_in_advance is None:
                scheduler.step(selected)
            improved = progress.best is None or selected < progress.best["selected"]
            if improved:
                progress.best, progress.since_best = {"epoch": epoch, "selected": selected, "on": validation.select_on}, 0
                torch.save({"epoch": epoch, "selected": selected, "model": model.state_dict()}, run_dir / "best.pt")
            else:
                progress.since_best += validation.every_epochs
            of_this.update(validation=metrics.as_numbers(scored), selected=selected, best=improved, ran_away=ran_away,
                           validation_loss=one_step_loss(twin, held_out, training.loss_weights, validation.rollout_steps))
            log.info("epoch %d: loss %.4e (all nodes %.4e), on the validation events %.4e; validation rollout NMSE of the %s group %.4e%s%s",
                     epoch, of_this["train"]["total"], of_this["train"]["all"], of_this["validation_loss"]["total"], validation.select_on,
                     selected, " *" if improved else "", f"; {ran_away} rollouts ran away and were stopped" if ran_away else "")
            for name, one in scored.items():
                writer.add_scalar(f"validation/nmse/{name}", one.nmse, epoch)
                writer.add_scalar(f"validation/rmse_mm/{name}", one.rmse_mm, epoch)
            for name, value in of_this["validation_loss"].items():
                writer.add_scalar(f"loss/validation/{name}", value, epoch)
        for name, value in of_this["train"].items():
            writer.add_scalar(f"loss/train/{name}", value, epoch)
        writer.add_scalar("learning_rate", of_this["lr"], epoch)
        of_this["seconds"] = time.time() - began
        progress.history.append(of_this)
        done_here += 1
        if progress.most_on_the_gpu is not None:
            progress.most_on_the_gpu = max(progress.most_on_the_gpu, torch.mps.driver_allocated_memory())
        progress.wall_seconds = spent_before + time.time() - started
        torch.save({"epoch": epoch, "model": model.state_dict(), "optimiser": optimiser.state_dict(), "scheduler": scheduler.state_dict(),
                    "state_noise_m": sigma, "progress": dataclasses.asdict(progress)}, run_dir / "last.pt")
        _written(run_dir / "run.json", {**told, "cost": cost()})
    writer.close()

    results = {"run": run_dir.name, "experiment": cfg.experiment.name, "stage": stage, "normaliser": features.norm.hash,
               "repetition": repetition, "state_noise_m": sigma, "weights": told["weights"], "first_batch": progress.first_batch,
               "history": progress.history, "best": progress.best, "stopped": stopped}
    if stopped != "stop_after" and progress.best is not None:
        twin.load_state_dict(torch.load(run_dir / "best.pt", weights_only=False)["model"])
        results["validation"] = evaluate(twin, held_out, validation.rollout_steps)
        log.info("best epoch %d: validation rollout RMSE %.3f mm, NMSE %.4e (%s group); one-step RMS %.5f mm", progress.best["epoch"],
                 results["validation"]["rollout"]["model"][validation.select_on]["rmse_mm"], progress.best["selected"], validation.select_on,
                 results["validation"]["one_step_rms_mm"])
        if data.runs["test"]:
            # The test set of the experiment, by the checkpoint the validation events chose.
            # It is loaded here and not before: it has no part in the run until now.
            results["test"] = evaluate(twin, sets_of(prepared, data.test, on=rolls_on), validation.rollout_steps)
            log.info("on the %d test units: rollout RMSE %.3f mm (%s group), the frozen bridge %.3f mm", results["test"]["units"],
                     results["test"]["rollout"]["model"][validation.select_on]["rmse_mm"], validation.select_on,
                     results["test"]["rollout"]["frozen"][validation.select_on]["rmse_mm"])
        if data.runs["held_back"]:
            # The versions an experiment holds back are scored once, at the end, by the checkpoint the validation
            # events chose: the validation record on bridges the run neither trained nor validated on.
            results["held_back"] = evaluate(twin, sets_of(prepared, data.held_back, on=rolls_on), validation.rollout_steps)
            log.info("on the %d held-back units: rollout RMSE %.3f mm (%s group), the frozen bridge %.3f mm", results["held_back"]["units"],
                     results["held_back"]["rollout"]["model"][validation.select_on]["rmse_mm"], validation.select_on,
                     results["held_back"]["rollout"]["frozen"][validation.select_on]["rmse_mm"])
        # The record is written here already. What follows is a measure on top of the run, and must
        # not cost its record.
        _written(run_dir / "results.json", {**results, "cost": cost()})
        # What the best checkpoint leans on, its rollout with something taken away from what its network is given.
        results["leaning"] = leaning(twin, held_out, validation.rollout_steps)
        log.info("its rollout %s", "; ".join(f"{name}: {of['rollout'][validation.select_on]['rmse_mm']:.3f} mm" for name, of in results["leaning"].items()))
    results["cost"] = cost()
    _written(run_dir / "run.json", {**told, "cost": results["cost"]})
    _written(run_dir / "results.json", results)
    return results


# =========================================================================== #
#  What a run would cost, without training it
# =========================================================================== #
def timing(cfg, n_batches: int = 50, folder=None, whole=None) -> dict:
    """What a run of ``cfg`` would cost, measured without training it: the black box, or the
    hybrid with an untrained network. On the devices the startup trial of a run chooses: the
    time of a training batch as an epoch of a run makes it, with the state noise of the config,
    the clipping and the update of the weights, the mean of ``n_batches`` batches after two that
    are not timed; and the time of one validation as a run makes it after an epoch, the rollout
    over every validation unit with its scores and the loss of single steps on them. Under
    ``training.state_noise: auto`` no probe is trained, and the batches are timed without
    noise. ``folder`` and ``whole`` as for :func:`train`. Nothing is written and no weights
    are kept."""
    validation = cfg.training.validation
    with _threads(cfg.infra.threads):
        prepared = prepare(cfg, folder, whole)
        data, features = prepared.data, prepared.features
        in_memory, held_out = sets_of(prepared, data.in_use), sets_of(prepared, data.val)
        where = _picked(cfg, in_memory[0], held_out[0])
        on, rolls_on = torch.device(where["training"]), torch.device(where["rollout"])
        sigma = 0.0 if cfg.training.state_noise == "auto" else state_noise(cfg, features.norm)
        held, trained = in_memory[0].to(on), _a_model(cfg, features, on)
        optimiser, drawn = torch.optim.Adam(trained.parameters(), lr=cfg.training.optimiser.lr), streams(cfg.training.repetition, 1)
        of_epoch = batches([held], held.units, cfg.training.optimiser.batch_size, drawn.order)[:n_batches + 2]
        _epoch(trained, optimiser, [held], of_epoch[:2], sigma, drawn.noise, cfg.training)        # two that are not timed
        began = time.perf_counter()
        _epoch(trained, optimiser, [held], of_epoch[2:], sigma, drawn.noise, cfg.training)
        per_batch = (time.perf_counter() - began) / len(of_epoch[2:])
        model = _a_model(cfg, features, rolls_on)
        held_out = [held.to(rolls_on) for held in held_out]
        began = time.perf_counter()
        validated(model, held_out, validation.rollout_steps)
        _synchronised(rolls_on)
        rolled = time.perf_counter() - began
        one_step_loss(model, held_out, cfg.training.loss_weights, validation.rollout_steps)
        _synchronised(rolls_on)
        single = time.perf_counter() - began - rolled
        most_on_the_gpu = torch.mps.driver_allocated_memory() if "mps" in (on.type, rolls_on.type) else None
        return {"rung": cfg.model.rung, "stage": _stage(cfg)["number"],
                "weights": sum(weights.numel() for weights in model.parameters()), "device": where,
                "state_noise_m": sigma, "batch_size": cfg.training.optimiser.batch_size, "batches": len(of_epoch[2:]),
                "seconds_per_batch": per_batch,
                "samples_per_second": cfg.training.optimiser.batch_size / per_batch,
                "samples_per_window": in_memory[0].steps - features.history, "windows_in_memory": len(data.in_use),
                "validation": {"units": sum(len(held.units) for held in held_out), "steps": max(held.upto(validation.rollout_steps) for held in held_out),
                               "rollout_seconds": rolled, "one_step_seconds": single, "seconds": rolled + single},
                "peak_memory_mb": _peak_memory_mb(most_on_the_gpu)}


def measured_by_a_run(told: dict, results: dict) -> dict:
    """What a finished run says of its own cost (its `run.json` and `results.json`), in the
    form :func:`projected` takes: the training samples per second it recorded, the training
    samples of its first epoch per window in use (more than those of one window where the
    oversampling repeats contact windows), and the seconds of a validation, which is what an epoch that was validated
    took beyond its training."""
    validated = [epoch for epoch in results["history"] if "selected" in epoch]
    return {"samples_per_second": told["cost"]["samples_per_second"],
            "samples_per_window": results["history"][0]["samples"] // told["experiment"]["units_in_use"],
            "validation": {"seconds": float(np.mean([epoch["seconds"] - epoch["training_seconds"] for epoch in validated]))}}


def projected(measured: dict, windows: int, epochs: int) -> dict:
    """The wall time of a run of ``windows`` training windows for ``epochs`` epochs, from what
    :func:`timing` measured: every window once per epoch at the measured samples per second, and
    one validation after every epoch. Loading the windows, the startup trial and the last
    evaluation are left out; the contact windows that the oversampling repeats count only as far
    as ``samples_per_window`` holds them (from :func:`measured_by_a_run` it does)."""
    training = windows * epochs * measured["samples_per_window"] / measured["samples_per_second"]
    validation = epochs * measured["validation"]["seconds"]
    return {"windows": windows, "epochs": epochs, "training_seconds": training, "validation_seconds": validation,
            "seconds": training + validation, "hours": (training + validation) / 3600.0}


# =========================================================================== #
#  A finished run
# =========================================================================== #
class Event(NamedTuple):
    """The rollout of a model over one unit of the data set, in mm about the dead-load state: every joint, the support nodes among them, at every step from the start of the unit."""

    unit: dataset.Unit
    time: np.ndarray                    # (steps + 1,) [s] since the start of the unit
    predicted: np.ndarray               # (steps + 1, n_joints, 2) [mm]: the rollout; its warm-up steps are the truth
    true: np.ndarray                    # (steps + 1, n_joints, 2) [mm]: what OpenSees stored
    in_contact: np.ndarray              # (steps + 1,) bool: a bearing is lifted or a stop is closed
    sensors: np.ndarray                 # the joints that carry a sensor
    groups: dict[str, np.ndarray]       # the groups of joints of the metrics, as masks
    pair: np.ndarray | None = None      # (2,) [1/s, s] the Rayleigh pair of the bridge as built, alpha and beta, to the float32 of
    #                                     what a model is asked for (the pair it is given times what it is asked for of the damping)
    given_pair: np.ndarray | None = None    # (2,) the pair the model is given of it: the same in stage 1, the design pair in stage 2
    core_pair: np.ndarray | None = None     # the hybrid of stage 2: (steps, 2) the pair its core had at every step, its own estimate
    #                                         (row k is step k + 1; NaN in the warm-up). None for every other model
    estimates: dict[int, np.ndarray] | None = None      # the hybrid of stage 2: the steps at which it estimated that pair -> the pair
    #                                                     its core had from that step on: the new estimate, the pair before where
    #                                                     the estimate was no number, NaN where the unit had been stopped
    estimated_pair: np.ndarray | None = None    # (steps, 2) [1/s, s] the pair the model estimated at every step: the pair it is given
    #                                             times the ratio it gave; row k is step k + 1, NaN in the warm-up and once
    #                                             the unit is stopped
    estimate: np.ndarray | None = None      # (2,) [1/s, s] the pair the model estimates over the rollout, as :func:`evaluate` scores it
    #                                         (:func:`_estimate`): the pair it is given times the mean ratio it gave


#: The fields of the config of a finished run that may be changed when it is looked at again (:func:`restored`): the
#: sensor set it is given and the damping update of a stage-2 hybrid over an event. Both leave the
#: weights and the normaliser of the run as they are.
CHANGEABLE = ("sensors.draw", "model.hybrid.damping_update")

#: The fields of the config of a finished run that name further events it is looked at over: versions held back too
#: (:func:`changes_to_hold_back`), and a test set (:func:`changes_to_test_on`). :func:`changed_config` refuses a change
#: of them that moves a run the finished run trained on, validated on or had its normaliser fitted on.
FIELDS_OF_FURTHER_EVENTS = ("data.variant_seeds", "experiment.val.versions", "experiment.hold_back_variants", "experiment.held_back_versions",
                "experiment.test.bridges", "experiment.test.versions", "experiment.test.records", "experiment.test.modes",
                "experiment.test.kinds")


def recorded_config(run_dir: str | pathlib.Path):
    """The config the run in ``run_dir`` recorded (`run.json`). A field the config has gained
    since the run has the baseline's value (:func:`vsgnn.config.from_record`), and is logged."""
    run_dir = pathlib.Path(run_dir)
    cfg, gained = config.from_record(json.loads((run_dir / "run.json").read_text())["config"])
    if gained:
        log.warning("%s was recorded before the config had %s: the baseline's value is taken", run_dir.name, ", ".join(gained))
    return cfg


def restored(run_dir: str | pathlib.Path, folder=None, whole=None, *, changes: Mapping[str, object] | None = None
             ) -> tuple[Prepared, black_box.BlackBox | hybrid.Hybrid]:
    """The model of the run in ``run_dir`` with the weights of its best checkpoint, and what it
    works with: the data set of the config the run recorded. Refused when the normaliser of
    that data set is not the one the run was trained with any more. A field the config has
    gained since the run has the baseline's value (:func:`vsgnn.config.from_record`), and is
    named in the log; the weights still have to fit the model that config describes.

    With ``changes`` (`field: value`) the recorded config is changed before anything is made of
    it (:func:`changed_config`): the same weights on the other sensor set (`sensors.draw`),
    without the damping update of a stage-2 hybrid (`model.hybrid.damping_update`), or over
    further events (:data:`FIELDS_OF_FURTHER_EVENTS`). Any other field is refused."""
    run_dir = pathlib.Path(run_dir)
    return _with_its_weights(run_dir, changed_config(run_dir, changes), folder, whole)


def changed_config(run_dir: str | pathlib.Path, changes: Mapping[str, object] | None):
    """The config the run in ``run_dir`` recorded (:func:`recorded_config`) with the fields
    ``changes`` changed (`field: value`): what the finished run is looked at again under. Only
    two kinds of field may change: those of :data:`CHANGEABLE`, and those of
    :data:`FIELDS_OF_FURTHER_EVENTS`, which name further events (:func:`changes_to_hold_back`, :func:`changes_to_test_on`).
    Any other field is refused (ValueError), and so is a change that moves what the run
    trained on or validated on."""
    run_dir = pathlib.Path(run_dir)
    recorded = recorded_config(run_dir)
    if not changes:
        return recorded
    refused = [field for field in changes if field not in (*CHANGEABLE, *FIELDS_OF_FURTHER_EVENTS)]
    if refused:
        raise ValueError(f"{', '.join(refused)} cannot be changed of the finished run {run_dir.name}: only {' and '.join(CHANGEABLE)} "
                         "leave its weights and its normaliser as they are, and only the fields that name further events "
                         f"({', '.join(FIELDS_OF_FURTHER_EVENTS)}) leave what it trained and validated on")
    cfg = config.with_overrides(recorded, dict(changes))
    # Further events never move the runs the weights, the checkpoint and the normaliser come from: the
    # same run files, in the same order (a subset of the training windows is drawn from them in their order).
    runs_then, runs_now = dataset.experiment_runs(recorded), dataset.experiment_runs(cfg)
    kept = (("train", "trained on", runs_then["train"], runs_now["train"]), ("val", "validated on", runs_then["val"], runs_now["val"]),
            ("normaliser", "had its normaliser fitted on", dataset.normaliser_runs(recorded), dataset.normaliser_runs(cfg)))
    for _, what, then, now in kept:
        if [spec.file for spec in now] != [spec.file for spec in then]:
            raise ValueError(f"the changes {dict(changes)} would move what the finished run {run_dir.name} {what}: a finished run is looked "
                             "at over further events, and those it has are kept")
    return cfg


def changes_to_hold_back(run_dir: str | pathlib.Path, seeds: Sequence[int]) -> dict[str, object]:
    """The changes (:func:`changed_config`) with which the finished run in ``run_dir`` holds the
    variants ``seeds`` back as well: they join the versions of its data set, and the validation
    records on them join its held-back set, beside the versions it held back when it trained.
    ``seeds`` are further versions: none that its data set has, and none twice (ValueError)."""
    cfg = recorded_config(run_dir)
    seeds = [int(seed) for seed in seeds]
    if len(set(seeds)) != len(seeds) or set(seeds) & set(cfg.data.variant_seeds):
        raise ValueError(f"{seeds} are to be further versions: variants the data set of the run {pathlib.Path(run_dir).name} does not have "
                         f"({list(cfg.data.variant_seeds)}), each once")
    held = list(cfg.experiment.held_back_versions) if cfg.experiment.hold_back_variants else []
    return {"data.variant_seeds": [*cfg.data.variant_seeds, *seeds], "experiment.val.versions": [*cfg.experiment.val.versions, *seeds],
            "experiment.hold_back_variants": True, "experiment.held_back_versions": [*held, *seeds]}


def changes_to_test_on(bridges: Sequence[str], versions: Sequence[int | str], records: Sequence[str]) -> dict[str, object]:
    """The changes (:func:`changed_config`) that give a finished run a test set: ``records`` as
    recorded on the ``versions`` (`design`, or the seed of a variant) of ``bridges``, in the
    mode `both`. For the symmetric 2-span that is the five training and validation records as
    recorded, on the design and five as-built versions. The config holds it to the rules of
    every test set (:class:`vsgnn.config.Config`)."""
    return {"experiment.test.bridges": list(bridges), "experiment.test.versions": list(versions), "experiment.test.records": list(records),
            "experiment.test.modes": ["both"], "experiment.test.kinds": ["recorded"]}


def other_events(run_dir: str | pathlib.Path, changes: Mapping[str, object]) -> list[generate.RunSpec]:
    """The runs of the events the finished run in ``run_dir`` is looked at over under
    ``changes`` (:func:`changed_config`) beside those it validated on: of its held-back set,
    then of its test set. :func:`vsgnn.generate.generate` simulates those that are not in the
    data set yet."""
    cfg = changed_config(run_dir, changes)
    return [spec for name in ("held_back", "test") for spec in dataset.runs_of(cfg, cfg.experiment.selection(name))]


def _with_its_weights(run_dir: pathlib.Path, cfg, folder, whole) -> tuple[Prepared, black_box.BlackBox | hybrid.Hybrid]:
    """The data set of ``cfg`` and its model with the weights of the best checkpoint of the run in ``run_dir``,
    refused where the normaliser of that data set is not the one the run was trained with."""
    recorded = json.loads((run_dir / "run.json").read_text())["normaliser"]
    prepared = prepare(cfg, folder, whole)
    if prepared.features.norm.hash != recorded:
        raise ValueError(f"the run {run_dir.name} was trained with the normaliser {recorded}; the data set now has "
                         f"{prepared.features.norm.hash}")
    model = _a_model(cfg, prepared.features, torch.device("cpu"))
    model.load_state_dict(torch.load(run_dir / "best.pt", weights_only=False)["model"])
    return prepared, model


def scored_again(run_dir: str | pathlib.Path, folder=None, whole=None, *, changes: Mapping[str, object] | None = None) -> dict:
    """The best checkpoint of the run in ``run_dir`` evaluated again over the validation events
    of its config, with the fields ``changes`` of that config changed (:func:`restored`). With
    `sensors.draw` changed it is the score on the other sensor set: a run trained with layouts
    that vary and the baseline are both scored on both sets. Returns the ``run``, the
    ``changes``, the ``sensors`` of every event by the file of its run, and the ``evaluation``
    (:func:`evaluate`) over as many steps as the run validated on. Without changes the
    evaluation is the one the run recorded, except for a run whose record lacks a config field that
    changes what a rollout does: a stage-2 hybrid whose record has no
    ``model.hybrid.damping_update`` is rolled out with the damping update here, and was
    validated without it."""
    prepared, model = restored(run_dir, folder, whole, changes=changes)
    sets = sets_of(prepared, prepared.data.val)
    of_events = {unit.run.file: held.sensors_of(row).tolist() for held in sets for row, unit in enumerate(held.units)}
    return {"run": pathlib.Path(run_dir).name, "changes": dict(changes or {}), "sensors": of_events,
            "evaluation": evaluate(model, sets, prepared.cfg.training.validation.rollout_steps)}


def events(prepared: Prepared, model, units: Sequence[dataset.Unit] | None = None, steps: int | None = None) -> list[Event]:
    """The rollout of ``model`` over ``units`` of the data set of ``prepared`` (default: its
    validation events), over their first ``steps`` steps (default: all), in mm beside the truth."""
    units = prepared.data.val if units is None else list(units)
    found = {}
    for held in sets_of(prepared, units):
        predicted, true, rolled = _rolled_mm(model, held, steps)
        time = prepared.cfg.time.model_dt * np.arange(true.shape[1])
        # An event carries the Rayleigh pairs of its bridge, and of a stage-2 hybrid what its core had.
        given, actual = held.given_pair().cpu().double().numpy(), held.actual_pair().cpu().double().numpy()
        of_the_core = None if rolled.core_pair is None else rolled.core_pair.cpu().double().numpy()
        # The estimate of a single step, as a pair. `evaluate` scores the mean of its logarithm over the steps.
        estimated = given[:, None] * np.exp(held.features.norm.to_physical("damping_log_ratio", rolled.damping).cpu().double().numpy())
        over_the_rollout = given * np.exp(held.features.norm.to_physical("damping_log_ratio", _estimate(held, rolled)).cpu().double().numpy())
        for row, unit in enumerate(held.units):
            estimates = None if of_the_core is None else {step: of_the_core[row, step - 1] for step in rolled.estimated_at}
            found[unit] = Event(unit, time, predicted[row], true[row], held.in_contact[row, :true.shape[1]].cpu().numpy(),
                                held.sensors_of(row), held.groups_of(row), pair=actual[row], given_pair=given[row],
                                core_pair=None if of_the_core is None else of_the_core[row], estimates=estimates, estimated_pair=estimated[row],
                                estimate=over_the_rollout[row])
    return [found[unit] for unit in units]


def event_of(run_dir: str | pathlib.Path, role: str, bridge: str, seed: int | None, record: str, folder=None, whole=None, *,
             changes: Mapping[str, object] | None = None) -> Event:
    """The rollout of the kept checkpoint of the run in ``run_dir`` over the one event of its set
    ``role`` that is ``record`` on the variant ``seed`` of ``bridge`` (:func:`unit_of`), over the
    whole event: what a figure shows of one event. ``changes`` as in :func:`restored`."""
    prepared, model = restored(run_dir, folder, whole, changes=changes)
    (event,) = events(prepared, model, [unit_of(prepared, role, bridge, seed, record)])
    return event


def scored_on_both_sensor_sets(run_dir: str | pathlib.Path, folder=None, whole=None) -> dict[str, dict]:
    """The best checkpoint of the run in ``run_dir`` scored on both sensor sets, the fixed layout
    and the drawn ones: over its validation events under each value of `sensors.draw`
    (:func:`scored_again`), its own sensor set without a change, the other with that field
    changed. The count of sensors and the seed of the layouts stay those of the run: `fixed`
    is the one layout of the bridge at that count, which a run trained with a layout per run
    has not trained on either."""
    own = recorded_config(run_dir).sensors.draw
    return {draw: scored_again(run_dir, folder, whole, changes=None if draw == own else {"sensors.draw": draw}) for draw in sensors.DRAWS}


def unit_of(prepared: Prepared, role: str, bridge: str, seed: int | None, record: str) -> dataset.Unit:
    """The one unit of the validation events (``role`` "val"), of the test events ("test") or of
    the events on the versions held back ("held_back") of the experiment of ``prepared`` that
    is ``record`` on the variant ``seed`` of ``bridge`` (None: the design bridge). Refused
    where there is none, or more than one."""
    # An event a figure shows is named in full, not taken as the first that fits.
    if role not in ("val", "test", "held_back"):
        raise ValueError(f"role is val or test or held_back, the events of an experiment; got {role!r}")
    found = [unit for unit in getattr(prepared.data, role) if (unit.run.geometry, unit.run.seed, unit.run.record) == (bridge, seed, record)]
    if len(found) != 1:
        raise ValueError(f"{'no unit' if not found else f'{len(found)} units'} of the {role} events of {prepared.cfg.experiment.name} "
                         f"is {record} on {'the design bridge' if seed is None else f'variant {seed}'} of the {bridge}")
    return found[0]


# =========================================================================== #
#  The diagnosis of a run that fails on a bridge it did not train on
# =========================================================================== #
def _test_events(prepared: Prepared, record: str | None) -> list[dataset.Unit]:
    """The test events of the experiment of ``prepared``; with ``record`` those of that record alone."""
    units = [unit for unit in prepared.data.test if record is None or unit.run.record == record]
    if not units:
        raise ValueError(f"{prepared.cfg.experiment.name} has no test events" + ("" if record is None else f" of {record}"))
    return units


def damping_beyond_the_fit(run_dir: str | pathlib.Path, folder=None, whole=None, *, changes: Mapping[str, object] | None = None) -> dict:
    """For the experiment the run in ``run_dir`` recorded: how far the Rayleigh pair a model is
    given of the bridge of each of its test events lies outside the range its normaliser was
    fitted on, in units of what that normaliser divides by
    (:meth:`vsgnn.dataset.Normaliser.beyond`). ``beyond``: the file of the run of a test event
    -> quantity -> that distance, nothing for a pair within the range; ``scales``: the scale of
    each of the two quantities.

    With ``changes``, fields of that config are changed first: the same for an experiment
    that was not run (for example a normaliser fitted on two bridges). The weights of the run
    have no part in it, so any field may change; a normaliser that is not there yet is fitted."""
    prepared = prepare(config.with_overrides(recorded_config(run_dir), dict(changes or {})), folder, whole)
    norm, beyond = prepared.features.norm, {}
    for held in sets_of(prepared, _test_events(prepared, None)):
        given = held.given_pair().cpu().double().numpy()
        for row, unit in enumerate(held.units):
            beyond[unit.run.file] = {quantity: float(norm.beyond(quantity, given[row, column])) for column, quantity in enumerate(DAMPING_INPUTS)}
    return {"scales": {quantity: norm.scales[quantity]._asdict() for quantity in DAMPING_INPUTS},
            "beyond": {unit.run.file: beyond[unit.run.file] for unit in prepared.data.test}}


def scored_held_in_range(run_dir: str | pathlib.Path, folder=None, whole=None, *, record: str | None = None) -> dict:
    """The best checkpoint of the run in ``run_dir`` evaluated over the test events of its
    config (with ``record``: those of that record alone), over as many steps as the run
    validated on, with its two damping inputs held within the range its normaliser was fitted
    on (:func:`held_in_range`). Returns the ``run``, the ``record`` and the ``evaluation``
    (:func:`evaluate`). For a run whose test bridges lie within that range it is the evaluation
    the run recorded."""
    prepared, model = restored(run_dir, folder, whole)
    with held_in_range(model):
        found = evaluate(model, sets_of(prepared, _test_events(prepared, record)), prepared.cfg.training.validation.rollout_steps)
    return {"run": pathlib.Path(run_dir).name, "record": record, "evaluation": found}


def scored_on_its_test_events(run_dir: str | pathlib.Path, folder=None, whole=None, *, changes: Mapping[str, object] | None = None) -> dict:
    """The best checkpoint of the run in ``run_dir`` evaluated over the test events of its
    config, over as many steps as it validated on. With ``changes`` (:func:`changed_config`)
    the test set is one the run is given now (:func:`changes_to_test_on`): it is scored without
    training. Returns the ``run``, the ``changes`` and the ``evaluation`` (:func:`evaluate`).
    A run over the test set it was started with gives what it recorded at its end; one without
    a test set is refused."""
    prepared, model = restored(run_dir, folder, whole, changes=changes)
    found = evaluate(model, sets_of(prepared, _test_events(prepared, None)), prepared.cfg.training.validation.rollout_steps)
    return {"run": pathlib.Path(run_dir).name, "changes": dict(changes or {}), "evaluation": found}


def scored_on_the_test_events_of(run_dir: str | pathlib.Path, other: str | pathlib.Path, folder=None, whole=None, *, record: str | None = None,
                                 core_alone: bool = False) -> dict:
    """The best checkpoint of the run in ``run_dir``, with its own normaliser and sensors,
    evaluated over the test events of the run in ``other`` (with ``record``: those of that record
    alone), over as many steps as that run validated on. It is the control of a test set: a
    model trained on the bridge of those events, scored through the same path, has to give its
    known numbers. With ``core_alone`` it is the physics core of the hybrid run alone
    (:func:`core_of`). Returns the ``run``, ``events_of``, the ``record``, ``core_alone`` and the
    ``evaluation``. A run over its own test events gives what it recorded."""
    prepared, model = core_of(run_dir, folder, whole) if core_alone else restored(run_dir, folder, whole)
    of_other, _ = restored(other, folder, whole)
    found = evaluate(model, sets_of(prepared, _test_events(of_other, record)), of_other.cfg.training.validation.rollout_steps)
    return {"run": pathlib.Path(run_dir).name, "events_of": pathlib.Path(other).name, "record": record, "core_alone": core_alone, "evaluation": found}


def core_of(run_dir: str | pathlib.Path, folder=None, whole=None, *, changes: Mapping[str, object] | None = None) -> tuple[Prepared, hybrid.Hybrid]:
    """The hybrid run in ``run_dir`` as :func:`restored` gives it, with its physics core alone in
    the place of its model: the hybrid of its config with a network that gives no force
    (:func:`vsgnn.models.hybrid.core_alone`), built with its config and its normaliser. The
    weights of the run have no part in it. A black box has no core and is refused."""
    prepared, model = restored(run_dir, folder, whole, changes=changes)
    if not isinstance(model, hybrid.Hybrid):
        raise ValueError(f"the run {pathlib.Path(run_dir).name} is no hybrid: it has no physics core to score alone")
    return prepared, hybrid.core_alone(prepared.cfg, prepared.features)


def core_scored(run_dir: str | pathlib.Path, folder=None, whole=None, *, record: str | None = None,
                changes: Mapping[str, object] | None = None) -> dict:
    """The physics core of the hybrid run in ``run_dir`` alone (:func:`core_of`), evaluated over
    the test events of the run (with ``record``: those of that record alone), over as many steps
    as the run validated on. With ``changes`` the test events are those of the changed config
    (:func:`changed_config`, :func:`changes_to_test_on`). Returns the ``run``, the ``record`` and
    the ``evaluation``."""
    prepared, alone = core_of(run_dir, folder, whole, changes=changes)
    found = evaluate(alone, sets_of(prepared, _test_events(prepared, record)), prepared.cfg.training.validation.rollout_steps)
    return {"run": pathlib.Path(run_dir).name, "record": record, "changes": dict(changes or {}), "evaluation": found}


def leaning_held_in_range(run_dir: str | pathlib.Path, folder=None, whole=None, *, record: str) -> dict:
    """What a run leans on where it fails: :func:`leaning` of the best checkpoint of the run in
    ``run_dir`` over its test events of ``record``, over as many steps as the run validated on,
    its two damping inputs held in range throughout (:func:`held_in_range`). Returns the
    ``run``, the ``record``, the number of ``units`` and the ``leaning``."""
    prepared, model = restored(run_dir, folder, whole)
    units = _test_events(prepared, record)
    with held_in_range(model):
        found = leaning(model, sets_of(prepared, units), prepared.cfg.training.validation.rollout_steps)
    return {"run": pathlib.Path(run_dir).name, "record": record, "units": len(units), "leaning": found}


def inputs_at_rest(run_dir: str | pathlib.Path, folder=None, whole=None, *, against: str = "test",
                   changes: Mapping[str, object] | None = None) -> dict[str, dict]:
    """The inputs of the bridges a run is tested on against those of the bridges it validated
    on, after normalisation, feature by feature. For every column of what the network of the
    run in ``run_dir`` is given, "part: column" -> the range of its values over the bridges of
    the validation events of the run (``validated``) and over those of its test events
    (``tested``), every bridge at rest under dead load (:meth:`vsgnn.graphs.Features.at_rest`),
    in the normalised units the network is given; and ``beyond``, how far the second range
    lies outside the first, nothing where it lies within. The validation events of a run are
    on the bridges and versions it trained on. With ``against`` "held_back" the second
    range is over the bridges of the events on the versions the run held back, and
    is called ``held_back``. With ``changes`` the run is looked at under changed fields of its
    config (:func:`changed_config`): against a test set it is given now
    (:func:`changes_to_test_on`), or against further versions it holds back
    (:func:`changes_to_hold_back`)."""
    # At rest, what differs between two bridges is what a model is given of the bridges themselves.
    if against not in ("test", "held_back"):
        raise ValueError(f"against is test or held_back, the events whose bridges are held against the validated ones; got {against!r}")
    prepared, _ = restored(run_dir, folder, whole, changes=changes)
    features = prepared.features
    if against == "held_back" and not prepared.data.held_back:
        raise ValueError(f"{prepared.cfg.experiment.name} has no held_back events")

    def ranges(units: Sequence[dataset.Unit]) -> dict[str, tuple[np.ndarray, np.ndarray]]:
        rows: dict[str, list[np.ndarray]] = {part: [] for part in features.columns}
        for held in sets_of(prepared, units):
            given = features.at_rest(held.stack.take(held.version))
            for part in rows:
                rows[part].append(getattr(given, part).cpu().double().numpy())
        return {part: (np.concatenate(of_part).min(axis=0), np.concatenate(of_part).max(axis=0)) for part, of_part in rows.items()}

    validated, tested = ranges(prepared.data.val), ranges(_test_events(prepared, None) if against == "test" else prepared.data.held_back)
    second, found = "tested" if against == "test" else "held_back", {}
    for part, columns in features.columns.items():
        for k, column in enumerate(columns):
            low, high, low_tested, high_tested = (float(values[k]) for values in (*validated[part], *tested[part]))
            found[f"{part}: {column}"] = {"validated": [low, high], second: [low_tested, high_tested], "beyond": max(low - low_tested, high_tested - high, 0.0)}
    return found


# =========================================================================== #
#  The final evaluation
# =========================================================================== #
#: How many processes simulate the runs of a final evaluation, and how many runs are scored side by side.
# Six, as the six versions of a bridge; a run that is scored holds six events, not its training windows.
FINAL_PROCESSES = 6


def final_config(run_dir: str | pathlib.Path, records: Sequence[str]):
    """The config of the final evaluation of the run in ``run_dir``: the config
    the run recorded, with the test records ``records`` as its test set, on the bridges and in
    the modes of its validation events and on every version it validated on or held back,
    and with ``experiment.final_evaluation`` set, which opens those records. A record that
    stays locked (:data:`vsgnn.config.STAYS_LOCKED`) is refused."""
    # The versions of the final evaluation are every version a run lists for its validation events.
    locked = [name for name in records if name in config.STAYS_LOCKED]
    if locked:
        raise ValueError(f"{', '.join(locked)} stays locked: no final evaluation is made on it")
    cfg = recorded_config(run_dir)
    validated = cfg.experiment.val
    return config.with_overrides(cfg, {"experiment.test.bridges": list(validated.bridges), "experiment.test.versions": list(validated.versions),
                                       "experiment.test.records": list(records), "experiment.test.modes": list(validated.modes),
                                       "experiment.final_evaluation": True})


def final_runs(run_dir: str | pathlib.Path, records: Sequence[str]) -> list[generate.RunSpec]:
    """The runs of the final evaluation of the run in ``run_dir``: the test records ``records``
    as recorded (:func:`final_config`). :func:`vsgnn.generate.generate` simulates those that
    are not in the data set yet."""
    cfg = final_config(run_dir, records)
    return dataset.runs_of(cfg, cfg.experiment.selection("test"))


def final_evaluation(run_dir: str | pathlib.Path, records: Sequence[str], folder=None, whole=None, *, commit: str | None = None) -> dict:
    """The final evaluation of the run in ``run_dir``: the test records ``records``, opened once
    at the end, scored with the checkpoint the run kept, over as many steps as the run validated
    on and on the thread count it recorded. Written to `final.json` in the folder of the run
    (:data:`vsgnn.table.FINAL`):

    - ``run``, ``records`` and the ``commit`` that scored it (``commit``, where the caller took
      it before the scoring began; default: the commit of the repo now);
    - ``evaluation``: :func:`evaluate` over the events of :func:`final_runs`;
    - for a run that holds versions back, the same over its events on those versions
      (``held_back``) and over those on the versions it validated on (``validated``), apart;
    - ``leaning``: :func:`leaning` over all of its events, which holds its rollout without the
      sensors.

    The line the final-evaluation flag leaves when a test record is loaded goes into the log of
    the run. `run.json` and `results.json` of the run are not touched. The final evaluation is made once: a
    run that has one gives it back, and is refused for other records (ValueError). The runs of the test records
    have to be in the data set (FileNotFoundError)."""
    run_dir = pathlib.Path(run_dir)
    made = table.final_of(run_dir)
    if made is not None:
        if made["records"] != list(records):
            raise ValueError(f"the final evaluation of the run {run_dir.name} was made on {', '.join(made['records'])}: it is made once"
                             f", and not again on {', '.join(records)}")
        return made
    cfg = final_config(run_dir, records)
    steps, on = cfg.training.validation.rollout_steps, cfg.training.validation.select_on
    with run_log(run_dir), _threads(cfg.infra.threads):
        prepared, model = _with_its_weights(run_dir, cfg, folder, whole)
        sets = sets_of(prepared, prepared.data.test)
        found = {"run": run_dir.name, "records": list(records), "commit": paths.commit() if commit is None else commit,
                 "evaluation": evaluate(model, sets, steps)}
        held_back = set(cfg.experiment.held_back_versions) if cfg.experiment.hold_back_variants else set()
        if held_back:
            apart = {"validated": [unit for unit in prepared.data.test if unit.run.seed not in held_back],
                     "held_back": [unit for unit in prepared.data.test if unit.run.seed in held_back]}
            found.update({name: evaluate(model, sets_of(prepared, units), steps) for name, units in apart.items()})
        found["leaning"] = leaning(model, sets, steps)
        _written(run_dir / table.FINAL, found)
        log.info("the final evaluation of %s on %s: rollout RMSE %.3f mm (%s group), the frozen bridge %.3f mm", run_dir.name, ", ".join(records),
                 found["evaluation"]["rollout"]["model"][on]["rmse_mm"], on, found["evaluation"]["rollout"]["frozen"][on]["rmse_mm"])
    return found


def final_evaluations(run_dirs: Sequence[str | pathlib.Path], records: Sequence[str], folder=None, whole=None,
                      processes: int = FINAL_PROCESSES) -> dict[str, dict]:
    """The final evaluation of several runs. The runs of the test records that are not in the
    data set yet are simulated first, once for all of them, with ``processes`` worker processes;
    then every run is scored (:func:`final_evaluation`), up to ``processes`` of them side by
    side, each in a process of its own. Every run that is scored here records the commit of the
    repo at this call: a file written into the repo while the runs are scored does not put the "+" of a changed tree (:func:`vsgnn.paths.commit`) on an
    evaluation that is made once. Returns run -> what its final evaluation holds, in the order
    given."""
    # The runs of one data set are simulated in one pass, with the config of the first run that asks for them.
    run_dirs, commit = [pathlib.Path(run_dir) for run_dir in run_dirs], paths.commit()
    wanted: dict[pathlib.Path, tuple[object, dict[str, generate.RunSpec]]] = {}
    for run_dir in run_dirs:
        if table.final_of(run_dir) is not None:
            continue
        cfg = final_config(run_dir, records)
        where = pathlib.Path(folder) if folder is not None else generate.dataset_dir(cfg)
        of_folder = wanted.setdefault(where, (cfg, {}))[1]
        of_folder.update({spec.file: spec for spec in generate.missing(final_runs(run_dir, records), where)})
    for where, (cfg, specs) in wanted.items():
        if specs:
            report = generate.generate(cfg, list(specs.values()), processes=min(processes, len(specs)), folder=where)
            if report["failed"] or report["not_started"]:
                raise RuntimeError(f"the runs of the final evaluation were not all simulated into {where}: {len(report['failed'])} failed "
                                   f"({report['failed'][:1]}), {report['not_started']} not started")
    if processes == 1:
        return {run_dir.name: final_evaluation(run_dir, records, folder, whole, commit=commit) for run_dir in run_dirs}
    with concurrent.futures.ProcessPoolExecutor(min(processes, len(run_dirs)), mp_context=multiprocessing.get_context("spawn")) as pool:
        scored = {run_dir.name: pool.submit(final_evaluation, run_dir, list(records), folder, whole, commit=commit) for run_dir in run_dirs}
        return {name: of_run.result() for name, of_run in scored.items()}


def restored_with_its_final_events(run_dir: str | pathlib.Path, folder=None, whole=None) -> tuple[Prepared, black_box.BlackBox | hybrid.Hybrid]:
    """The run in ``run_dir`` as :func:`restored` gives it, with the events of the final
    evaluation it has had as its test set (:func:`final_config`, with the records its
    `final.json` names): for the events a figure shows of that evaluation. A run that has had
    no final evaluation is refused (FileNotFoundError): the test records open with that
    evaluation, and not before it."""
    run_dir = pathlib.Path(run_dir)
    made = table.final_of(run_dir)
    if made is None:
        raise FileNotFoundError(f"the run {run_dir.name} has had no final evaluation (no {table.FINAL} in its folder): the events of that "
                                "evaluation are shown once it is made, and not before")
    return _with_its_weights(run_dir, final_config(run_dir, made["records"]), folder, whole)


def main(arguments: Sequence[str]) -> int:
    """`experiments/run.py`: train the model of a config file, or with `--timing` measure what
    training it would cost. Returns the exit status."""
    parser = argparse.ArgumentParser(prog="experiments/run.py", description="Train the model of a config file.")
    parser.add_argument("config", help="a config file, for example experiments/configs/smoke.yaml")
    parser.add_argument("--set", dest="overrides", action="append", default=[], metavar="FIELD=VALUE",
                        help="change one field of the config, for example training.repetition=1 (may be given several times)")
    parser.add_argument("--run-dir", help="the folder of the run (default: a new one under the runs directory)")
    parser.add_argument("--resume", action="store_true", help="go on from the last checkpoint of --run-dir")
    parser.add_argument("--continues", metavar="FOLDER", help="the folder of the finished run a config with training.continues goes on from")
    parser.add_argument("--timing", type=int, metavar="BATCHES",
                        help="train nothing: time that many training batches and one validation, and say what a run would cost")
    parser.add_argument("--out", metavar="FILE", help="with --timing: also write what was measured as JSON")
    asked = parser.parse_args(arguments)
    cfg = config.load(asked.config, config.parse_overrides(asked.overrides))
    if asked.timing is not None:
        measured = {"commit": paths.commit(), "config": config.to_dict(cfg), **timing(cfg, asked.timing)}
        print(f"{measured['rung']}, stage {measured['stage']}, {measured['weights']:,} weights, on the {measured['device']['training']} "
              f"({measured['device']['threads']} thread): {1e3 * measured['seconds_per_batch']:.1f} ms a batch of {measured['batch_size']}, "
              f"{measured['samples_per_second']:,.0f} samples a second; one validation over {measured['validation']['units']} units of "
              f"{measured['validation']['steps']} steps on the {measured['device']['rollout']}: {measured['validation']['seconds']:.1f} s "
              f"({measured['validation']['rollout_seconds']:.1f} s the rollout, {measured['validation']['one_step_seconds']:.1f} s the single steps)")
        if asked.out:
            _written(paths.outside_repo(asked.out, "the record of a timing"), measured)
        return 0
    results = train(cfg, asked.run_dir, resume=asked.resume, continues=asked.continues)
    print(f"run {results['run']}: experiment {results['experiment']}, stage {results['stage']['number']}, "
          f"{len(results['history'])} epochs, ended by {results['stopped']}")
    if "validation" in results:
        chosen = results["best"]
        of_group = results["validation"]["rollout"]["model"][chosen["on"]]
        print(f"best epoch {chosen['epoch']}: validation rollout of the {chosen['on']} group: RMSE {of_group['rmse_mm']:.3f} mm, "
              f"NMSE {of_group['nmse']:.4f} (the frozen bridge: 1); one step at a time {results['validation']['one_step_rms_mm']:.5f} mm")
    return 0


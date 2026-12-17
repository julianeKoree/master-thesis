"""The results table of a folder of runs.

    table.write(folder)                 # results.csv and results.json beside the runs
    table.rows(folder)                  # one row per run that has its evaluation, with one set of columns
    table.row(run_dir)                  # the row of one run
    table.settled(nmse_by_epoch)        # how far a validation rollout swings after its third epoch
    table.largest_jump(nmse_by_epoch)   # and how far it goes from one epoch to the next
    table.changes(recorded_config)      # what a run changes from the baseline
    table.final_of(run_dir)             # what the final evaluation of a run wrote, in `final.json` beside its record
    table.evaluations(folder, runs, scored)             # the evaluations of several runs over one set of events, as they wrote them
    table.summed_up(evaluations_of_the_repetitions)     # the repetitions of one run: mean and the two ends per group of joints

**A row** holds what every run records, as the run recorded it (`run.json` and `results.json`
of :mod:`vsgnn.train`):

- what the run was: its experiment, model, stage, repetition, commit and normaliser, what its
  config changes from the baseline, and the lists of its training, validation and test sets;
- the scores of the checkpoint it kept, on the validation events (columns `val_...`) and, where
  the experiment has a test set, on its events (`test_...`). Per group of joints: the RMSE in mm
  and the NMSE of the rollout, a bridge that does not move, one step at a time and persistence, during
  contact steps and elsewhere, and over the stretches of the rollout horizon. Then the damping
  errors, for a hybrid of stage 2 also those of the pair its core was given, and for the hybrid
  the force its rollout gave against the stored one;
- where the run has had its final evaluation (`final.json`): the records it was made on and
  the same scores on its events (`final_...`);
- what the checkpoint leans on, on the unmeasured joints;
- the cost: wall time, the epoch that is kept, samples a second, device, peak memory;
- per epoch: the validation rollout NMSE of every group, the learning rate, and the seconds of
  the epoch and of its training; and how far the validation rollout swings (:func:`settled`,
  :func:`largest_jump`).

`results.json` holds the same rows and, per run, what does not fit a row: every epoch as the run
recorded it, the evaluations in full, the record of the experiment and the config.
"""

from __future__ import annotations

import csv
import json
import math
import os
import pathlib
from collections.abc import Sequence
from typing import NamedTuple

from vsgnn import config, metrics

#: The sets of an experiment a row describes, and the sets a run may be scored on with the prefix of their columns.
DESCRIBED, SCORED = ("train", "val", "test"), {"validation": "val", "test": "test", "held_back": "held_back"}

#: The file of the final evaluation of a run, in its folder (:func:`vsgnn.train.final_evaluation`).
FINAL = "final.json"


def _once_learning(nmse_by_epoch: Sequence[float | None], after: int) -> list[float] | None:
    """The validation rollout NMSE of the epochs after epoch ``after`` that have one (an epoch
    without a validation rollout has None), or None where fewer than two have."""
    later = [value for value in nmse_by_epoch[after:] if value is not None]
    return later if len(later) >= 2 else None


def settled(nmse_by_epoch: Sequence[float | None], after: int = 3) -> float | None:
    """How far the validation rollout of a run swings once it has begun to learn: the worst over
    the best NMSE of the epochs after epoch ``after``, over every such epoch and not only the
    kept one. None for a run with fewer than two such epochs."""
    later = _once_learning(nmse_by_epoch, after)
    return None if later is None else max(later) / min(later)


def largest_jump(nmse_by_epoch: Sequence[float | None], after: int = 3) -> float | None:
    """How far the validation rollout of a run goes from one epoch to the next: the largest
    factor between the NMSE of two epochs in a row after epoch ``after``, whichever way. It stands beside
    :func:`settled`, which also counts a rollout that gets better epoch after epoch as one that
    swings. Where not every epoch has a validation rollout, "in a row" is from one that has to
    the next that has. None for a run with fewer than two such epochs."""
    later = _once_learning(nmse_by_epoch, after)
    return None if later is None else max(max(one / other, other / one) for one, other in zip(later, later[1:]))


def changes(recorded: dict, baseline: dict | None = None, prefix: str = "") -> list[str]:
    """What the config ``recorded`` (of a `run.json`) changes from the baseline config (or from
    the config ``baseline``), as `field=value` in the order of the config; the name of the
    experiment is left out. A field that a recorded config does not have takes
    the baseline's value."""
    baseline = config.to_dict(config.load(config.BASELINE)) if baseline is None else baseline
    found = []
    for name, value in baseline.items():
        if name not in recorded or prefix + name == "experiment.name":
            continue
        if isinstance(value, dict) and isinstance(recorded[name], dict):
            found += changes(recorded[name], value, f"{prefix}{name}.")
        elif recorded[name] != value:
            found.append(f"{prefix}{name}={recorded[name] if isinstance(recorded[name], str) else json.dumps(recorded[name])}")
    return found


def final_of(run_dir: str | os.PathLike) -> dict | None:
    """What the final evaluation of the run in ``run_dir`` wrote (:data:`FINAL`,
    :func:`vsgnn.train.final_evaluation`); None for a run that has had none."""
    path = pathlib.Path(run_dir) / FINAL
    return json.loads(path.read_text()) if path.exists() else None


#: The sets of events a run is scored on, by name, and the file each stands in (:func:`evaluations`).
SCORED_IN = {"validation": "results.json", "test": "results.json", "held_back": "results.json", "final": FINAL}


def _scored(where: str | os.PathLike, run: str, scored: str) -> dict:
    """What the run ``run`` in the folder ``where`` wrote of the events ``scored``: its `results.json`, or its `final.json`."""
    if scored not in SCORED_IN:
        raise ValueError(f"scored is one of {', '.join(SCORED_IN)}; got {scored!r}")
    path = pathlib.Path(where) / run / SCORED_IN[scored]
    if not path.exists():
        raise FileNotFoundError(f"the run {run} has no {path.name} in {path.parent}")
    return json.loads(path.read_text())


def _of_runs(where: str | os.PathLike, runs: Sequence[str], scored: str, key: str) -> list[dict]:
    """What each of ``runs`` wrote under ``key`` of the file its events ``scored`` stand in; a run that has none is named."""
    found = []
    for run in runs:
        written = _scored(where, run, scored)
        if key not in written:
            raise KeyError(f"the run {run} has no {key!r} in its {SCORED_IN[scored]}")
        found.append(written[key])
    return found


def evaluations(where: str | os.PathLike, runs: Sequence[str], scored: str) -> list[dict]:
    """The evaluations of ``runs`` in the folder ``where`` over one set of events, in the order
    given: ``scored`` "validation", "test" or "held_back" from the `results.json` of each run,
    "final" from its `final.json` (the ``evaluation`` over all of its events). A run that has
    no such evaluation is named (KeyError; FileNotFoundError where the file is not there)."""
    return _of_runs(where, runs, scored, "evaluation" if scored == "final" else scored)


def leanings(where: str | os.PathLike, runs: Sequence[str], scored: str) -> list[dict]:
    """What each of ``runs`` leans on (:func:`vsgnn.train.leaning`), in the order given: over
    its validation events (``scored`` "validation", from `results.json`) or over the events
    of its final evaluation ("final", from `final.json`)."""
    if scored not in ("validation", "final"):
        raise ValueError(f"what a run leans on is scored on its validation events or in its final evaluation; got {scored!r}")
    return _of_runs(where, runs, scored, "leaning")


def together(parts: Sequence[dict]) -> dict[str, object]:
    """Evaluations over parts of a set of events that share no event, pooled (for example the
    six versions of a bridge, where a run has five versions and the one it holds back apart):
    how many ``units``, and for the model and for a bridge that does not move (``model``,
    ``frozen``) per group of joints the RMSE in mm of the ``rollout`` over all of them, with its number of ``values``. A mean square is a sum
    over values, so the sums of the parts add. Parts that name their events (``ran_away``) and
    share one are refused."""
    if not parts:
        raise ValueError("there is no evaluation to pool")
    events = [one["run"] for part in parts for one in part.get("ran_away", [])]
    twice = sorted({event for event in events if events.count(event) > 1})
    if twice:
        raise ValueError(f"the evaluations share events, which would count twice: {', '.join(twice)}")

    def pooled(who: str, group: str) -> dict[str, float | int]:
        scores = [part["rollout"][who][group] for part in parts]
        values = sum(score["values"] for score in scores)
        return {"rmse_mm": math.sqrt(sum(score["rmse_mm"] ** 2 * score["values"] for score in scores) / values), "values": values}

    return {"units": sum(part["units"] for part in parts),
            "rollout": {who: {group: pooled(who, group) for group in of_groups} for who, of_groups in parts[0]["rollout"].items()}}


def over_repetitions(values: Sequence[float]) -> dict[str, object]:
    """The repetitions of one run summed up: the ``mean`` of ``values``, one per repetition, the
    smallest (``low``) and the largest (``high``) of them, and the ``values`` as given."""
    # The spread of three repetitions is given as their two ends, not as a standard deviation.
    values = [float(value) for value in values]
    if not values:
        raise ValueError("the mean and the spread of a run need at least one repetition")
    return {"mean": sum(values) / len(values), "low": min(values), "high": max(values), "values": values}


#: The parts of an evaluation over which the repetitions of a run are summed up (:func:`summed_up`): name -> where in the
#: evaluation its RMSE per group of joints stands.
OF_AN_EVALUATION = {"rollout": ("rollout", "model"), "frozen": ("rollout", "frozen"), "one_step": ("one_step", "model"),
                    "during_contact": ("by_contact", "during", "model"), "elsewhere": ("by_contact", "elsewhere", "model")}


def _over_groups(blocks: Sequence[dict]) -> dict[str, dict | None]:
    """Per group of joints the RMSE in mm of ``blocks``, one per repetition, over the repetitions; None where one has no number."""
    values = {group: [block[group]["rmse_mm"] for block in blocks] for group in blocks[0]}
    return {group: None if None in of_group else over_repetitions(of_group) for group, of_group in values.items()}


def summed_up(of_repetitions: Sequence[dict]) -> dict[str, object]:
    """The evaluations of the repetitions of one run summed up, each as `results.json`
    (``validation``) or `final.json` (``evaluation``) holds it: how many ``repetitions``; per
    name of :data:`OF_AN_EVALUATION` and group of joints the RMSE in mm over the repetitions
    (:func:`over_repetitions`; None where a repetition has no number, as without a step in
    contact); and ``ran_away``, the units that were stopped in each."""
    if not of_repetitions:
        raise ValueError("the mean and the spread of a run need at least one repetition")
    found: dict[str, object] = {"repetitions": len(of_repetitions)}
    for name, keys in OF_AN_EVALUATION.items():
        blocks = list(of_repetitions)
        for key in keys:
            blocks = [block[key] for block in blocks]
        found[name] = _over_groups(blocks)
    found["ran_away"] = [sum(unit["at_step"] is not None for unit in one["ran_away"]) for one in of_repetitions]
    return found


def leaning_summed_up(of_repetitions: Sequence[dict]) -> dict[str, dict]:
    """What the repetitions of one run lean on, summed up, each as `results.json` holds it
    (``leaning``, :func:`vsgnn.train.leaning`): per rollout, as it is and with something taken
    away, the RMSE in mm per group of joints over the repetitions, and the units that ran away
    in each."""
    if not of_repetitions:
        raise ValueError("the mean and the spread of a run need at least one repetition")
    return {what: {"rollout": _over_groups([one[what]["rollout"] for one in of_repetitions]), "ran_away": [one[what]["ran_away"] for one in of_repetitions]}
            for what in of_repetitions[0]}


def _scores(prefix: str, block: dict | None, best_epoch_loss: dict | None) -> dict[str, object]:
    """The columns of one set of events a run was scored on (the block of
    :func:`vsgnn.train.evaluate`); every column is None where the run has no such set."""
    def of(*keys):
        found = block
        for key in keys:
            found = None if found is None else found.get(key)
        return found

    # Where an evaluation does not say which of its rollouts ran away, that column is empty.
    stopped = of("ran_away")
    columns: dict[str, object] = {f"{prefix}_units": of("units"), f"{prefix}_steps": of("steps"),
                                  f"{prefix}_ran_away": None if stopped is None else sum(one["at_step"] is not None for one in stopped)}
    for group in metrics.GROUPS:
        columns |= {f"{prefix}_rmse_mm_{group}": of("rollout", "model", group, "rmse_mm"), f"{prefix}_nmse_{group}": of("rollout", "model", group, "nmse"),
                    f"{prefix}_frozen_rmse_mm_{group}": of("rollout", "frozen", group, "rmse_mm"),
                    f"{prefix}_one_step_rmse_mm_{group}": of("one_step", "model", group, "rmse_mm"),
                    f"{prefix}_persistence_rmse_mm_{group}": of("one_step", "persistence", group, "rmse_mm"),
                    f"{prefix}_rmse_mm_{group}_in_contact": of("by_contact", "during", "model", group, "rmse_mm"),
                    f"{prefix}_rmse_mm_{group}_elsewhere": of("by_contact", "elsewhere", "model", group, "rmse_mm")}
    columns |= {f"{prefix}_alpha_error": of("damping", "alpha_error"), f"{prefix}_beta_error": of("damping", "beta_error"),
                f"{prefix}_core_alpha_error": of("damping", "core_alpha_error"), f"{prefix}_core_beta_error": of("damping", "core_beta_error"),
                f"{prefix}_force_rmse_kn": of("force", "rollout", "rmse_kn"), f"{prefix}_force_true_rms_kn": of("force", "rollout", "true_rms_kn"),
                f"{prefix}_force_rmse_kn_in_contact": of("force", "during_contact", "rmse_kn"),
                f"{prefix}_force_rmse_kn_elsewhere": of("force", "elsewhere", "rmse_kn"),
                f"{prefix}_force_nmse_one_step": None if best_epoch_loss is None else best_epoch_loss.get("force")}
    edges = of("by_horizon", "edges") or []
    for group in metrics.GROUPS:
        for first, stop, score in zip(edges[:-1], edges[1:], of("by_horizon", "model", group) or []):
            columns[f"{prefix}_rmse_mm_{group}_steps_{first}_to_{stop}"] = score["rmse_mm"]
    return columns


def _read(run_dir: pathlib.Path) -> tuple[dict, dict]:
    return tuple(json.loads((run_dir / name).read_text()) for name in ("run.json", "results.json"))


def continuation(run_dir: str | os.PathLike) -> dict | None:
    """What the run in ``run_dir`` cost by itself where it went on from another (`continues`
    in its `run.json`, :func:`vsgnn.train.continued`); None for a run that did not. Its record
    counts the cost on from what the other run had cost at its last checkpoint, so its own part
    is what lies beyond that:

    - ``run`` and ``commit`` of the run it went on from, and ``from_epoch``, the epochs that run had;
    - ``epochs``: how many it added;
    - ``wall_seconds``: its own wall time: loading, its epochs, the last evaluation and what it leans on;
    - ``seconds_per_epoch``: of each of its own epochs, training and validation;
    - ``samples_per_second``: the training samples of its own epochs over the seconds they trained.
    """
    # The cost of a continuation alone is read from the record of the run, not from its row of the table.
    told, results = _read(pathlib.Path(run_dir))
    before = told.get("continues")
    if before is None:
        return None
    own = results["history"][before["epochs"]:]
    return {"run": before["run"], "commit": before["commit"], "from_epoch": before["epochs"], "epochs": len(own),
            "wall_seconds": results["cost"]["wall_seconds"] - before["wall_seconds"], "seconds_per_epoch": [epoch["seconds"] for epoch in own],
            "samples_per_second": sum(epoch["samples"] for epoch in own) / sum(epoch["training_seconds"] for epoch in own)}


class _Columns(NamedTuple):
    """The columns of one run: those a run has once, and those it has once per epoch."""

    once: dict[str, object]
    by_epoch: dict[str, dict[int, object]]      # what is recorded per epoch -> epoch -> its value


def _columns(run_dir: pathlib.Path) -> _Columns | None:
    """The columns of the run in ``run_dir``; None for a folder that holds no run with its evaluation."""
    if not all((run_dir / name).exists() for name in ("run.json", "results.json")):
        return None
    told, results = _read(run_dir)
    if "validation" not in results:
        return None
    cfg, cost, history, best = told["config"], results["cost"], results["history"], results["best"]
    once: dict[str, object] = {
        "run": run_dir.name, "experiment": told["experiment"]["name"], "model": cfg["model"]["rung"], "stage": told["stage"]["number"],
        "repetition": told["repetition"], "commit": told["commit"], "normaliser": told["normaliser"],
        "changes_from_the_baseline": "; ".join(changes(cfg)), "weights": told["weights"], "state_noise_mm": 1e3 * told["state_noise_m"],
        "units_in_use": told["experiment"]["units_in_use"]}
    for name in DESCRIBED:
        of_set = told["experiment"]["sets"][name]
        once |= {f"{name}_{field}": "+".join(str(value) for value in of_set[field]) for field in ("bridges", "versions", "records")}
    once |= {"selected_on": best["on"], "best_epoch": best["epoch"], "epochs": cost["epochs"], "stopped": results["stopped"]}
    of_best_epoch = history[best["epoch"] - 1].get("validation_loss")
    for name, prefix in SCORED.items():
        once |= _scores(prefix, results.get(name), of_best_epoch if name == "validation" else None)
    # The final evaluation of a run stands in a file of its own beside its record.
    final = final_of(run_dir)
    once |= {"final_records": None if final is None else "+".join(final["records"]), **_scores("final", None if final is None else final["evaluation"], None)}
    for what, of in results.get("leaning", {}).items():
        once[f"leaning_rmse_mm_unmeasured_{what.replace(' ', '_')}"] = of["rollout"]["unmeasured"]["rmse_mm"]
    once |= {"wall_s": cost["wall_seconds"], "mean_s_per_epoch": sum(cost["seconds_per_epoch"]) / len(cost["seconds_per_epoch"]),
             "samples_per_s": cost["samples_per_second"], "device": cost["device"]["training"], "threads": cost["device"]["threads"],
             "peak_memory_mb": cost["peak_memory_mb"]["process"]}
    # The learning curve: every epoch, and how far the rollout swings after the third.
    validated = {epoch["epoch"]: epoch["validation"] for epoch in history if "validation" in epoch}
    curve = [validated.get(epoch["epoch"], {}).get("unmeasured", {}).get("nmse") for epoch in history]
    once |= {"val_nmse_unmeasured_worst_over_best_after_epoch_3": settled(curve), "val_nmse_unmeasured_largest_jump_after_epoch_3": largest_jump(curve)}
    by_epoch = {f"val_nmse_{group}": {number: scored[group]["nmse"] for number, scored in validated.items()} for group in metrics.GROUPS}
    by_epoch |= {name: {epoch["epoch"]: epoch[field] for epoch in history} for name, field in (("lr", "lr"), ("s", "seconds"), ("training_s", "training_seconds"))}
    return _Columns(once, by_epoch)


def _flat(columns: _Columns, by_epoch: Sequence[str], epochs: Sequence[int]) -> dict[str, object]:
    """One row: the columns a run has once, then per quantity of ``by_epoch`` one column per epoch of ``epochs``."""
    return {**columns.once, **{f"{name}_epoch_{epoch:02d}": columns.by_epoch.get(name, {}).get(epoch) for name in by_epoch for epoch in epochs}}


def row(run_dir: str | os.PathLike) -> dict[str, object] | None:
    """The row of the run in ``run_dir`` (see the module text); None for a folder that holds no
    run with its evaluation. Every number is one the run recorded, or derived from those (a count,
    a mean, a ratio or a change of unit). A run that ended before it
    had measured what its checkpoint leans on has a row without those columns."""
    found = _columns(pathlib.Path(run_dir))
    return None if found is None else _flat(found, list(found.by_epoch), sorted({epoch for of in found.by_epoch.values() for epoch in of}))


def rows(where: str | os.PathLike) -> list[dict[str, object]]:
    """The rows of every run with its evaluation in the folder ``where``, by name, with one set
    of columns: a column a run does not have is None for it."""
    found = [one for one in (_columns(run_dir) for run_dir in sorted(pathlib.Path(where).iterdir()) if run_dir.is_dir()) if one is not None]
    once = list(dict.fromkeys(name for one in found for name in one.once))
    by_epoch = list(dict.fromkeys(name for one in found for name in one.by_epoch))
    epochs = sorted({epoch for one in found for of in one.by_epoch.values() for epoch in of})
    return [_flat(one._replace(once={name: one.once.get(name) for name in once}), by_epoch, epochs) for one in found]


def write(where: str | os.PathLike) -> tuple[pathlib.Path, pathlib.Path]:
    """Write the table of the folder ``where``: `results.csv` with the rows of :func:`rows`, and
    `results.json` with the same rows and, per run, every epoch, its evaluations in full, what it
    leans on, the record of its experiment and its config. Returns the two paths."""
    where = pathlib.Path(where)
    found = rows(where)
    csv_path, json_path = where / "results.csv", where / "results.json"
    with open(csv_path, "w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(found[0]) if found else ["run"])
        writer.writeheader()
        writer.writerows(found)
    whole = []
    for one in found:
        told, results = _read(where / str(one["run"]))
        whole.append({"row": one, "epochs": results["history"], **{name: results.get(name) for name in (*SCORED, "leaning")},
                      "experiment": told["experiment"], "config": told["config"]})
    part = json_path.with_name(json_path.name + ".part")
    part.write_text(json.dumps(whole, indent=1) + "\n")
    os.replace(part, json_path)
    return csv_path, json_path

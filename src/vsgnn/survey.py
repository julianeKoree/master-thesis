"""What sets of runs do to the bridges: the measurements behind the vertical cap, the model step
and the contact safeguard.

    cases = survey.record_cases(cfg) + survey.training_cases(cfg)    # what excites the bridge of cfg
    rows = survey.run(cases, processes=8)                            # one row of plain numbers per run
    table = survey.summary(rows, min_steps=8, safeguard=0.02, min_share=0.98)    # a set of runs taken together

A :class:`Case` is one run: a config (which names the geometry, the mode, the cap on the
vertical and the model step), a bridge (the design bridge or a seeded variant) and an excitation
(a record as recorded, or the three-minute synthetic run of one version). :func:`measure` runs
it and returns what its bearings did. :func:`run` does that for many cases in parallel
processes, one OpenSees model per process at a time.

Three surveys are built from these and written by ``vsgnn survey``:

- :func:`caps`: the records and the training runs on the design bridges under several caps on
  the vertical: the largest lift, and whether every bridge keeps uplift and
  stays above the safeguard;
- :func:`steps`: the same runs at several model steps, on the design bridge or
  on variants too and in one mode or several: how many steps the hard contacts get, and the
  largest step at which the hard landings meet the step rule;
- :func:`modes`: every record on the design bridge and its variants in every mode:
  the share of steps with uplift or pounding per record, variant and mode.

A hard contact is one whose peak force is above ``contacts.HARD_PEAK_SHARE`` of F_ref: the
landing of a bearing between two uplifts, or a stop that closes
(:func:`vsgnn.records.bearing_numbers`).
"""

from __future__ import annotations

import logging
import multiprocessing
import pathlib
from collections.abc import Iterable, Sequence
from typing import NamedTuple

import numpy as np

from vsgnn import bearings, config, contacts, excitation, geometry, records, runfile, simulate, timestep, variants

log = logging.getLogger("vsgnn")

#: A summary counts the hard contacts of each duration up to this many steps one by one and the
#: longer ones together: a bearing that rests for seconds between two uplifts is no impact.
HISTOGRAM_UP_TO = 50

#: A rounder target than the step rule: about 10 model steps per hard landing. The rule itself asks for
#: fewer (``time.min_steps_per_contact``); the share of hard landings below this number is reported beside it.
ABOUT_STEPS = 10

#: What a summary says when some runs are below the safeguard while their bridge as a whole is
#: above it (runs with little contact belong in the data set as long as they do not dominate), and
#: when the bridge as a whole is below it (the safeguard does not hold). The data set does not act
#: on single runs: it repeats contact windows where all windows of a geometry in a mode together are
#: below the safeguard (``data.oversample_contact``, :func:`vsgnn.dataset.repeat_factor`).
OVERSAMPLE = "oversample contact windows"
BELOW_SAFEGUARD = "the runs together are below the safeguard"


class Case(NamedTuple):
    """One run."""

    cfg: config.Config      # the geometry, the mode, the cap, the step and everything else
    seed: int | None        # the variant of that geometry; None is the design bridge
    record: str
    version: int | None     # the three-minute synthetic run of this version; None is the record as recorded


# =========================================================================== #
#  Cases
# =========================================================================== #
def record_cases(cfg, seeds: Iterable[int | None] = (None,), names: Sequence[str] | None = None) -> list[Case]:
    """The train and validation records of ``cfg`` as recorded (or ``names``), on every bridge
    of ``seeds``."""
    names = [*cfg.data.train_records, *cfg.data.val_records] if names is None else list(names)
    return [Case(cfg, seed, name, None) for seed in seeds for name in names]


def training_cases(cfg, seeds: Iterable[int | None] = (None,), versions: int | None = None,
                   names: Sequence[str] | None = None) -> list[Case]:
    """The synthetic three-minute runs of the training records: versions 0, 1, ... of each, as
    many as ``excitation.versions_per_record`` says (or ``versions``). Of ``names`` only the
    training records count: synthetics come from training records only."""
    versions = cfg.excitation.versions_per_record if versions is None else versions
    names = cfg.data.train_records if names is None else [name for name in names if name in cfg.data.train_records]
    return [Case(cfg, seed, name, version) for seed in seeds for name in names for version in range(versions)]


# =========================================================================== #
#  One run
# =========================================================================== #
def shake(case: Case, mode: str | None = None):
    """Run ``case``: ``(model, run, strung)``, with ``strung`` what excited it
    (:class:`vsgnn.excitation.StrungRun`). ``mode`` puts another mode in the place of the
    config's: `linear`, which is for checks only and which a config cannot name."""
    cfg = case.cfg
    record = records.load(case.record, cfg.data, cfg.experiment.final_evaluation)       # a test record: in the final evaluation alone
    strung = (excitation.recorded_run(record, cfg) if case.version is None
              else excitation.strung_run(record, cfg, case.version))
    model = simulate.build_model(variants.of_seed(cfg, case.seed), cfg.data.mode if mode is None else mode)
    return model, simulate.run(model, strung.ground, cfg.time.model_dt, substeps=cfg.time.sim_substeps), strung


def bridge_name(seed: int | None) -> str:
    """The bridge of a geometry in words: the design bridge, or the variant of ``seed``."""
    return "design" if seed is None else f"seed{seed}"


def _excitation(record: str, version: int | None) -> str:
    return f"{record}_recorded" if version is None else f"{record}_v{version}"


def file_name(case: Case) -> str:
    """The name of the run file of ``case`` within the folder of its geometry, mode and bridge."""
    return f"{_excitation(case.record, case.version)}.h5"


def row(case: Case, save_as: str | pathlib.Path | None = None) -> dict:
    """Run ``case`` and return what its bearings did, as one row of plain numbers.

    The row names the case, the excitation as applied (the largest peaks over its events) and
    the numbers of :func:`vsgnn.records.bearing_numbers`. With ``save_as`` the run is also
    written to that path as a run file, which keeps the row with it, and the row gives the
    file's name and size.
    """
    cfg = case.cfg
    model, run, strung = shake(case)
    found = {
        "geometry": cfg.data.geometry, "mode": model.mode, "seed": case.seed, "record": case.record,
        "role": records.role_of(case.record, cfg.data), "kind": "recorded" if case.version is None else "synthetic",
        "version": case.version, "pga_v_cap_g": cfg.excitation.pga_v_cap_g, "dt": run.dt,
        "n_steps": run.n_steps, "duration_s": round((run.n_steps - 1) * run.dt, 6), "events": len(strung.events),
        "pga_h_g": max(event.motion.pga_h_g for event in strung.events),
        "pga_v_g": max(event.motion.pga_v_g for event in strung.events),
        **records.bearing_numbers(model, run),
    }
    if save_as is not None:
        path = runfile.write(save_as, model, run, cfg, strung, numbers=found)
        found = {**found, "file": path.name, "file_bytes": path.stat().st_size}
    return found


def log_contact_steps(found: dict, min_steps: int) -> None:
    """Log the steps per hard contact of the row ``found``, and warn if some of them last fewer
    than ``min_steps`` model steps."""
    name = (f"{found['geometry']} {found['mode']} {bridge_name(found['seed'])} "
            f"{_excitation(found['record'], found['version'])} at {1e3 * found['dt']:g} ms")
    hard = found["hard_landing_steps"] + found["hard_pounding_steps"]
    if not hard:
        log.info("%s: no hard contact", name)
        return
    log.info("%s: steps per hard contact: minimum %d, median %.1f (%d contacts)",
             name, min(hard), float(np.median(hard)), len(hard))
    short = sum(steps < min_steps for steps in hard)
    if short:
        log.warning("%s: %d of %d hard contacts last fewer than %d model steps (shortest %d)",
                    name, short, len(hard), min_steps, min(hard))


def measure(case: Case, save_as: str | pathlib.Path | None = None) -> dict:
    """:func:`row` of ``case``, with its steps per hard contact logged."""
    found = row(case, save_as)
    log_contact_steps(found, case.cfg.time.min_steps_per_contact)
    return found


# =========================================================================== #
#  Many runs
# =========================================================================== #
def run(cases: Sequence[Case], processes: int = 1) -> list[dict]:
    """:func:`measure` for every case, in the order of ``cases``. With more than one process the
    cases are shared out among that many freshly started Python processes, each holding one
    OpenSees model at a time; the line of every run is then logged here, in the
    process that started them."""
    if processes <= 1 or len(cases) <= 1:
        return [measure(case) for case in cases]
    with multiprocessing.get_context("spawn").Pool(min(processes, len(cases))) as pool:
        rows = pool.map(row, cases, chunksize=1)
    for case, found in zip(cases, rows):
        log_contact_steps(found, case.cfg.time.min_steps_per_contact)
    return rows


# =========================================================================== #
#  Sets of rows
# =========================================================================== #
def group(rows: Iterable[dict], *keys: str) -> dict[tuple, list[dict]]:
    """``rows`` sorted into lists by the values they have under ``keys``, in order of first
    appearance."""
    found: dict[tuple, list[dict]] = {}
    for one in rows:
        found.setdefault(tuple(one[key] for key in keys), []).append(one)
    return found


def pooled_shares(rows: Sequence[dict]) -> dict[str, float]:
    """The shares of steps with a bearing lifted, with a stop closed and with either, over all
    steps of ``rows`` together."""
    steps = sum(one["n_steps"] for one in rows)
    return {key: sum(one[key] * one["n_steps"] for one in rows) / steps
            for key in ("share_uplift", "share_pounding", "share_contact")}


def _durations(steps: list[int], min_steps: int) -> dict:
    below = sum(value < min_steps for value in steps)
    histogram = {str(value): steps.count(value) for value in sorted(set(steps)) if value <= HISTOGRAM_UP_TO}
    longer = sum(value > HISTOGRAM_UP_TO for value in steps)
    if longer:
        histogram[f"> {HISTOGRAM_UP_TO}"] = longer
    return {"count": len(steps), "shortest": min(steps, default=None),
            "median": float(np.median(steps)) if steps else None, "below_min_steps": below,
            "share_below_min_steps": below / len(steps) if steps else 0.0, "histogram": histogram}


def share_shorter_than(durations: dict, steps: int) -> float:
    """The share of the hard contacts of ``durations`` (the ``hard_landings`` or
    ``hard_poundings`` of a :func:`summary`) that last fewer than ``steps`` model steps, for any
    ``steps`` up to :data:`HISTOGRAM_UP_TO`. 0 if there is none."""
    if not durations["count"]:
        return 0.0
    return sum(count for value, count in durations["histogram"].items()
               if value.isdigit() and int(value) < steps) / durations["count"]


def summary(rows: Sequence[dict], min_steps: int, safeguard: float, min_share: float) -> dict:
    """A set of runs taken together.

    Shares are pooled over all steps of the runs. ``hard_landings`` and ``hard_poundings`` give
    the number of hard contacts, the shortest and the median in steps, how many last fewer than
    ``min_steps`` steps, and how many there are of each duration (those above
    :data:`HISTOGRAM_UP_TO` steps under one key). ``step_rule`` holds the hard landings against
    the step rule: at least the share ``min_share`` of them with ``min_steps`` steps or more.
    ``safeguard`` holds the pooled share of steps with contact against its threshold, counts the
    runs below it and says what follows: nothing, :data:`OVERSAMPLE` if single runs are below it,
    :data:`BELOW_SAFEGUARD` if the runs together are.
    """
    shares = pooled_shares(rows)
    landings = [value for one in rows for value in one["hard_landing_steps"]]
    poundings = [value for one in rows for value in one["hard_pounding_steps"]]
    runs_below = sum(one["share_contact"] < safeguard for one in rows)
    without_uplift = sum(one["uplift_events"] == 0 for one in rows)
    holds = bool(shares["share_contact"] >= safeguard)
    of_landings = _durations(landings, min_steps)
    return {
        "runs": len(rows), "steps": sum(one["n_steps"] for one in rows), **shares,
        "max_lift_mm": max(one["max_lift_mm"] for one in rows),
        "runs_without_uplift": without_uplift, "keeps_uplift": without_uplift < len(rows),
        "hard_landings": of_landings, "hard_poundings": _durations(poundings, min_steps),
        "shortest_hard_contact": min(landings + poundings, default=None),
        "step_rule": {"min_steps": min_steps, "min_share": min_share,
                      "share": 1.0 - of_landings["share_below_min_steps"],
                      "met": timestep.meets_rule(of_landings["count"], of_landings["below_min_steps"], min_share)},
        "safeguard": {"threshold": safeguard, "holds": holds, "runs_below": runs_below,
                      "action": BELOW_SAFEGUARD if not holds else OVERSAMPLE if runs_below else "none"},
        "fallbacks": sum(one["fallbacks"] for one in rows),
    }


# =========================================================================== #
#  The three surveys
# =========================================================================== #
def rules(cfg) -> dict:
    """What :func:`summary` holds a set of runs against, from the config: the step rule on the
    steps of a hard landing and the contact safeguard."""
    return {"min_steps": cfg.time.min_steps_per_contact, "safeguard": cfg.excitation.safeguard_min_contact_share,
            "min_share": cfg.time.min_share_of_landings}


def _header(cfg, what: str, **more) -> dict:
    return {"what": what, "model_dt": cfg.time.model_dt, "pga_v_cap_g": cfg.excitation.pga_v_cap_g,
            "pga_h_g": cfg.excitation.pga_h_levels_g[0], "envelope": cfg.excitation.envelope,
            "damping_ratio": cfg.damping.ratio, **rules(cfg),
            "hard_contact": f"peak force above {contacts.HARD_PEAK_SHARE} F_ref", **more}


def _bridges(seeds: Sequence[int] | None) -> list[int | None]:
    """The design bridge, then the variants ``seeds``."""
    return [None, *(seeds or ())]


def _cases_over(cfg, field: str, values: Sequence, geometries: Sequence[str], modes: Sequence[str],
                bridges: Sequence[int | None], names, versions) -> list[Case]:
    """The records as recorded and the synthetic training runs, for every value of the config
    field ``field``, every geometry, every mode and every bridge."""
    cases = []
    for value in values:
        for name in geometries:
            for mode in modes:
                of_case = config.with_overrides(cfg, {"data.geometry": name, "data.mode": mode, field: value})
                cases += record_cases(of_case, seeds=bridges, names=names)
                cases += training_cases(of_case, seeds=bridges, versions=versions, names=names)
    return cases


def caps(cfg, cap_values: Sequence[float], geometries: Sequence[str] | None = None,
         names: Sequence[str] | None = None, versions: int | None = None, processes: int = 1) -> tuple[dict, list[dict]]:
    """Every cap of ``cap_values`` on the vertical, on the design bridge of every geometry in
    the mode of ``cfg``: the records as recorded and the synthetic training runs.

    Returns the report (one group per cap and geometry, with a summary of the recorded runs, of
    the synthetic runs and of all training runs) and the rows behind it.
    """
    geometries = list(geometry.DEFINITIONS) if geometries is None else list(geometries)
    rows = run(_cases_over(cfg, "excitation.pga_v_cap_g", cap_values, geometries, [cfg.data.mode], [None],
                           names, versions), processes)
    groups = []
    for (cap, name), found in group(rows, "pga_v_cap_g", "geometry").items():
        recorded = [one for one in found if one["kind"] == "recorded"]
        synthetic = [one for one in found if one["kind"] == "synthetic"]
        training = [one for one in found if one["role"] == "train"]
        groups.append({
            "pga_v_cap_g": cap, "geometry": name,
            "records": summary(recorded, **rules(cfg)),
            "synthetic_runs": summary(synthetic, **rules(cfg)) if synthetic else None,
            "training": summary(training, **rules(cfg)) if training else None,
            "max_lift_mm_by_record": {record: max(one["max_lift_mm"] for one in of_record)
                                      for (record,), of_record in group(found, "record").items()},
        })
    return _header(cfg, "caps", mode=cfg.data.mode, bridges=["design"], groups=groups), rows


def steps(cfg, dt_values: Sequence[float], geometries: Sequence[str] | None = None,
          names: Sequence[str] | None = None, versions: int | None = None, seeds: Sequence[int] | None = None,
          modes: Sequence[str] | None = None, processes: int = 1) -> tuple[dict, list[dict]]:
    """Every model step of ``dt_values``, at the cap of ``cfg``: the records as recorded and the
    synthetic training runs on the design bridge of every geometry and on its variants
    ``seeds`` (default: none), in every mode of ``modes`` (default: the mode of ``cfg``).

    Returns the report (one group per step and geometry over all its modes and bridges, with
    the shortest hard contact mode by mode and bridge by bridge; and per geometry the largest
    step at which its hard landings meet the step rule, None if no step does) and the rows
    behind it.
    """
    geometries = list(geometry.DEFINITIONS) if geometries is None else list(geometries)
    modes = [cfg.data.mode] if modes is None else list(modes)
    rows = run(_cases_over(cfg, "time.model_dt", dt_values, geometries, modes, _bridges(seeds), names, versions), processes)

    def shortest(found: list[dict]) -> dict:
        taken = summary(found, **rules(cfg))
        return {"runs": taken["runs"], "shortest_hard_contact": taken["shortest_hard_contact"],
                "hard_contacts": taken["hard_landings"]["count"] + taken["hard_poundings"]["count"],
                "below_min_steps": taken["hard_landings"]["below_min_steps"] + taken["hard_poundings"]["below_min_steps"]}

    groups = [{"dt": dt, "geometry": name, "all": summary(found, **rules(cfg)),
               "by_mode": {mode: shortest(of_mode) for (mode,), of_mode in group(found, "mode").items()},
               "by_bridge": {bridge_name(seed): shortest(of_bridge) for (seed,), of_bridge in group(found, "seed").items()}}
              for (dt, name), found in group(rows, "dt", "geometry").items()]
    largest = {name: timestep.largest_step({entry["dt"]: entry["all"]["step_rule"]["met"]
                                            for entry in groups if entry["geometry"] == name})
               for name in geometries}
    return _header(cfg, "steps", modes=modes, bridges=["design", *(seeds or ())], groups=groups,
                   largest_step_that_meets_the_rule=largest), rows


def modes(cfg, seeds: Sequence[int] | None = None, geometries: Sequence[str] | None = None,
          names: Sequence[str] | None = None, processes: int = 1) -> tuple[dict, list[dict]]:
    """Every record as recorded, in every mode of :data:`vsgnn.bearings.NONLINEAR_MODES`, on the
    design bridge of every geometry and on its variants ``seeds`` (default:
    ``data.variant_seeds``).

    Returns the report and the rows behind it. The report has one group per geometry, mode and
    record with the shares of its bridges pooled and bridge by bridge; a summary per geometry
    and mode over all its records and bridges; and a summary per geometry over all its modes,
    records and bridges, which is where the safeguard is read.
    """
    geometries = list(geometry.DEFINITIONS) if geometries is None else list(geometries)
    bridges = _bridges(cfg.data.variant_seeds if seeds is None else seeds)
    cases = [case for name in geometries for mode in bearings.NONLINEAR_MODES
             for case in record_cases(config.with_overrides(cfg, {"data.geometry": name, "data.mode": mode}),
                                      seeds=bridges, names=names)]
    rows = run(cases, processes)
    safeguard = cfg.excitation.safeguard_min_contact_share
    groups = []
    for (name, mode, record), found in group(rows, "geometry", "mode", "record").items():
        pooled = summary(found, **rules(cfg))
        groups.append({"geometry": name, "mode": mode, "record": record,
                       **{key: pooled[key] for key in ("runs", "share_uplift", "share_pounding", "share_contact",
                                                       "max_lift_mm", "safeguard", "fallbacks")},
                       "by_bridge": [{"seed": one["seed"], "share_uplift": one["share_uplift"],
                                      "share_pounding": one["share_pounding"], "share_contact": one["share_contact"],
                                      "max_lift_mm": one["max_lift_mm"],
                                      "below_safeguard": bool(one["share_contact"] < safeguard)} for one in found]})
    by_mode = [{"geometry": name, "mode": mode, **summary(found, **rules(cfg))}
               for (name, mode), found in group(rows, "geometry", "mode").items()]
    by_geometry = [{"geometry": name, **summary(found, **rules(cfg))}
                   for (name,), found in group(rows, "geometry").items()]
    return _header(cfg, "modes", bridges=["design", *bridges[1:]], groups=groups, by_geometry_and_mode=by_mode,
                   by_geometry=by_geometry), rows

"""Command line of the package: ``vsgnn <command>``, or ``python -m vsgnn <command>``.

Every command works on one config: ``--config`` names the file (default: the baseline) and any
number of ``--set field=value`` change single fields, with the value written as in the YAML.

    vsgnn config                                  # print the validated baseline
    vsgnn config --set data.spread=0.2 --set model.temporal_pool=dense
    vsgnn intensity --out results/intensity_2026-12-13.json
                                                  # one run per train and validation record on
                                                  # each design bridge: what the bearings do
    vsgnn survey caps --cap 1.0 --cap 0.5 --cap 0.35 --cap 0.25 --cap 0.01 --out results/survey_caps_2026-12-13.json
    vsgnn survey steps --dt 0.002 --dt 0.0015 --dt 0.001 --out results/survey_steps_2026-12-13.json
    vsgnn survey modes --out results/survey_modes_2026-12-13.json
                                                  # many runs in parallel processes: the cap on the
                                                  # vertical, the model step, the modes.
                                                  # The line of every run goes to a log in the runs
                                                  # directory
    vsgnn hardware simulation --out results/hardware_check_2026-12-13.json
                                                  # the hardware check -> <runs dir>/hardware_check.json
    vsgnn generate --dry-run                      # the data set of the config: what there is to generate
    vsgnn generate --processes 12                 # simulate and write every run that is missing
                                                  # (resumable)
    vsgnn dataset --out results/dataset_2026-12-13.json
                                                  # what was generated: size, time, the step rule
    vsgnn core --out results/core_2026-12-13b.json
                                                  # the physics core against OpenSees, and what
                                                  # design parameters cost it
    vsgnn oracle --processes 3 --over-time 1.0 --out results/oracle_2026-12-14.json
                                                  # before anything is trained: the true bearing
                                                  # laws in the place of the hybrid's network, in
                                                  # closed loop with the physics core

Every command is registered in :func:`build_parser`. Exit status: 0 done, 2 refused config or
usage error, 1 a generation that left runs undone, or a data set or a physics core that fails a
check.
"""

from __future__ import annotations

import argparse
import contextlib
import datetime
import json
import logging
import os
import pathlib
import shutil
import sys
from collections.abc import Sequence

import numpy as np
import yaml

from vsgnn import (bearings, config, contacts, dataset, generate, geometry, hardware, metrics, paths, records, sensors,
                   survey, variants, verify)


def _field_and_value(text: str) -> tuple[str, object]:
    field, equals, value = text.partition("=")
    if not equals or not field:
        raise argparse.ArgumentTypeError(f"expected field=value, got {text!r}")
    return field, config.parse_yaml(value)


def _config_command(args: argparse.Namespace, cfg: config.Config) -> int:
    """Print the validated config as YAML."""
    yaml.safe_dump(config.to_dict(cfg), sys.stdout, sort_keys=False)
    return 0


def _intensity_command(args: argparse.Namespace, cfg: config.Config) -> int:
    """Run the train and validation records, scaled by the intensity rule, and tabulate uplift and pounding."""
    try:
        rows = records.measure(cfg, geometries=args.geometry or list(geometry.DEFINITIONS),
                               names=args.record or None)
    except (records.Quarantined, KeyError) as refused:
        print(f"vsgnn: {refused.args[0]}", file=sys.stderr)
        return 2

    print("geometry record      role   PGA_V   uplift  events  max lift   pounding  events   "
          "hard landings (n: shortest, median steps; peak)   fallbacks")
    for row in rows:
        landings = ("none" if not row["hard_landings"] else
                    f"{row['hard_landings']}: {row['min_steps_hard_landing']}, {row['median_steps_hard_landing']:.0f}; "
                    f"{row['peak_bearing_force_f_ref']:.1f} F_ref")
        print(f"{row['geometry']:8s} {row['record']:11s} {row['role']:5s}  {row['pga_v_g']:.2f} g  "
              f"{100 * row['share_uplift']:5.2f} %  {row['uplift_events']:5d}  {row['max_lift_mm']:6.1f} mm   "
              f"{100 * row['share_pounding']:5.2f} %   {row['pounding_events']:5d}   {landings:^47s}   {row['fallbacks']:5d}")
    if args.out:
        report = {
            "generated": datetime.date.today().isoformat(),
            "commit": paths.commit(),
            "rule": (f"horizontal peak {cfg.excitation.pga_h_levels_g[0]:.2f} g; vertical at the record's "
                     f"own V/H, capped at {cfg.excitation.pga_v_cap_g:.1f} g"),
            "mode": cfg.data.mode,
            "bridge": "design",
            "model_dt": cfg.time.model_dt,
            "sim_substeps": cfg.time.sim_substeps,
            "tail_s": cfg.data.tail_s,
            "damping_ratio": cfg.damping.ratio,
            "shares": "fraction of all steps of the run on which at least one bearing is lifted / one stop is closed",
            "hard_landings": (f"contacts of a vertical bearing between two uplifts with a peak above "
                              f"{contacts.HARD_PEAK_SHARE} F_ref; durations in model steps"),
            "runs": rows,
        }
        pathlib.Path(args.out).write_text(json.dumps(report, indent=1) + "\n")
        print(f"written: {args.out}")
    return 0


def _percent(share: float) -> str:
    return f"{100 * share:5.2f} %"


def _steps(durations: dict) -> str:
    """The hard contacts of a summary in one cell: how many, the shortest, the share too short."""
    if not durations["count"]:
        return "none"
    return f"{durations['count']}: {durations['shortest']}, {100 * durations['share_below_min_steps']:.1f} % short"


def _print_caps(report: dict) -> None:
    print("cap      geometry  recorded: largest lift  lifted   contact |  synthetic runs: largest lift  lifted   contact |"
          "  training: uplift kept, above safeguard")
    for entry in report["groups"]:
        recorded, synthetic, training = entry["records"], entry["synthetic_runs"], entry["training"]
        made = (f"{synthetic['max_lift_mm']:7.1f} mm  {_percent(synthetic['share_uplift'])}  {_percent(synthetic['share_contact'])}"
                if synthetic else "none".center(31))
        floor = f"{'yes' if training['keeps_uplift'] else 'NO':>5s}, {'yes' if training['safeguard']['holds'] else 'NO'}" if training else "-"
        print(f"{entry['pga_v_cap_g']:4.2f} g   {entry['geometry']:8s}  {recorded['max_lift_mm']:17.1f} mm  "
              f"{_percent(recorded['share_uplift'])}  {_percent(recorded['share_contact'])} |  {made:>45s} |  {floor}")


def _print_steps(report: dict) -> None:
    print(f"step      geometry  hard landings (n: shortest steps, share below {report['min_steps']})   "
          f"below {survey.ABOUT_STEPS}   step rule     hard poundings                 fallbacks")
    for entry in report["groups"]:
        found = entry["all"]
        print(f"{1e3 * entry['dt']:4.1f} ms   {entry['geometry']:8s}  {_steps(found['hard_landings']):^48s}   "
              f"{100 * survey.share_shorter_than(found['hard_landings'], survey.ABOUT_STEPS):5.1f} %   "
              f"{'met' if found['step_rule']['met'] else 'NOT met':^11s}   "
              f"{_steps(found['hard_poundings']):^28s}   {found['fallbacks']:5d}")
    for name, dt in report["largest_step_that_meets_the_rule"].items():
        print(f"{name}: " + ("no step of the list meets the rule" if dt is None else
                             f"{1e3 * dt:.1f} ms is the largest step that meets the rule"))


def _print_modes(report: dict) -> None:
    print("geometry  mode        record       bridges  lifted   stop closed  either   below the safeguard")
    for entry in report["groups"]:
        print(f"{entry['geometry']:8s}  {entry['mode']:10s}  {entry['record']:11s}  {entry['runs']:7d}  "
              f"{_percent(entry['share_uplift'])}  {_percent(entry['share_pounding'])}      "
              f"{_percent(entry['share_contact'])}  {entry['safeguard']['runs_below']} of {entry['runs']}")


class _Warnings(logging.Handler):
    """Counts the warnings that pass through a logger."""

    def __init__(self):
        super().__init__(level=logging.WARNING)
        self.count = 0

    def emit(self, record: logging.LogRecord) -> None:
        self.count += 1


@contextlib.contextmanager
def _run_log(log_file: pathlib.Path, mode: str, echo: str | None = None):
    """While the block runs, the lines of the ``vsgnn`` loggers go to ``log_file`` (``mode`` "w"
    starts it anew, "a" adds to it), and those of the logger ``echo`` to the terminal as well.
    Gives the counter of the warnings that passed."""
    log_file.parent.mkdir(parents=True, exist_ok=True)
    to_file, warnings = logging.FileHandler(log_file, mode=mode), _Warnings()
    to_file.setFormatter(logging.Formatter("%(levelname)s %(message)s"))
    handlers = [to_file, warnings]
    if echo:
        to_terminal = logging.StreamHandler(sys.stdout)
        to_terminal.addFilter(logging.Filter(echo))
        handlers.append(to_terminal)
    logger = logging.getLogger("vsgnn")
    level, propagate = logger.level, logger.propagate
    logger.setLevel(logging.INFO)
    logger.propagate = False
    for handler in handlers:
        logger.addHandler(handler)
    try:
        yield warnings
    finally:
        for handler in handlers:
            logger.removeHandler(handler)
        logger.setLevel(level)
        logger.propagate = propagate
        to_file.close()


def _survey_command(args: argparse.Namespace, cfg: config.Config) -> int:
    """Run many cases in parallel and tabulate what the bearings do.

    Under several caps on the vertical, at several model steps, or in every mode on every variant."""
    shared = {"geometries": args.geometry or None, "names": args.record or None, "processes": args.processes}
    # The steps per hard contact of every run are logged, with a warning below
    # time.min_steps_per_contact. One line per run goes to a file in the runs directory; the
    # terminal gets the tables and the number of warnings.
    log_file = pathlib.Path(args.log) if args.log else (
        paths.runs_dir(cfg.storage.runs_dir) / "surveys" / f"survey_{args.what}_{datetime.date.today().isoformat()}.log")
    try:
        with _run_log(log_file, mode="w") as warnings:
            if args.what == "caps":
                report, rows = survey.caps(cfg, args.cap or [1.0, 0.5, 0.35], versions=args.versions, **shared)
            elif args.what == "steps":
                report, rows = survey.steps(cfg, args.dt or [0.002, 0.0015, 0.001], versions=args.versions,
                                            seeds=args.seed or None, modes=args.mode or None, **shared)
            else:
                report, rows = survey.modes(cfg, seeds=args.seed or None, **shared)
    except (records.Quarantined, KeyError) as refused:
        print(f"vsgnn: {refused.args[0]}", file=sys.stderr)
        return 2
    {"caps": _print_caps, "steps": _print_steps, "modes": _print_modes}[args.what](report)
    print(f"{warnings.count} of {len(rows)} runs have a hard contact of fewer than {cfg.time.min_steps_per_contact} "
          f"model steps; the line of every run: {log_file}")
    report = {"generated": datetime.date.today().isoformat(), "commit": paths.commit(), "runs": len(rows),
              "runs_with_a_warning": warnings.count, **report}
    if args.out:
        pathlib.Path(args.out).write_text(json.dumps(report, indent=1) + "\n")
        print(f"written: {args.out}")
    if args.rows:
        pathlib.Path(args.rows).parent.mkdir(parents=True, exist_ok=True)
        pathlib.Path(args.rows).write_text(json.dumps(rows) + "\n")
        print(f"written: {args.rows}")
    return 0


def _hardware_command(args: argparse.Namespace, cfg: config.Config) -> int:
    """The hardware check: time and size of data generation on this machine."""
    try:
        cases, batch = hardware.check_runs(cfg, args.geometry or None, args.record, args.recorded, args.batch)
        section = hardware.simulation_check(cfg, cases, args.dt or hardware.DT_VALUES, batch,
                                            args.processes or hardware.PROCESS_COUNTS)
    except (records.Quarantined, KeyError) as refused:
        print(f"vsgnn: {refused.args[0]}", file=sys.stderr)
        return 2
    section = hardware.with_projection(section, cfg)

    print("geometry  step     simulated  OpenSees per simulated minute  with building and writing  run file   peak memory")
    for entry in section["per_run"]:
        print(f"{entry['geometry']:8s}  {1e3 * entry['dt']:4.1f} ms  {entry['simulated_s']:7.1f} s  {entry['s_per_simulated_minute']:19.2f} s"
              f"  {entry['total_s']:22.1f} s  {entry['file_bytes'] / 1e6:6.1f} MB  {entry['peak_rss_bytes'] / 1e6:6.0f} MB")
    print("processes  runs  wall time  simulated minutes per minute of wall time")
    for entry in section["throughput"]:
        print(f"{entry['processes']:9d}  {entry['runs']:4d}  {entry['wall_s']:7.1f} s  {entry['simulated_min_per_wall_min']:8.1f}")
    print(f"best: {section['best_processes']} processes, {section['speed_up']:.1f} times one process")
    print(f"planned data set: {section['plan']['runs']} runs, {section['plan']['simulated_h']:.1f} h simulated; "
          f"{section['free_bytes'] / 1e9:.0f} GB free on {section['disk']}, {section['min_free_gb']:.0f} GB stay free")
    for entry in section["projection"]:
        print(f"  at {1e3 * entry['dt']:.1f} ms: {entry['bytes'] / 1e9:6.1f} GB, {entry['wall_h']:5.1f} h of generation; "
              f"{entry['free_after_gb']:.0f} GB free afterwards: {'fits' if entry['fits'] else 'DOES NOT FIT'}")
    written = hardware.write("simulation", section, cfg)
    print(f"written: {written}")
    if args.out:
        held = json.loads(written.read_text())
        pathlib.Path(args.out).write_text(json.dumps({"commit": paths.commit(), "machine": held["machine"],
                                                      "simulation": held["simulation"]}, indent=1) + "\n")
        print(f"written: {args.out}")
    return 0


def _selected(args: argparse.Namespace, cfg: config.Config) -> list[generate.RunSpec]:
    """The runs the options of ``generate`` and ``dataset`` select from the data set of the config."""
    return generate.manifest(cfg, args.geometry or None, args.mode or None,
                             [] if args.design_only else (args.seed or None), args.record or None, args.versions)


def _generate_command(args: argparse.Namespace, cfg: config.Config) -> int:
    """Generate the data set of the config: simulate and write every run that has no file yet.

    Can be stopped and started again. The line of every run and the progress go to
    ``generation.log`` in the folder of the data set. Exit status 1 if a run failed or
    the free-space guard stopped the generation."""
    try:
        specs = _selected(args, cfg)
    except (records.Quarantined, KeyError) as refused:
        print(f"vsgnn: {refused.args[0]}", file=sys.stderr)
        return 2
    folder = generate.dataset_dir(cfg)
    todo = generate.missing(specs, folder)
    print(f"{len(specs)} runs in {folder}: {len(todo)} to generate, "
          f"{sum((spec.n_steps - 1) * spec.dt for spec in todo) / 3600:.1f} h to simulate")
    if args.dry_run:
        return 0
    log_file = pathlib.Path(args.log) if args.log else folder / "generation.log"
    with _run_log(log_file, mode="a", echo=generate.__name__) as warnings:
        report = generate.generate(cfg, specs, args.processes)
    print(f"{report['done']} of {len(todo)} runs generated in {report['wall_s'] / 60:.1f} min: {report['bytes'] / 1e9:.2f} GB, "
          f"{report['simulated_s'] / 3600:.2f} h simulated; {len(report['failed'])} failed, {report['not_started']} not "
          f"started; {warnings.count} warnings; the line of every run: {log_file}")
    return 1 if report["failed"] or report["stopped_by_the_guard"] else 0


def _print_training_set(told: dict) -> None:
    units, experiment = told["units"], told["experiment"]
    print(f"experiment `{experiment['name']}`" + (", variants held back" if experiment["hold_back_variants"] else "") + ":")
    for name, of_set in experiment["sets"].items():
        if of_set["runs"]:
            print(f"  {name:9s} {of_set['runs']:5d} runs, {of_set['units']:6d} {of_set['unit']}: "
                  f"{', '.join(of_set['bridges'])} x {', '.join(map(str, of_set['versions']))} x "
                  f"{', '.join(of_set['records'])} x {', '.join(of_set['modes'])} ({', '.join(of_set['kinds'])})")
    print(f"training set: {units['train']} {told['train_unit']} ({units['in_use']} in use), "
          f"validation: {units['val']} {told['eval_unit']}")
    print(f"contact windows (at least {_percent(told['safeguard']).strip()} of their steps in contact) and what "
          "oversampling does:")
    print("geometry  mode        windows  contact windows  steps in contact  repeat   windows  contact windows  steps in contact")
    for row in told["contact_windows"]:
        before, after = row["before"], row["after"]
        print(f"{row['geometry']:8s}  {row['mode']:10s}  {before['windows']:7d}  {before['contact_windows']:15d}  "
              f"{_percent(before['share_contact']):>16s}  {row['factor']:6d}   {after['windows']:7d}  "
              f"{after['contact_windows']:15d}  {_percent(after['share_contact']):>16s}"
              f"{'' if row['reaches_the_safeguard'] else '   below the safeguard'}")
    norm = told["normaliser"]
    print(f"normaliser {norm['hash']}, fitted on {norm['units']} training units "
          f"({'all of these runs' if norm['fitted_on'] == 'data_set' else 'those in use'}; "
          f"time histories {'centred' if norm['centre_histories'] else 'scaled only'}):")
    print("quantity                          mean           std  unit         values      smallest       largest")
    for name, scale in norm["scales"].items():
        if scale["samples"]:
            print(f"{name:24s}  {scale['mean']:12.5g}  {scale['std']:12.5g}  {scale['unit']:6s}  {scale['samples']:13d}  "
                  f"{scale['low']:12.5g}  {scale['high']:12.5g}")
        else:
            print(f"{name:24s}  no value among these runs, so no scale")


def _dataset_command(args: argparse.Namespace, cfg: config.Config) -> int:
    """Describe the generated data set of the config and what a model is trained on.

    The data set as it stands: runs, size and generation time, the
    hard landings against the step rule, and the share of steps in contact; then what a model
    is trained on: the experiment of the config with its sets, the contact windows and the
    normaliser, which is fitted and stored with the data set if it is not there yet. The options
    choose the runs that are described and that count as the whole data set; the experiment is
    the config's. Exit status 1 if a geometry misses the step rule or the leakage check finds
    a difference."""
    folder = generate.dataset_dir(cfg)
    if not (folder / "manifest.json").exists():
        print(f"vsgnn: there is no data set at {folder}; `vsgnn generate` makes it", file=sys.stderr)
        return 2
    try:
        specs = _selected(args, cfg)
    except (records.Quarantined, KeyError) as refused:
        print(f"vsgnn: {refused.args[0]}", file=sys.stderr)
        return 2
    found = generate.summary(cfg, specs=specs)
    print(f"{found['folder']}: {found['runs']} of {found['planned_runs']} runs, {found['bytes'] / 1e9:.2f} GB, "
          f"{found['simulated_s'] / 3600:.2f} h simulated; generated in {found['wall_s'] / 3600:.2f} h "
          f"({len(found['passes'])} passes)")
    print("geometry  mode        role   runs       GB  simulated  lifted  stop closed  either")
    for cell in found["by_geometry_mode_and_role"]:
        print(f"{cell['geometry']:8s}  {cell['mode']:10s}  {cell['role']:5s}  {cell['runs']:4d}  {cell['bytes'] / 1e9:7.2f}  "
              f"{cell['simulated_s'] / 3600:7.2f} h  {_percent(cell['share_uplift'])}  {_percent(cell['share_pounding']):>11s}  "
              f"{_percent(cell['share_contact'])}")
    print(f"hard landings against the step rule: at least {found['min_steps']} model steps for at least "
          f"{100 * found['min_share']:g} % of them")
    print(f"geometry  hard landings  shortest  below the rule's steps  below {survey.ABOUT_STEPS} steps  rule")
    for group in found["groups"]:
        landings, rule = group["all"]["hard_landings"], group["all"]["step_rule"]
        print(f"{group['geometry']:8s}  {landings['count']:13d}  {landings['shortest'] or '-':>8}  "
              f"{100 * landings['share_below_min_steps']:20.2f} %  "
              f"{100 * survey.share_shorter_than(landings, survey.ABOUT_STEPS):12.1f} %  "
              f"{'met' if rule['met'] else 'NOT met'}")
    told, holds = None, all(group["all"]["step_rule"]["met"] for group in found["groups"])
    not_described = None if dataset.normaliser_runs(cfg, specs) else (
        "there is no training run among the runs chosen, so nothing to fit a normaliser on")
    try:
        if not_described is None:
            data = dataset.DataSet(cfg, processes=args.processes, whole=specs)
            told = verify.training_set(data)
    except records.Quarantined as locked:
        print(f"vsgnn: {locked.args[0]}", file=sys.stderr)
        return 2
    except FileNotFoundError as missing:               # a run of the experiment, or one its normaliser is fitted on
        not_described = missing.args[0]
    if not_described:
        print(f"the experiment `{cfg.experiment.name}` is not described: {not_described}")
    else:
        data.normaliser()
        _print_training_set(told)
        if args.leakage_check:
            scratch = folder.parent / f"leakage_check_{folder.name}"       # hard links: on the disk of the data set
            shutil.rmtree(scratch, ignore_errors=True)
            try:
                told["leakage_check"] = check = verify.leakage_check(data, scratch)
            finally:
                shutil.rmtree(scratch, ignore_errors=True)
            holds = holds and check["same"]
            print(f"leakage check: garbage in the place of the {check['spoiled_runs']} runs that do not feed training: "
                  f"the training units, the normaliser ({check['normaliser'][1]}), {len(check['epochs_compared'])} epochs and "
                  f"{check['samples_compared']} loaded units are {'the same' if check['same'] else 'NOT THE SAME'}")
    if args.out:
        pathlib.Path(args.out).write_text(json.dumps(
            {"generated": datetime.date.today().isoformat(), "commit": paths.commit(), **found, "training_set": told},
            indent=1) + "\n")
        print(f"written: {args.out}")
    return 0 if holds else 1


def _core_command(args: argparse.Namespace, cfg: config.Config) -> int:
    """The physics core against OpenSees, on one variant of every geometry.

    Its matrices; a whole training run with nonlinearity off, in float64 and in float32; the
    stored runs of the data set in every mode, the core fed the stored bearing forces; what an
    error in the forces costs for each meaning of the scalar the core is fed; and the design-parameter
    floor of every variant under the records as recorded. Exit status 1 if a check misses its
    limit or a stored run it needs was not generated. With `--out` the file is written after
    every geometry, so a run that is cut short leaves what it had.

    What is held to the limit of a fed run: on the stored runs the difference force; on the
    forces as OpenSees computed them both the difference force and the real force. The real
    force of a stored run is reported."""
    stamp = {"generated": datetime.date.today().isoformat(), "commit": paths.commit()}    # the day and the commit of the code that runs
    limits = verify.CORE_LIMITS
    names = args.geometry or list(geometry.DEFINITIONS)
    record = args.record or cfg.data.train_records[0]
    refused = _refused(cfg, [record, *(args.floor_record or [])])
    if refused:
        print(f"vsgnn: {refused}", file=sys.stderr)
        return 2
    report = {**stamp, "complete": False, "what": "the physics core against OpenSees",
              "model_dt": cfg.time.model_dt, "seed": args.seed, "record": record, "version": 0, "limits": limits,
              "damping_ratio": cfg.damping.ratio,
              "sensors": {name: sensors.sensor_nodes(geometry.get(name), cfg.sensors).tolist() for name in names},
              "support_radius": cfg.training.support_radius, "holds": False,
              "stored_real_force": "the stored runs fed their stored real force: reported, not held to the limit; the real "
                                   "force is held to it on the forces as OpenSees computed them, under `forces`",
              "matrices": {}, "linear": [], "stored": [], "not_generated": [], "forces": [], "floor": []}
    holds = True
    for name in names:
        of_bridge = config.with_overrides(cfg, {"data.geometry": name})

        def case(mode: str = cfg.data.mode) -> survey.Case:
            """Version 0 of the three-minute run of the record on the bridge that is checked, in ``mode``."""
            return survey.Case(config.with_overrides(of_bridge, {"data.mode": mode}), args.seed, record, 0)

        report["matrices"][name] = found = verify.core_matrix_differences(variants.of_seed(of_bridge, args.seed))
        holds = holds and max(found.values()) < limits["matrices"]
        print(f"{name}, {survey.bridge_name(args.seed)}: M, C and K against OpenSees and numpy: largest difference "
              f"{max(found.values()):.1e} (limit {limits['matrices']:g})", flush=True)

        found = verify.core_linear_check(case())
        report["linear"].append(found)
        holds = holds and found["float64"]["disp"] < limits["linear"]
        print(f"  nonlinearity off, {found['steps']} steps of {record}: displacement {found['float64']['disp']:.1e} in float64 "
              f"(limit {limits['linear']:g}), {found['float32']['disp']:.1e} in float32, {found['float32_first_window']['disp']:.1e} "
              f"over its first {found['window_steps']} steps; it moves by up to {1e3 * found['float64']['largest_motion_m']:.0f} mm",
              flush=True)

        for mode in bearings.NONLINEAR_MODES:
            try:
                found = verify.core_stored_check(case(mode))
            except FileNotFoundError as missing:
                report["not_generated"].append({"geometry": name, "mode": mode})
                holds = False                              # a check that could not run has not been passed
                print(f"  {mode}: NOT CHECKED, no stored run ({missing.args[0]})")
                continue
            report["stored"].append(found)
            feeds = found["feeds"]
            missed = not feeds["difference"]["disp"] < limits["fed"]
            holds = holds and not missed
            print(f"  {mode:10s} {found['steps']} stored steps, {_percent(found['share_contact'])} in contact: "
                  + "; ".join(f"{feed}: {feeds[feed]['disp']:.1e}" + (" (reported, not held to the limit)" if feed == "real" else "")
                              for feed in feeds)
                  + (f"  LIMIT {limits['fed']:g} MISSED with the difference force" if missed else ""), flush=True)

        found = verify.core_force_check(case("both"))
        report["forces"].append(found)
        holds = holds and max(found["exact"][forces]["disp"] for forces in found["exact"]) < limits["fed"]
        print(f"  mode both, the forces as OpenSees computed them (float64): difference {found['exact']['difference']['disp']:.1e}, "
              f"real {found['exact']['real']['disp']:.1e} (limit {limits['fed']:g})")
        for error in verify.FORCE_ERRORS[1:]:
            cost = {forces: found["force_errors"][forces][error] for forces in found["force_errors"]}
            print(f"    {error}: after {found['window_steps']} steps the largest error is {cost['difference']['worst_early_mm']:.2g} mm with the "
                  f"difference force and {cost['real']['worst_early_mm']:.2g} mm with the real force "
                  f"(whole run: {cost['difference']['worst_mm']:.2g} and {cost['real']['worst_mm']:.2g} mm)", flush=True)

        rows = verify.core_floor(of_bridge, args.floor_seed, args.floor_record)
        report["floor"] += rows
        print("  design-parameter floor: NMSE of the displacements, " + ", ".join(metrics.GROUPS)
              + "; first frequency off by; hand estimate")
        for row in rows:
            print(f"    {survey.bridge_name(row['seed']):7s} {row['record']:11s} "
                  + "  ".join(f"{row['nmse'][group]:.3f}" for group in metrics.GROUPS)
                  + f"   {100 * row['frequency_shifts'][0]:+.2f} %   {row['estimates'][0]:.3f}", flush=True)
        report["complete"] = name == names[-1]
        report["holds"] = holds and report["complete"]
        if args.out:
            pathlib.Path(args.out).write_text(json.dumps(report, indent=1) + "\n")
    if args.out:
        print(f"written: {args.out}")
    return 0 if holds else 1


def _refused(cfg: config.Config, names: Sequence[str]) -> str | None:
    """Why a check of the physics core cannot run on the records ``names`` with this config, or
    None: a record that is locked or unknown, or a simulation with sub-steps, which
    the core does not have."""
    try:
        for name in names:
            records.load(name, cfg.data)
    except (records.Quarantined, KeyError) as refused:
        return str(refused.args[0])
    if cfg.time.sim_substeps != 1:
        return f"time.sim_substeps = {cfg.time.sim_substeps}, and the physics core takes no sub-steps"
    return None


def _rounded(value, digits: int = 6):
    """``value`` with every float in it rounded to ``digits`` significant digits, for a result file."""
    if isinstance(value, float):
        return float(f"{value:.{digits - 1}e}") if np.isfinite(value) else value
    if isinstance(value, dict):
        return {key: _rounded(one, digits) for key, one in value.items()}
    if isinstance(value, (list, tuple)):
        return [_rounded(one, digits) for one in value]
    return value


def _json_with_rows(report: dict, of: str, rows: str) -> str:
    """``report`` as JSON, indented, with every entry of the lists ``rows`` of the entries of
    ``report[of]`` on one line: a table of many numbers stays a file one can read and compare."""
    marks, held = {}, []
    for entry in report[of]:
        named = []
        for row in entry[rows]:
            marks[f"@row {len(marks)}@"] = json.dumps(row)
            named.append(f"@row {len(marks) - 1}@")
        held.append({**entry, rows: named})
    text = json.dumps({**report, of: held}, indent=1)
    for mark, row in marks.items():
        text = text.replace(json.dumps(mark), row)
    return text + "\n"


def _spread(found: dict | None) -> str:
    """The median and the largest of a number of a loop, as :func:`vsgnn.verify.oracle_summary` gives them."""
    return "stopped on every version" if found is None else f"{found['median']:.2e} {found['worst']:.2e}"


def _print_oracle(found: dict) -> None:
    """One check of the oracle as a table: per loop the relative L2 distance and the RMSE of the
    unmeasured joints, each as the median and the largest over the versions of the bridge on
    which the loop was not stopped, and on how many it was."""
    motion = found["largest_motion_mm"]
    print(f"{found['geometry']}, {found['mode']}, {found['record']}: {found['steps']} steps, {len(found['versions'])} versions "
          f"(moving by {min(motion):.0f} to {max(motion):.0f} mm, {_percent(min(found['share_contact']))} to "
          f"{_percent(max(found['share_contact']))} of the steps in contact)")
    print(f"  {'scalar':10s} {'coupling':14s} {'precision':9s} {'error on the scalar':30s} {'rel. L2: median, worst':22s}  "
          f"{'RMSE unmeasured [mm]':22s}  stopped")
    for row in verify.oracle_summary(found):
        of_group = None if row["rmse_mm"] is None else row["rmse_mm"]["unmeasured"]
        print(f"  {row['forces']:10s} {row['coupling']:14s} {row['precision']:9s} {row['error']:30s} {_spread(row['disp']):22s}  "
              f"{_spread(of_group):22s}  {row['stopped'] or ''}", flush=True)


def _oracle_command(args: argparse.Namespace, cfg: config.Config) -> int:
    """The hybrid's coupling against an oracle, before anything is trained.

    The true law of every bearing in the place of the hybrid's network, in closed loop with the
    physics core, on every version of a bridge under a record as recorded. For both meanings of
    the network's scalar (the difference force, the real force); with the law taken at the
    closing of the step before, at that closing carried one step on, and with inner iterations;
    in float64 and in float32; with small errors on the scalar; and beside them the loop that is
    not closed. It measures and holds no number to a limit. With `--out` the file is written
    after every check."""
    names = args.geometry or list(geometry.DEFINITIONS)
    of_records = args.record or list(cfg.data.val_records)
    refused = _refused(cfg, of_records)
    if refused:
        print(f"vsgnn: {refused}", file=sys.stderr)
        return 2
    errors = tuple(args.error or verify.ORACLE_ERRORS)
    report = {"generated": datetime.date.today().isoformat(), "commit": paths.commit(), "complete": False,
              "what": "the hybrid's coupling against an oracle: the true bearing laws in closed loop with the physics core",
              "couplings": {name: coupling._asdict() for name, coupling in verify.COUPLINGS.items()}, "errors": list(errors),
              "ran_away_m": verify.RAN_AWAY_M, "config": config.to_dict(cfg), "checks": []}

    for found in verify.oracle_checks(cfg, names, of_records, args.processes, errors=errors, bin_s=args.over_time):
        report["checks"].append(_rounded(found))
        report["complete"] = len(report["checks"]) == len(names) * len(of_records)
        _print_oracle(found)
        if args.out:
            pathlib.Path(args.out).write_text(_json_with_rows(report, "checks", "loops"))
    if args.out:
        print(f"written: {args.out}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    shared = argparse.ArgumentParser(add_help=False)
    shared.add_argument("--config", default=str(config.BASELINE), metavar="FILE",
                        help="config file (default: experiments/configs/baseline.yaml)")
    shared.add_argument("--set", action="append", default=[], type=_field_and_value,
                        metavar="FIELD=VALUE", help="change one field, e.g. data.spread=0.2")

    parser = argparse.ArgumentParser(prog="vsgnn", description=__doc__.splitlines()[0])
    commands = parser.add_subparsers(dest="command", required=True, metavar="<command>")
    show = commands.add_parser("config", parents=[shared], help=_config_command.__doc__)
    show.set_defaults(run=_config_command)
    intensity = commands.add_parser("intensity", parents=[shared], help=_intensity_command.__doc__)
    intensity.add_argument("--geometry", action="append", choices=list(geometry.DEFINITIONS), metavar="NAME",
                           help="a geometry to run (repeatable; default: all)")
    intensity.add_argument("--record", action="append", metavar="NAME",
                           help="a record to run (repeatable; default: all train and validation records)")
    intensity.add_argument("--out", metavar="FILE", help="also write the table as JSON")
    intensity.set_defaults(run=_intensity_command)

    many = commands.add_parser("survey", parents=[shared], help=_survey_command.__doc__.splitlines()[0])
    many.add_argument("what", choices=["caps", "steps", "modes"],
                      help="caps: caps on the vertical; steps: model steps; modes: every mode and variant")
    many.add_argument("--geometry", action="append", choices=list(geometry.DEFINITIONS), metavar="NAME",
                      help="a geometry to run (repeatable; default: all)")
    many.add_argument("--record", action="append", metavar="NAME",
                      help="a record to run (repeatable; default: all train and validation records)")
    many.add_argument("--cap", action="append", type=float, metavar="G",
                      help="caps: a cap on the vertical peak [g] (repeatable; default: 1.0, 0.5, 0.35)")
    many.add_argument("--dt", action="append", type=float, metavar="S",
                      help="steps: a model step [s] (repeatable; default: 0.002, 0.0015, 0.001)")
    many.add_argument("--seed", action="append", type=int, metavar="N",
                      help="modes, steps: a variant seed next to the design bridge (repeatable; "
                           "default: data.variant_seeds for modes, none for steps)")
    many.add_argument("--mode", action="append", choices=list(bearings.NONLINEAR_MODES), metavar="MODE",
                      help="steps: a mode to run (repeatable; default: data.mode)")
    many.add_argument("--versions", type=int, metavar="N",
                      help="caps, steps: synthetic three-minute runs per training record "
                           "(default: excitation.versions_per_record)")
    many.add_argument("--processes", type=int, default=8, metavar="N",
                      help="parallel processes, one OpenSees model each (default: 8)")
    many.add_argument("--out", metavar="FILE", help="also write the tables as JSON")
    many.add_argument("--rows", metavar="FILE", help="also write one row per run as JSON")
    many.add_argument("--log", metavar="FILE",
                      help="where the line of every run goes (default: <runs dir>/surveys/survey_<what>_<date>.log)")
    many.set_defaults(run=_survey_command)

    machine = commands.add_parser("hardware", parents=[shared], help=_hardware_command.__doc__.splitlines()[0])
    machine.add_argument("part", choices=["simulation"], help="simulation: time and size of data generation on this machine")
    machine.add_argument("--geometry", action="append", choices=list(geometry.DEFINITIONS), metavar="NAME",
                         help="a geometry to measure (repeatable; default: all)")
    machine.add_argument("--record", metavar="NAME", help="the record of the runs (default: the first training record)")
    machine.add_argument("--recorded", action="store_true",
                         help="run the record as recorded, not its three-minute synthetic runs (a quick check)")
    machine.add_argument("--dt", action="append", type=float, metavar="S",
                         help="a model step [s] (repeatable; default: 0.002, 0.0015, 0.001)")
    machine.add_argument("--processes", action="append", type=int, metavar="N",
                         help="a process count for the throughput (repeatable; default: 1, 4, 8, 10, 12)")
    machine.add_argument("--batch", type=int, default=8, metavar="N",
                         help="runs per geometry in the throughput batch (default: 8)")
    machine.add_argument("--out", metavar="FILE", help="also write the machine and this check to FILE")
    machine.set_defaults(run=_hardware_command)

    selection = argparse.ArgumentParser(add_help=False)
    selection.add_argument("--geometry", action="append", choices=list(geometry.DEFINITIONS), metavar="NAME",
                           help="a geometry; repeat for several (default: all)")
    selection.add_argument("--mode", action="append", choices=list(bearings.NONLINEAR_MODES), metavar="MODE",
                           help="a nonlinearity mode; repeat for several (default: all three)")
    selection.add_argument("--seed", action="append", type=int, metavar="N",
                           help="a variant next to the design bridge; repeat for several (default: data.variant_seeds)")
    selection.add_argument("--design-only", action="store_true", help="the design bridges only, no variant")
    selection.add_argument("--record", action="append", metavar="NAME",
                           help="a record; repeat for several (default: the train and validation records)")
    selection.add_argument("--versions", type=int, metavar="N",
                           help="synthetic runs per training record (default: excitation.versions_per_record)")
    make = commands.add_parser("generate", parents=[shared, selection], help=_generate_command.__doc__.splitlines()[0])
    make.add_argument("--processes", type=int, default=os.cpu_count(), metavar="N",
                      help="worker processes, one OpenSees model each (default: every core, %(default)s)")
    make.add_argument("--dry-run", action="store_true", help="say what would be generated and stop")
    make.add_argument("--log", metavar="FILE", help="where the line of every run goes (default: generation.log "
                                                    "in the folder of the data set)")
    make.set_defaults(run=_generate_command)
    made = commands.add_parser("dataset", parents=[shared, selection], help=_dataset_command.__doc__.splitlines()[0])
    made.add_argument("--processes", type=int, default=os.cpu_count(), metavar="N",
                      help="worker processes that read the runs (default: every core, %(default)s)")
    made.add_argument("--leakage-check", action="store_true",
                      help="also compare the training side with a copy that holds garbage in the place of every "
                           "run that does not feed training")
    made.add_argument("--out", metavar="FILE", help="also write the summary as JSON")
    made.set_defaults(run=_dataset_command)

    core = commands.add_parser("core", parents=[shared], help=_core_command.__doc__.splitlines()[0])
    core.add_argument("--geometry", action="append", choices=list(geometry.DEFINITIONS), metavar="NAME",
                      help="repeat for several (default: all three)")
    # The checks run on variant 1, the first training record and its version 0.
    core.add_argument("--seed", type=int, default=1, metavar="N",
                      help="the variant the matrices and the runs are checked on (default: 1)")
    core.add_argument("--record", metavar="NAME",
                      help="the training record of the three-minute runs (default: the first training record)")
    core.add_argument("--floor-seed", action="append", type=int, metavar="N",
                      help="variants of the floor; repeat for several (default: data.variant_seeds)")
    core.add_argument("--floor-record", action="append", metavar="NAME",
                      help="records of the floor, as recorded; repeat for several (default: the train and validation records)")
    core.add_argument("--out", metavar="FILE", help="also write everything as JSON")
    core.set_defaults(run=_core_command)

    oracle = commands.add_parser("oracle", parents=[shared], help=_oracle_command.__doc__.splitlines()[0])
    oracle.add_argument("--geometry", action="append", choices=list(geometry.DEFINITIONS), metavar="NAME",
                        help="repeat for several (default: all three)")
    oracle.add_argument("--record", action="append", metavar="NAME",
                        help="a train or validation record, as recorded; repeat for several (default: the validation records)")
    oracle.add_argument("--error", action="append", choices=list(verify.ORACLE_ERRORS), metavar="ERROR",
                        help="an error on the scalar; repeat for several (default: all of: "            # argparse reads a percent sign in a help text as a format mark, hence %%
                             + "; ".join(verify.ORACLE_ERRORS).replace("%", "%%") + ")")
    oracle.add_argument("--over-time", type=float, metavar="SECONDS",
                        help="also keep the error over time of every loop without an error, in stretches of that many seconds")
    oracle.add_argument("--processes", type=int, default=1, metavar="N", help="checks side by side (default: 1)")
    oracle.add_argument("--out", metavar="FILE", help="also write everything as JSON")
    oracle.set_defaults(run=_oracle_command)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        cfg = config.load(args.config, overrides=dict(args.set))
    except (config.ConfigError, OSError) as refused:
        print(f"vsgnn: {refused}", file=sys.stderr)
        return 2
    return args.run(args, cfg)

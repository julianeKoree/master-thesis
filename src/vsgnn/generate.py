"""The data set: which runs it holds, where it lives, how it is generated and what came out.

    specs = generate.manifest(cfg)                        # every run of the data set (2,430 with the baseline config)
    report = generate.generate(cfg, specs, processes=12)  # simulate and write what is missing
    rows = generate.index(generate.dataset_dir(cfg))      # one row per finished run
    found = generate.summary(cfg)                         # size, time, the step rule, contact shares

The runs of a config are every geometry in every mode, on the design bridge and on every variant
seed, under the train and validation records as recorded and under the synthetic three-minute
runs of the training records. Test records are generated only for the final evaluation
(``experiment.final_evaluation``).

The runs live in one folder per set of simulation settings, named after the model step and a
hash of everything in the config that shapes a single run (:func:`settings_hash`). Runs made
with other settings can therefore never be mixed in, while a config that only asks for other
runs (more versions, fewer variants) finds its runs in the same folder.

Generation runs in parallel processes, one OpenSees model per process at a time. It
can be stopped and started again: a run file appears under its name only when it is complete
(:mod:`vsgnn.runfile`), and a run whose file exists is not simulated again. A run that fails is
reported and does not stop the others. Before every run the free space of the disk is held
against ``storage.min_free_gb``; once that reserve would be touched, no further
run starts. The steps per hard contact of every run are logged.
"""

from __future__ import annotations

import concurrent.futures
import datetime
import hashlib
import json
import logging
import multiprocessing
import os
import pathlib
import shutil
import time
from collections.abc import Sequence
from typing import NamedTuple

from vsgnn import bearings, config, excitation, geometry, paths, records, runfile, seeds, survey

log = logging.getLogger(__name__)

#: Room kept, per process, for the run files that are being written while the free space is
#: checked: more than twice the largest run file (the 3-span at a model step of 1 ms: 213 MB). It comes on top
#: of ``storage.min_free_gb``.
IN_FLIGHT_BYTES = 500e6

#: Progress is logged every this many runs.
PROGRESS_EVERY = 50


class RunSpec(NamedTuple):
    """One run of a data set."""

    geometry: str
    mode: str
    seed: int | None        # the variant; None is the design bridge
    record: str
    version: int | None     # the three-minute synthetic run of this version; None is the record as recorded
    role: str               # "train" | "val" | "test": where the split puts the record; "test" for every run of a bridge that is only tested on
    kind: str               # "recorded" | "synthetic"
    dt: float               # [s] the model step
    n_steps: int            # samples of the run, as `n_steps` in its file: one more than it has steps
    file: str               # its run file, relative to the folder of the data set


# =========================================================================== #
#  Which runs, and where
# =========================================================================== #
def manifest(cfg, geometries: Sequence[str] | None = None, modes: Sequence[str] | None = None,
             variant_seeds: Sequence[int] | None = None, names: Sequence[str] | None = None,
             versions: int | None = None) -> list[RunSpec]:
    """Every run of the data set of ``cfg``: per geometry, mode and bridge
    the records as recorded, then the synthetic runs of the training records. The arguments
    narrow it: ``variant_seeds`` are the variants next to the design bridge (default
    ``data.variant_seeds``), ``names`` the records (default: train and validation), ``versions``
    the synthetic runs per training record (default ``excitation.versions_per_record``). A test
    record is refused unless the config is that of the final evaluation
    (``experiment.final_evaluation``)."""
    names = [*cfg.data.train_records, *cfg.data.val_records] if names is None else list(names)
    loaded = {name: records.load(name, cfg.data, cfg.experiment.final_evaluation) for name in names}
    specs = []
    for name in (geometry.DEFINITIONS if geometries is None else geometries):
        for mode in (bearings.NONLINEAR_MODES if modes is None else modes):
            of_bridge = config.with_overrides(cfg, {"data.geometry": name, "data.mode": mode})
            for seed in [None, *(cfg.data.variant_seeds if variant_seeds is None else variant_seeds)]:
                cases = (survey.record_cases(of_bridge, [seed], names)
                         + survey.training_cases(of_bridge, [seed], versions, names))
                specs += [RunSpec(
                    geometry=name, mode=mode, seed=seed, record=case.record, version=case.version,
                    # A run of a bridge that is only tested on is a test run, whatever its record.
                    role="test" if name in geometry.TEST_ONLY else records.role_of(case.record, cfg.data),
                    kind="recorded" if case.version is None else "synthetic", dt=cfg.time.model_dt,
                    n_steps=excitation.run_samples(loaded[case.record], cfg, case.version),
                    file=f"{name}/{mode}/{survey.bridge_name(seed)}/{survey.file_name(case)}") for case in cases]
    return specs


def settings_hash(cfg) -> str:
    """Eight hex digits that change with every setting that shapes a single run, and with
    nothing else: the spread of the variants, the record split (a run file names its role),
    damping, bearings, the excitation, the model step, the master seed and the format of a run
    file. Which runs a config asks for (geometry, mode, variant seeds, versions per record) is
    not part of it, and neither is the code: the commit of every generation pass is kept with
    the data set."""
    whole = config.to_dict(cfg)
    shaping = {
        "data": {key: whole["data"][key] for key in ("spread", "bearing_spread", "train_records", "val_records",
                                                     "test_records", "tail_s")},
        "damping": whole["damping"], "bearings": whole["bearings"],
        "excitation": {key: value for key, value in whole["excitation"].items()
                       if key not in ("versions_per_record", "safeguard_min_contact_share")},
        "time": {key: whole["time"][key] for key in ("model_dt", "sim_substeps")},
        "master_seed": seeds.MASTER_SEED,
        "run_file": [runfile.SCHEMA_VERSION, runfile.COMPRESSION, runfile.CHUNK_STEPS],
    }
    return hashlib.sha256(json.dumps(shaping, sort_keys=True).encode()).hexdigest()[:8]


def dataset_dir(cfg) -> pathlib.Path:
    """The folder of the runs made with the settings of ``cfg``, inside the data directory
    (never in the repo)."""
    return paths.data_dir(cfg.storage.data_dir) / f"dataset_{1e3 * cfg.time.model_dt:g}ms_{settings_hash(cfg)}"


def missing(specs: Sequence[RunSpec], folder: str | os.PathLike) -> list[RunSpec]:
    """The runs of ``specs`` that have no file in ``folder`` yet."""
    return [spec for spec in specs if not (pathlib.Path(folder) / spec.file).exists()]


# =========================================================================== #
#  Generating
# =========================================================================== #
def _generate_one(task) -> tuple[dict, int]:
    """Simulate and write one run, in a worker process. Returns its row (:func:`vsgnn.survey.row`)
    and the id of the process that made it."""
    cfg, spec, folder = task
    of_bridge = config.with_overrides(cfg, {"data.geometry": spec.geometry, "data.mode": spec.mode})
    return survey.row(survey.Case(of_bridge, spec.seed, spec.record, spec.version),
                      save_as=pathlib.Path(folder) / spec.file), os.getpid()


def _held(path: pathlib.Path, default: dict) -> dict:
    return json.loads(path.read_text()) if path.exists() else default


def _write_manifest(folder: pathlib.Path, cfg, specs: Sequence[RunSpec], joins: bool = False) -> None:
    """The manifest of the folder: the settings, and every run asked for so far. A pass that
    ``joins`` a data set leaves the config the manifest has."""
    path = folder / "manifest.json"
    if joins and not path.exists():
        raise ValueError(f"{folder} holds no data set to join (no manifest.json): the runs of a finished run's further events are added "
                         "to the data set that run was trained on")
    held = _held(path, {"settings_hash": settings_hash(cfg), "runs": []})
    if held["settings_hash"] != settings_hash(cfg):
        raise ValueError(f"{folder} holds runs made with other settings ({held['settings_hash']}; this config "
                         f"gives {settings_hash(cfg)}) and is not added to")
    known = {run["file"]: run for run in held["runs"]}
    known.update({spec.file: spec._asdict() for spec in specs})
    folder.mkdir(parents=True, exist_ok=True)
    # The runs of a final evaluation join a data set; its manifest keeps the config it had, which opens no
    # test record.
    # So do the runs a finished run is looked at over (further versions it holds back, a bridge that is
    # only tested on): the config of such a pass is that of one run, not of the data set.
    kept = held["config"] if (joins or cfg.experiment.final_evaluation) and "config" in held else config.to_dict(cfg)
    path.write_text(json.dumps({"settings_hash": settings_hash(cfg), "config": kept, "runs": list(known.values())}, indent=1) + "\n")


def generate(cfg, specs: Sequence[RunSpec], processes: int, folder: str | os.PathLike | None = None, *, joins: bool = False) -> dict:
    """Simulate and write every run of ``specs`` that has no file yet, with ``processes`` worker
    processes, into ``folder`` (default :func:`dataset_dir`). With ``joins`` the runs join a
    data set that is there: its manifest gains them and keeps the config it has (the events a
    finished run is looked at over, :func:`vsgnn.train.other_events`); a folder without a
    manifest is refused (ValueError).

    Returns the report of this pass: how many runs were asked for, done now, skipped because
    their file was there, not started because the free-space guard stopped the pass, and failed
    (each with its error); how many worker processes made the runs, the bytes written, the
    simulated time and the wall time. The report is also appended to ``generation.json`` in the
    folder, which keeps every pass.

    If a worker process dies (it is killed, or OpenSees takes it down), the runs that were in
    flight are reported as failed and the pass goes on with new workers. The same call again
    then makes what is missing.
    """
    folder = paths.outside_repo(dataset_dir(cfg) if folder is None else folder, "a data set")
    _write_manifest(folder, cfg, specs, joins)
    todo = missing(specs, folder)
    report = {"started": datetime.datetime.now().isoformat(timespec="seconds"), "commit": paths.commit(),
              "processes": processes, "runs": len(specs), "skipped": len(specs) - len(todo), "done": 0,
              "not_started": 0, "failed": [], "stopped_by_the_guard": False, "bytes": 0, "simulated_s": 0.0}
    keep_free = cfg.storage.min_free_gb * 1e9 + processes * IN_FLIGHT_BYTES
    began, waiting, in_flight, made_by = time.perf_counter(), iter(todo), {}, set()
    log.info("%d of %d runs to generate into %s with %d processes", len(todo), len(specs), folder, processes)

    def workers() -> concurrent.futures.ProcessPoolExecutor:
        return concurrent.futures.ProcessPoolExecutor(processes, mp_context=multiprocessing.get_context("spawn"))

    pool = workers()
    try:
        while True:
            while len(in_flight) < processes and not report["stopped_by_the_guard"]:
                spec = next(waiting, None)
                if spec is None:
                    break
                if shutil.disk_usage(folder).free < keep_free:              # the free-space guard, before every run
                    report["stopped_by_the_guard"] = True
                    report["not_started"] = 1 + sum(1 for _ in waiting)
                    log.warning("stopped by the free-space guard: %d runs not started (%g GB have to stay free)",
                                report["not_started"], cfg.storage.min_free_gb)
                    break
                task = (cfg, spec, str(folder))
                try:
                    in_flight[pool.submit(_generate_one, task)] = spec
                except concurrent.futures.BrokenExecutor:        # a worker died: its runs fail below, the rest go on
                    log.warning("a worker process died; the pass goes on with new workers")
                    pool.shutdown(wait=False)
                    pool = workers()
                    in_flight[pool.submit(_generate_one, task)] = spec
            if not in_flight:
                break
            finished, _ = concurrent.futures.wait(in_flight, return_when=concurrent.futures.FIRST_COMPLETED)
            for future in finished:
                spec = in_flight.pop(future)
                if future.exception() is None:
                    found, worker = future.result()
                    made_by.add(worker)
                    survey.log_contact_steps(found, cfg.time.min_steps_per_contact)
                    report["done"] += 1
                    report["bytes"] += found["file_bytes"]
                    report["simulated_s"] += found["duration_s"]
                else:
                    report["failed"].append({"file": spec.file, "error": repr(future.exception())})
                    log.warning("FAILED %s: %r", spec.file, future.exception())
                handled = report["done"] + len(report["failed"])
                if handled % PROGRESS_EVERY == 0 or handled == len(todo):
                    elapsed = time.perf_counter() - began
                    log.info("%d of %d runs, %.1f GB, %.1f min, about %.0f min to go", handled, len(todo),
                             report["bytes"] / 1e9, elapsed / 60, elapsed / handled * (len(todo) - handled) / 60)
    finally:
        pool.shutdown()
    report["wall_s"] = time.perf_counter() - began
    report["worker_processes"] = len(made_by - {os.getpid()})        # one OpenSees model per process
    report["free_bytes_after"] = shutil.disk_usage(folder).free
    passes = _held(folder / "generation.json", {"passes": []})["passes"] + [report]
    (folder / "generation.json").write_text(json.dumps({"passes": passes}, indent=1) + "\n")
    return report


# =========================================================================== #
#  What came out
# =========================================================================== #
def index(folder: str | os.PathLike, specs: Sequence[RunSpec] | None = None) -> list[dict]:
    """One row per finished run of ``specs`` (default: every run the folder's manifest lists),
    in their order: the run's row of the manifest, the size of its file, and what its bearings
    did (:func:`vsgnn.survey.row`, kept in the file when it was written)."""
    folder = pathlib.Path(folder)
    runs = (json.loads((folder / "manifest.json").read_text())["runs"] if specs is None
            else [spec._asdict() for spec in specs])
    rows = []
    for run in runs:
        path = folder / run["file"]
        if path.exists():
            rows.append({**run, **runfile.attributes(path)["numbers"], "file_bytes": path.stat().st_size})
    return rows


def _size(rows: Sequence[dict]) -> dict:
    return {"runs": len(rows), "bytes": sum(one["file_bytes"] for one in rows),
            "simulated_s": sum(one["duration_s"] for one in rows)}


def summary(cfg, folder: str | os.PathLike | None = None, specs: Sequence[RunSpec] | None = None) -> dict:
    """The finished runs of ``specs`` (default: the manifest of ``cfg``) in ``folder`` (default
    :func:`dataset_dir`), taken together.

    Runs, bytes and simulated time, in all and per geometry, mode and role with the shares of
    steps in contact; the wall time of every generation pass of the folder; and under
    ``groups``, per geometry, :func:`vsgnn.survey.summary` of its runs (the hard landings against
    the step rule, the safeguard), again mode by mode and bridge by bridge, and the largest lift
    of a bearing under the records and in the synthetic runs with the run it is in. The groups
    are laid out as in the report of :func:`vsgnn.survey.steps`.
    """
    folder = pathlib.Path(dataset_dir(cfg) if folder is None else folder)
    specs = manifest(cfg) if specs is None else specs
    rows = index(folder, specs)
    rules = survey.rules(cfg)
    passes = _held(folder / "generation.json", {"passes": []})["passes"]

    def taken_by(found: Sequence[dict], key: str, name=str) -> dict:
        return {name(value): survey.summary(of_value, **rules) for (value,), of_value in survey.group(found, key).items()}

    def largest_lift(found: Sequence[dict]) -> dict:
        tops = {kind: max(of_kind, key=lambda one: one["max_lift_mm"]) for (kind,), of_kind in survey.group(found, "kind").items()}
        return {kind: {"mm": top["max_lift_mm"], "file": top["file"]} for kind, top in tops.items()}

    return {
        "folder": folder.name, "settings_hash": settings_hash(cfg), "model_dt": cfg.time.model_dt,
        "planned_runs": len(specs), **_size(rows),
        "wall_s": sum(one["wall_s"] for one in passes), "passes": passes,
        "by_geometry_mode_and_role": [
            {"geometry": name, "mode": mode, "role": role, **_size(found), **survey.pooled_shares(found)}
            for (name, mode, role), found in survey.group(rows, "geometry", "mode", "role").items()],
        **rules,
        # The step rule and the safeguard are read per geometry ("all").
        "groups": [{"dt": cfg.time.model_dt, "geometry": name, **_size(found), "all": survey.summary(found, **rules),
                    "by_mode": taken_by(found, "mode"), "by_bridge": taken_by(found, "seed", survey.bridge_name),
                    "largest_lift": largest_lift(found)}
                   for (name,), found in survey.group(rows, "geometry").items()],
    }

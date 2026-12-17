"""The hardware check: does data generation fit the machine it runs on?

    cases, batch = hardware.check_runs(cfg)                              # what the hardware check runs
    section = hardware.simulation_check(cfg, cases, hardware.DT_VALUES, batch, hardware.PROCESS_COUNTS)
    section = hardware.with_projection(section, cfg)                     # onto the free disk space
    hardware.write("simulation", section, cfg)                           # -> <runs dir>/hardware_check.json

The hardware check measures data generation:

- one three-minute run per geometry at every model step of :data:`DT_VALUES`, in a process of its own:
  the time OpenSees needs per simulated minute, the time with building and writing, the size of
  the run file and of each of its data sets, and the peak memory of the process;
- a batch of runs, run once with each process count of :data:`PROCESS_COUNTS` (1 to 12, for a
  machine with 12 cores): simulated minutes per minute of wall time, and the process count that
  gives the most;
- from these, the size of the data set of the config and the time to generate it at every such
  step, against the free space of the disk that holds the data directory less what
  ``storage.min_free_gb`` keeps free.

The run files of the check go to a scratch folder inside the data directory and are deleted
when it is done.
"""

from __future__ import annotations

import datetime
import importlib.metadata
import json
import multiprocessing
import os
import pathlib
import platform
import resource
import shutil
import subprocess
import sys
import time
from collections.abc import Sequence

import h5py

from vsgnn import config, generate, geometry, paths, survey

#: Process counts of the throughput measurement.
PROCESS_COUNTS = (1, 4, 8, 10, 12)

#: The model steps that are measured [s].
DT_VALUES = (0.002, 0.0015, 0.001)


# =========================================================================== #
#  The machine
# =========================================================================== #
def _sysctl(name: str) -> str | None:
    try:
        return subprocess.run(["sysctl", "-n", name], capture_output=True, text=True, check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def machine() -> dict:
    """The machine, the operating system and the versions of what the package runs on."""
    performance = int(_sysctl("hw.perflevel0.physicalcpu") or 0)
    efficiency = int(_sysctl("hw.perflevel1.physicalcpu") or 0)
    return {
        "model": _sysctl("hw.model"), "chip": _sysctl("machdep.cpu.brand_string"), "machine": platform.machine(),
        "performance_cores": performance, "efficiency_cores": efficiency,
        "physical_cores": int(_sysctl("hw.physicalcpu") or performance + efficiency),
        "logical_cores": os.cpu_count(), "ram_gb": int(_sysctl("hw.memsize") or 0) / 2**30,
        "os": f"{platform.system()} {platform.mac_ver()[0] or platform.release()}",
        "python": platform.python_version(),
        **{name: importlib.metadata.version(name) for name in ("numpy", "scipy", "openseespy", "h5py", "torch")},
    }


# =========================================================================== #
#  The data set of the config
# =========================================================================== #
def data_set_plan(cfg) -> dict:
    """How many runs the data set of ``cfg`` has and how much time they simulate: its manifest
    (:func:`vsgnn.generate.manifest`), counted. Test records are not in it (they are locked
    until the final evaluation). With the baseline config the manifest has 2,430 runs."""
    specs = generate.manifest(cfg)
    geometries = list(dict.fromkeys(spec.geometry for spec in specs))
    simulated = {name: sum((spec.n_steps - 1) * spec.dt for spec in specs if spec.geometry == name) for name in geometries}
    return {
        "geometries": geometries, "modes": list(dict.fromkeys(spec.mode for spec in specs)),
        "bridges_per_geometry": len({spec.seed for spec in specs}),
        "synthetic_runs": sum(spec.kind == "synthetic" for spec in specs),
        "recorded_runs": sum(spec.kind == "recorded" for spec in specs),
        "runs": len(specs),
        "simulated_s_per_geometry": simulated[geometries[0]], "simulated_h": sum(simulated.values()) / 3600.0,
        "not_counted": "test records (quarantined)",
    }


def projection(per_run: Sequence[dict], plan: dict, speed_up: float, free_bytes: float,
               min_free_gb: float) -> list[dict]:
    """Size and generation time of the data set of the config at every measured step, largest step
    first.

    ``per_run`` holds one measured run per geometry and step (``simulated_s``, ``total_s``,
    ``file_bytes``): bytes and seconds per simulated second are scaled to the simulated time of
    the plan. ``speed_up`` is what the best process count gains over one process. A step fits if
    the data set leaves ``min_free_gb`` free on a disk with ``free_bytes`` free now.
    """
    available = free_bytes - min_free_gb * 1e9
    found = []
    for dt in sorted({entry["dt"] for entry in per_run}, reverse=True):
        measured = {entry["geometry"]: entry for entry in per_run if entry["dt"] == dt}
        simulated = plan["simulated_s_per_geometry"]
        by_geometry = {name: measured[name]["file_bytes"] / measured[name]["simulated_s"] * simulated
                       for name in plan["geometries"]}
        seconds = sum(measured[name]["total_s"] / measured[name]["simulated_s"] * simulated for name in plan["geometries"])
        total = sum(by_geometry.values())
        found.append({"dt": dt, "bytes": total, "bytes_by_geometry": by_geometry,
                      "wall_h_one_process": seconds / 3600.0, "wall_h": seconds / speed_up / 3600.0,
                      "available_bytes": available, "fits": bool(total <= available),
                      "free_after_gb": (free_bytes - total) / 1e9})
    return found


# =========================================================================== #
#  The hardware check: simulation and storage
# =========================================================================== #
def _timed(task) -> dict:
    """One case, run and written in this process: the row of :func:`vsgnn.survey.row`, the
    time it took in all, the size of each data set of its file, and the peak memory of the
    process so far."""
    case, scratch = task
    started = time.perf_counter()
    name = (f"{case.cfg.data.geometry}_{case.cfg.data.mode}_{survey.bridge_name(case.seed)}_"
            f"{1e3 * case.cfg.time.model_dt:g}ms_{survey.file_name(case)}")
    row = survey.row(case, save_as=pathlib.Path(scratch) / name)
    row["total_s"] = time.perf_counter() - started
    with h5py.File(pathlib.Path(scratch) / row["file"], "r") as file:
        sizes = {}
        file.visititems(lambda name, item: sizes.update({name: item.id.get_storage_size()})
                        if isinstance(item, h5py.Dataset) else None)
    row["bytes_by_data_set"] = sizes
    # ru_maxrss is in bytes on macOS and in kilobytes on Linux.
    row["peak_rss_bytes"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * (1 if sys.platform == "darwin" else 1024)
    row["pid"] = os.getpid()
    return row


def _in_processes(cases, processes: int, scratch, fresh_process_per_run: bool = False) -> tuple[float, list[dict]]:
    """``cases`` run and written by ``processes`` worker processes: the wall time from starting
    the workers to the last result, and the rows."""
    started = time.perf_counter()
    with multiprocessing.get_context("spawn").Pool(processes, maxtasksperchild=1 if fresh_process_per_run else None) as pool:
        rows = pool.map(_timed, [(case, str(scratch)) for case in cases], chunksize=1)
    return time.perf_counter() - started, rows


def check_runs(cfg, geometries: Sequence[str] | None = None, record: str | None = None, recorded: bool = False,
               batch_per_geometry: int = 8) -> tuple[list[survey.Case], list[survey.Case]]:
    """What the hardware check runs, ``(cases, batch)``: per geometry one case to be measured on
    its own, and ``batch_per_geometry`` runs for the throughput. By default these are synthetic
    three-minute runs on the design bridge: version 0 of ``record`` (default: the first training
    record), and versions 0, 1, ... of the training records. With ``recorded`` the record itself
    is run instead, on the design bridge and for the batch on variants too: a quick check."""
    record = record or cfg.data.train_records[0]
    cases, batch = [], []
    for name in geometries or geometry.DEFINITIONS:
        of_geometry = config.with_overrides(cfg, {"data.geometry": name})
        if recorded:
            cases.append(survey.Case(of_geometry, None, record, None))
            batch += [survey.Case(of_geometry, seed, record, None) for seed in (None, *range(batch_per_geometry - 1))]
        else:
            cases.append(survey.Case(of_geometry, None, record, 0))
            versions = -(-batch_per_geometry // len(cfg.data.train_records))       # enough versions for the batch
            batch += survey.training_cases(of_geometry, versions=versions)[:batch_per_geometry]
    return cases, batch


def simulation_check(cfg, cases: Sequence[survey.Case], dt_values: Sequence[float], batch: Sequence[survey.Case],
                     process_counts: Sequence[int], scratch: str | os.PathLike | None = None) -> dict:
    """The hardware check. ``cases`` are measured one by one, each in a process of its
    own, at every step of ``dt_values``; ``batch`` is run with every process count of
    ``process_counts`` at the step of ``cfg``. The run files go to ``scratch`` (default: a
    folder inside the data directory), which is removed at the end.
    """
    scratch = paths.outside_repo(scratch or paths.data_dir(cfg.storage.data_dir) / "hardware_check", "the scratch folder")
    try:
        at_steps = [case._replace(cfg=config.with_overrides(case.cfg, {"time.model_dt": dt}))
                    for dt in dt_values for case in cases]
        _, rows = _in_processes(at_steps, processes=1, scratch=scratch, fresh_process_per_run=True)
        per_run = [{"geometry": row["geometry"], "dt": row["dt"], "record": row["record"], "version": row["version"],
                    "n_steps": row["n_steps"], "simulated_s": row["duration_s"], "opensees_s": row["wall_s"],
                    "total_s": row["total_s"], "s_per_simulated_minute": row["wall_s"] / row["duration_s"] * 60.0,
                    "file_bytes": row["file_bytes"], "bytes_by_data_set": row["bytes_by_data_set"],
                    "peak_rss_bytes": row["peak_rss_bytes"]} for row in rows]

        throughput, peak = [], 0
        for processes in process_counts:
            wall, rows = _in_processes(batch, processes, scratch)
            simulated = sum(row["duration_s"] for row in rows)
            peak = max(peak, *(row["peak_rss_bytes"] for row in rows))
            throughput.append({"processes": processes, "runs": len(rows), "simulated_s": simulated, "wall_s": wall,
                               "simulated_min_per_wall_min": simulated / wall,
                               "workers_used": len({row["pid"] for row in rows})})
    finally:
        shutil.rmtree(scratch, ignore_errors=True)

    best = max(throughput, key=lambda entry: entry["simulated_min_per_wall_min"])
    alone = min(throughput, key=lambda entry: entry["processes"])
    return {
        "model_dt": cfg.time.model_dt, "per_run": per_run, "throughput": throughput,
        "best_processes": best["processes"],
        "speed_up": best["simulated_min_per_wall_min"] / alone["simulated_min_per_wall_min"] * alone["processes"],
        "peak_rss_bytes_per_process": peak,
    }


def with_projection(section: dict, cfg) -> dict:
    """``section`` of :func:`simulation_check` with the data set of the config projected onto the disk
    of the data directory."""
    plan = data_set_plan(cfg)
    measured = sorted({entry["geometry"] for entry in section["per_run"]})
    folder = paths.data_dir(cfg.storage.data_dir)
    while not folder.exists():
        folder = folder.parent
    free = shutil.disk_usage(folder).free
    return {**section, "plan": plan, "projected_geometries": measured, "disk": str(folder), "free_bytes": free,
            "min_free_gb": cfg.storage.min_free_gb,
            "projection": projection(section["per_run"], {**plan, "geometries": measured}, section["speed_up"],
                                     free, cfg.storage.min_free_gb)}


def write(name: str, section: dict, cfg) -> pathlib.Path:
    """Put ``section`` under ``name`` into ``hardware_check.json`` of the runs directory, with
    the machine it was measured on. The sections of other checks stay as they are."""
    path = paths.runs_dir(cfg.storage.runs_dir) / "hardware_check.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    held = json.loads(path.read_text()) if path.exists() else {}
    held["machine"] = machine()
    held[name] = {"measured": datetime.datetime.now().isoformat(timespec="seconds"), **section}
    path.write_text(json.dumps(held, indent=1) + "\n")
    return path

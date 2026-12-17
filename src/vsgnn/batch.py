"""Lists of named runs, started in the background, one process per run.
Their results table is :mod:`vsgnn.table`.

    python experiments/batch.py start experiments/packages/package_1.yaml
    python experiments/batch.py status experiments/packages/package_1.yaml
    python experiments/batch.py table

**A list** (`experiments/packages/<name>.yaml`) holds a ``name``, how many of its runs go side by
side (``at_once``) and its ``runs``: the config file of each, in `configs/` beside the folder of
the list, either as a file name or as ``{config: <file>, repetitions: [0, 1, 2]}``. It may also
say how many seconds lie between two starts (``apart_s``): a run takes most memory while it
loads its windows, and runs that load at the same moment add those peaks up. A list may also
name the test records its runs are scored on once at the end (``final_records``). A run is
called after the experiment of its config and its repetition, `<experiment.name>_r<k>`, and its
folder is `<runs>/experiments/<that name>`, outside the repo (:func:`folder`). All lists share
that folder, so a name is used once.

**start** hands a list to a supervisor in the background, under `caffeinate -i`, so that a Mac
does not go to sleep while it runs, and returns; it therefore needs macOS. (`caffeinate` turns into the supervisor and
leaves a child of its own name that holds the assertion for as long as the supervisor lives.)
The supervisor (:func:`supervise`) starts one
process per run, `experiments/run.py` with the config, the repetition and the folder of the run,
``at_once`` of them side by side, and writes what it does to `<runs>/experiments/<list>.log`.
What a run prints goes to `process.log` in its folder, beside its own `run.log`. A run that has
its results is left alone and one that was interrupted goes on from its last checkpoint
(:func:`state`), so a list may be started again at any time. A run that fails does not stop the
others. `start` refuses a repo with uncommitted changes, because a run records the commit it was
started with. Nothing is started while a folder would mix two runs up (:func:`check`): one that
records another config than the list asks for, as a trial of the list with changed fields leaves
it, or one whose process is still there.

When the last run of a list has ended, the supervisor writes the table of the folder
(:func:`vsgnn.table.write`): `results.csv` and `results.json`, one row per run of every list.
"""

from __future__ import annotations

import argparse
import datetime
import json
import math
import os
import pathlib
import re
import shlex
import subprocess
import sys
import time
from collections.abc import Sequence
from typing import NamedTuple

from vsgnn import config, paths, table

#: The process of one run: the interpreter this one runs in, and `experiments/run.py`.
RUN = (sys.executable, str(paths.REPO_ROOT / "experiments" / "run.py"))

#: What keeps a Mac awake while a list runs (macOS only).
AWAKE = ("caffeinate", "-i")

#: How often a supervisor looks at its runs [s].
POLL_S = 5.0

#: The keys of a list file, and the two it may leave out.
KEYS, OPTIONAL = ("name", "at_once", "runs"), ("apart_s", "final_records")


# =========================================================================== #
#  A list and its runs
# =========================================================================== #
class Entry(NamedTuple):
    """One run of a list."""

    config: pathlib.Path    # its config file
    repetition: int         # which repetition of that config it is (`training.repetition`)
    name: str               # `<experiment.name>_r<repetition>`: the name of the run and of its folder
    continues: str | None = None    # the experiment whose run of the same repetition it goes on from (`training.continues`)


class Batch(NamedTuple):
    """A list of runs."""

    name: str
    at_once: int                    # how many of its runs go side by side
    entries: tuple[Entry, ...]
    path: pathlib.Path              # the file it was read from
    apart_s: float = 0.0            # seconds between two starts: a run takes most memory while it loads
    final_records: tuple[str, ...] = ()     # the test records its runs are scored on once, when all have ended


def read(path: str | os.PathLike) -> Batch:
    """The list in the file ``path`` (see the module text). Every config is loaded, so a list
    that can be read names only runs that can be started."""
    path = pathlib.Path(path).resolve()
    raw = config.read_yaml(path)
    if not isinstance(raw, dict) or not set(KEYS) <= set(raw) <= {*KEYS, *OPTIONAL}:
        raise ValueError(f"{path}: a list holds {', '.join(KEYS)}, and may hold {', '.join(OPTIONAL)}; this one holds "
                         f"{', '.join(sorted(raw)) if isinstance(raw, dict) else 'no mapping'}")
    if not isinstance(raw["at_once"], int) or raw["at_once"] < 1:
        raise ValueError(f"{path}: at_once is the number of runs side by side, at least 1; got {raw['at_once']!r}")
    # A list may keep the starts of its runs apart; without the key they start together.
    apart_s = raw.get("apart_s", 0.0)
    if isinstance(apart_s, bool) or not isinstance(apart_s, (int, float)) or not math.isfinite(apart_s) or apart_s < 0:
        raise ValueError(f"{path}: apart_s is the seconds between two starts, a number that is not negative; got {apart_s!r}")
    entries = []
    for asked in raw["runs"]:
        asked = {"config": asked} if isinstance(asked, str) else asked
        if not isinstance(asked, dict) or not {"config"} <= set(asked) <= {"config", "repetitions"}:
            raise ValueError(f"{path}: a run is a config file, or config and repetitions; got {asked!r}")
        file = path.parent.parent / "configs" / asked["config"]
        if not file.exists():
            raise FileNotFoundError(f"{path} names the config {asked['config']}, which is not in {file.parent}")
        of_config = config.load(file)
        for repetition in asked.get("repetitions", [of_config.training.repetition]):
            entries.append(Entry(file, int(repetition), run_name(of_config.experiment.name, int(repetition)), of_config.training.continues))
    twice = sorted({entry.name for entry in entries if sum(other.name == entry.name for other in entries) > 1})
    if twice:
        raise ValueError(f"{path}: every run of a list has a name of its own; twice: {', '.join(twice)}")
    # A list names the records of its final evaluation; without the key it has none.
    final_records = raw.get("final_records", [])
    if not isinstance(final_records, list) or not all(isinstance(name, str) for name in final_records):
        raise ValueError(f"{path}: final_records is the list of the test records the runs are scored on at the end; got {final_records!r}")
    return Batch(str(raw["name"]), raw["at_once"], tuple(entries), path, float(apart_s), tuple(final_records))


def run_name(experiment: str, repetition: int) -> str:
    """What a run of a list is called, and with it its folder: `<experiment.name>_r<repetition>`."""
    return f"{experiment}_r{repetition}"


def folder(runs_dir: str | os.PathLike | None = None) -> pathlib.Path:
    """Where the runs of every list are, and their table: `experiments` under the runs
    directory."""
    return paths.runs_dir(runs_dir) / "experiments"


def log_of(batch: Batch, where: str | os.PathLike) -> pathlib.Path:
    """The log the supervisor of the list ``batch`` writes in the folder ``where`` of its runs: `<list>.log`."""
    return pathlib.Path(where) / f"{batch.name}.log"


def final_log_of(batch: Batch, where: str | os.PathLike) -> pathlib.Path:
    """The log the final evaluation of the list ``batch`` writes in the folder ``where`` of its runs: `<list>_final.log`."""
    return pathlib.Path(where) / f"{batch.name}_final.log"


def state(run_dir: str | os.PathLike) -> str:
    """Where the run in ``run_dir`` stands: `done` with its results complete (the entry `leaning`, which
    a run writes last, is there);
    `interrupted` with a checkpoint to go on from; `new` otherwise."""
    run_dir = pathlib.Path(run_dir)
    results = run_dir / "results.json"
    # A run writes its results once before it measures what its checkpoint leans on and once with it (`vsgnn.train`).
    if results.exists() and "leaning" in json.loads(results.read_text()):
        return "done"
    return "interrupted" if (run_dir / "last.pt").exists() else "new"


def command(entry: Entry, run_dir: str | os.PathLike, launcher: Sequence[str] = RUN, overrides: Sequence[str] = ()) -> list[str]:
    """The process of the run ``entry`` in ``run_dir``: ``launcher`` with its config, its
    repetition and its folder, the fields ``overrides`` (`field=value`) changed for it, the
    folder of the run it goes on from where its config names one (:func:`goes_on_from`), and
    `--resume` where the run was interrupted."""
    asked = [*launcher, str(entry.config), "--set", f"training.repetition={entry.repetition}", "--run-dir", str(run_dir)]
    for one in overrides:
        asked += ["--set", one]
    source = goes_on_from(entry, run_dir)
    if source is not None:
        asked += ["--continues", str(source)]
    return asked + (["--resume"] if state(run_dir) == "interrupted" else [])


def goes_on_from(entry: Entry, run_dir: str | os.PathLike) -> pathlib.Path | None:
    """The folder of the run that the run ``entry`` in ``run_dir`` goes on from: the run
    of the experiment its config names, in its own repetition, beside its own folder. None for
    a run that goes on from none."""
    return None if entry.continues is None else pathlib.Path(run_dir).parent / run_name(entry.continues, entry.repetition)


#: What a run may leave in its folder before it has written its record.
BEFORE_THE_RECORD = {"process.log", "process.pid", "run.log"}


def _settings(overrides: Sequence[str]) -> dict[str, object]:
    """Fields changed for every run of a list, `field=value` as on the command line, as
    :func:`vsgnn.config.load` takes them. The repetition is not among them: the repetitions of
    a list are named in the list, and the folder of a run is called after its own."""
    found = config.parse_overrides(overrides)
    if "training.repetition" in found:
        raise ValueError("training.repetition is not changed for every run of a list: a list names the repetitions of each of its "
                         "configs (`{config: <file>, repetitions: [...]}`), and the folder of a run is called after its own")
    return found


def _process_of(run_dir: pathlib.Path) -> int | None:
    """The process of the run in ``run_dir`` if it is still there: the one its supervisor
    noted, alive and still called with that folder."""
    run_dir = run_dir.resolve()                                                     # a supervisor calls a run with its folder in full
    noted = run_dir / "process.pid"
    if not noted.exists():
        return None
    pid = int(noted.read_text())
    called = subprocess.run(["ps", "-o", "command=", "-p", str(pid)], capture_output=True, text=True).stdout
    return pid if alive(pid) and str(run_dir) in called else None


def check(batch: Batch, where: str | os.PathLike, overrides: Sequence[str] = ()) -> None:
    """Refuse the folder ``where`` for the list ``batch`` (with the fields ``overrides`` changed)
    if starting it would mix two runs up. A run whose process is still there would be started
    a second time on the same checkpoint (RuntimeError). A folder that records another config
    than the one asked for would be taken for a run of the list, left alone if it is finished
    and resumed with other settings if it is not; and a folder that holds the beginnings of a
    run and no record of its config cannot be held against the one asked for (ValueError).
    A run that goes on from another is not started while that one is not done
    (ValueError). Each is named."""
    settings = _settings(overrides)
    for entry in batch.entries:
        run_dir = pathlib.Path(where) / entry.name
        # A list is not started while a run that one of its runs goes on from is not done.
        source = goes_on_from(entry, run_dir)
        if source is not None and state(run_dir) != "done" and state(source) != "done":
            raise ValueError(f"the run {entry.name} goes on from {source.name}, which is not done ({state(source)}): {source}")
        pid = _process_of(run_dir)
        if pid is not None:
            raise RuntimeError(f"the run {entry.name} is still running (process {pid}, in {run_dir}): it is not started a second time. "
                               "Wait for it, or stop that process first")
        if not (run_dir / "run.json").exists():
            # Before its record a run of `training.state_noise: auto` trains a probe (`calibration/`), under settings
            # that nothing here can be held against.
            unrecorded = sorted(one.name for one in run_dir.iterdir() if one.name not in BEFORE_THE_RECORD) if run_dir.exists() else []
            if unrecorded:
                raise ValueError(f"the folder of the run {entry.name} holds the beginnings of a run and no record of its config "
                                 f"({', '.join(unrecorded)}): {run_dir}. Move that folder away to start anew")
            continue
        recorded = json.loads((run_dir / "run.json").read_text()).get("config")
        if recorded is None:
            continue
        asked = config.to_dict(config.load(entry.config, {**settings, "training.repetition": entry.repetition}))
        there = table.changes(config.to_dict(config.from_record(recorded)[0]), asked)
        if there:
            raise ValueError(f"the folder of the run {entry.name} holds a run of another config than the list asks for ({'; '.join(there)} "
                             f"there): {run_dir}. A trial of a list goes to a folder of its own (--to); move that folder away to start anew")


# =========================================================================== #
#  The supervisor
# =========================================================================== #
def _duration(seconds: float) -> str:
    seconds = int(round(seconds))
    if seconds >= 3600:
        return f"{seconds // 3600} h {seconds % 3600 // 60:02d} min"
    return f"{seconds // 60} min {seconds % 60:02d} s" if seconds >= 60 else f"{seconds} s"


def _say(log: pathlib.Path, text: str) -> None:
    with open(log, "a", encoding="utf-8") as file:
        file.write(f"{time.strftime('%Y-%m-%d %H:%M:%S')}  {text}\n")


def supervise(batch: Batch, where: str | os.PathLike, launcher: Sequence[str] = RUN, overrides: Sequence[str] = (),
              poll_s: float = POLL_S) -> dict[str, int | None]:
    """Run every run of ``batch`` that is not done, in the folder ``where``, one process each
    and ``batch.at_once`` side by side, and write the table at the end. Returns the exit status
    of every run; None for one that was done already. It blocks until the last run has ended
    (:func:`start` puts it in the background)."""
    where = paths.outside_repo(where, "the folder of the runs of a list")
    check(batch, where, overrides)
    where.mkdir(parents=True, exist_ok=True)
    log = log_of(batch, where)
    statuses: dict[str, int | None] = {entry.name: None for entry in batch.entries}
    waiting = [entry for entry in batch.entries if state(where / entry.name) != "done"]
    _say(log, f"{batch.name}: {len(batch.entries)} runs, {len(waiting)} to do, at most {batch.at_once} side by side, commit {paths.commit()}"
              f"{', with ' + ', '.join(overrides) if overrides else ''}")
    running: dict[str, tuple[subprocess.Popen, float]] = {}
    last_start = float("-inf")
    while waiting or running:
        while waiting and len(running) < batch.at_once and time.time() - last_start >= batch.apart_s:
            entry, last_start = waiting.pop(0), time.time()
            run_dir = where / entry.name
            run_dir.mkdir(parents=True, exist_ok=True)
            asked = command(entry, run_dir, launcher, overrides)
            with open(run_dir / "process.log", "a", encoding="utf-8") as printed:
                process = subprocess.Popen(asked, stdout=printed, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, cwd=paths.REPO_ROOT)
            (run_dir / "process.pid").write_text(f"{process.pid}\n")
            running[entry.name] = (process, time.time())
            _say(log, f"started {entry.name} (pid {process.pid}){', resumed from its last checkpoint' if asked[-1] == '--resume' else ''}")
        time.sleep(min(poll_s, batch.apart_s) if waiting and batch.apart_s else poll_s)
        for name, (process, began) in list(running.items()):
            status = process.poll()
            if status is not None:
                del running[name]
                statuses[name] = status
                _say(log, f"ended {name} with status {status} after {_duration(time.time() - began)}")
    failed = [name for name, status in statuses.items() if status]
    written, _ = table.write(where)
    _say(log, f"{batch.name}: {sum(status == 0 for status in statuses.values())} ended well, {len(failed)} failed"
              f"{': ' + ', '.join(failed) if failed else ''}; the table of every finished run is {written}")
    return statuses


class Stint(NamedTuple):
    """One start of a run of a list and the end that followed it, from the log of its supervisor."""

    run: str
    began: float            # [s] its start, since the first line of the log
    ended: float | None     # [s] its end, the same; None while it has not ended
    status: int | None      # the exit status of its process; None while it has not ended


#: A line of the log of a supervisor that says a run was started or has ended (:func:`supervise`).
_OF_A_RUN = re.compile(r"(started|ended) (\S+)(?: \(pid \d+\).*| with status (-?\d+) after .*)")


def schedule(log: str | os.PathLike) -> list[Stint]:
    """How a list played out, from the log its supervisor wrote (:func:`supervise`): every start
    of a run with the end that followed it, in the order of the starts, in seconds since the
    first line of the log. A run that was started again after its supervisor was stopped has a
    stint per start, and an end belongs to the latest start of its run that has none yet; an
    end without a start is left out. A log that is not there has no stints."""
    # The log of a supervisor is the record of how its list was scheduled.
    log = pathlib.Path(log)
    spans: list[Stint] = []
    first = None
    for line in log.read_text().splitlines() if log.exists() else ():
        stamp, _, said = line.partition("  ")
        try:
            at = datetime.datetime.strptime(stamp, "%Y-%m-%d %H:%M:%S")
        except ValueError:
            continue                                                                    # what a process printed into the log
        first = at if first is None else first
        of_a_run = _OF_A_RUN.fullmatch(said)
        if of_a_run is None:
            continue
        what, run, status = of_a_run.groups()
        seconds = (at - first).total_seconds()
        if what == "started":
            spans.append(Stint(run, seconds, None, None))
            continue
        open_ones = [k for k, span in enumerate(spans) if span.run == run and span.ended is None]
        if open_ones:
            spans[open_ones[-1]] = spans[open_ones[-1]]._replace(ended=seconds, status=int(status))
    return spans


def _from_a_clean_repo(why: str) -> None:
    """Refuse a repo with uncommitted changes, or one git cannot read; ``why`` says why a clean one
    is asked for."""
    commit = paths.commit()
    if commit is None or commit.endswith("+"):
        raise RuntimeError(f"the repo has uncommitted changes, or git cannot say (commit {commit}): {why}")


def projected_ends(batch: Batch, projection: Sequence[dict]) -> dict[str, float]:
    """The hours after the start of the list ``batch`` at which a projection has each of its
    runs end, run -> hours, to draw beside how the list played out (:func:`schedule`).
    ``projection`` has one entry per run of the list, in its order: ``run``, the experiment of
    the run, and ``ends_after_h``. A projection that is not of the runs of this list in this
    order is refused: an end beside another run would be a wrong picture."""
    if len(projection) != len(batch.entries):
        raise ValueError(f"the list {batch.name} has {len(batch.entries)} runs, the projection {len(projection)}")
    for entry, projected in zip(batch.entries, projection):
        if run_name(projected["run"], entry.repetition) != entry.name:
            raise ValueError(f"the projection has {projected['run']} where the list {batch.name} has {entry.name}")
    return {entry.name: float(projected["ends_after_h"]) for entry, projected in zip(batch.entries, projection)}


def final(batch: Batch, where: str | os.PathLike, evaluate=None) -> dict[str, dict]:
    """The final evaluation of the list ``batch`` in the folder ``where``: every run of the
    list scored once on the ``final_records`` of the list, with the checkpoint it kept, and the
    table of the folder written again. Those test records are unlocked only then. Refused while a
    run of the list is not done or its process is still there and from a repo with uncommitted
    changes (RuntimeError), and for a list that names no such record (ValueError).
    ``evaluate(run_dirs, records)`` does the work (default
    :func:`vsgnn.train.final_evaluations`, which simulates the runs of those records first).
    When it began, on which records and from which commit, and when every run was scored,
    stands in a log of its own (:func:`final_log_of`)."""
    if not batch.final_records:
        raise ValueError(f"the list {batch.name} names no final_records: it has no final evaluation")
    _from_a_clean_repo("the final evaluation records the commit that scored it and is made once, so commit first")
    run_dirs = [pathlib.Path(where) / entry.name for entry in batch.entries]
    not_done = [run_dir.name for run_dir in run_dirs if state(run_dir) != "done" or _process_of(run_dir) is not None]
    if not_done:
        raise RuntimeError(f"the final evaluation of the list {batch.name} waits for all of its runs: {', '.join(not_done)} "
                           f"{'is' if len(not_done) == 1 else 'are'} not done")
    if evaluate is None:
        from vsgnn import train                                                     # a supervisor does not need the training loop
        evaluate = train.final_evaluations
    log = final_log_of(batch, where)
    _say(log, f"{batch.name}: the final evaluation of its {len(run_dirs)} runs on {', '.join(batch.final_records)}, commit {paths.commit()}")
    found = evaluate(run_dirs, batch.final_records)
    written, _ = table.write(where)
    _say(log, f"{batch.name}: scored {', '.join(found)}; the table of every finished run is {written}")
    return found


def alive(pid: int) -> bool:
    """Whether the process ``pid`` is there."""
    try:
        os.kill(pid, 0)
    except (ProcessLookupError, PermissionError):
        return False
    return True


def start(path: str | os.PathLike, where: str | os.PathLike | None = None, launcher: Sequence[str] = RUN, overrides: Sequence[str] = (),
          poll_s: float = POLL_S, dirty: bool = False) -> int:
    """Hand the list in ``path`` to a supervisor in the background, under `caffeinate -i`, and
    return its process id at once. ``where`` is the folder of the runs (default:
    :func:`folder`). Refused while the supervisor of that list is still running, and, unless
    ``dirty``, for a repo with uncommitted changes."""
    batch = read(path)
    # A list is started from a clean repo; `dirty` is for trying out the supervisor itself.
    if not dirty:
        _from_a_clean_repo("a run records the commit it was started with, so commit first (or pass dirty for a trial)")
    where = paths.outside_repo(folder() if where is None else where, "the folder of the runs of a list")
    pid_file = where / f"{batch.name}.pid"
    if pid_file.exists() and alive(int(pid_file.read_text())):
        raise RuntimeError(f"the list {batch.name} is already running (process {int(pid_file.read_text())}; its log: {log_of(batch, where)})")
    check(batch, where, overrides)                                                  # here too: the caller hears of it, not only the log
    where.mkdir(parents=True, exist_ok=True)
    asked = [*AWAKE, sys.executable, str(paths.REPO_ROOT / "experiments" / "batch.py"), "run", str(batch.path), "--to", str(where),
             "--poll", str(poll_s), "--launcher", *launcher]
    for one in overrides:
        asked += ["--set", one]
    # The shell puts the supervisor in the background and ends, so that the supervisor belongs to no caller.
    in_the_background = f"{shlex.join(asked)} >> {shlex.quote(str(log_of(batch, where)))} 2>&1 < /dev/null & echo $!"
    pid = int(subprocess.run(["/bin/sh", "-c", in_the_background], capture_output=True, text=True, check=True, cwd=paths.REPO_ROOT,
                             start_new_session=True).stdout)
    pid_file.write_text(f"{pid}\n")
    return pid


def status(batch: Batch, where: str | os.PathLike) -> list[dict]:
    """Where every run of ``batch`` stands in the folder ``where``: its :func:`state`, whether
    its process is there, the epochs it has done of those it was started with (those of its
    record; of its config where it has no record yet), and the validation rollout NMSE of its
    last epoch and of its best."""
    found = []
    for entry in batch.entries:
        run_dir = pathlib.Path(where) / entry.name
        told = json.loads((run_dir / "run.json").read_text()) if (run_dir / "run.json").exists() else {}
        cost = told.get("cost", {"epochs": 0, "learning_curve": []})
        of_run = config.from_record(told["config"])[0] if "config" in told else config.load(entry.config)
        curve = [epoch["nmse"] for epoch in cost["learning_curve"]]
        found.append({"run": entry.name, "state": state(run_dir), "running": _process_of(run_dir) is not None, "epochs": cost["epochs"],
                      "of": of_run.training.optimiser.epochs_in_all, "last_nmse": curve[-1] if curve else None, "best_nmse": min(curve, default=None)})
    return found


# =========================================================================== #
#  From the command line (experiments/batch.py)
# =========================================================================== #
def main(arguments: Sequence[str]) -> int:
    """`experiments/batch.py`: start a list, run it in the foreground, say where its runs stand,
    or write the table. Returns the exit status."""
    parser = argparse.ArgumentParser(prog="experiments/batch.py", description="Lists of named runs and their results table.")
    commands = parser.add_subparsers(dest="command", required=True)
    for name, what in (("start", "hand a list to a supervisor in the background, under caffeinate -i"),
                       ("run", "run a list here, in the foreground: what start puts in the background"),
                       ("status", "where every run of a list stands")):
        one = commands.add_parser(name, help=what)
        one.add_argument("list", help="a list file, for example experiments/packages/package_1.yaml")
        one.add_argument("--to", metavar="FOLDER", help="the folder of the runs (default: experiments under the runs directory)")
        if name != "status":
            one.add_argument("--set", dest="overrides", action="append", default=[], metavar="FIELD=VALUE",
                             help="change one field of the config of every run of the list, for a trial (may be given several times)")
            one.add_argument("--poll", type=float, default=POLL_S, metavar="SECONDS", help="how often the supervisor looks at its runs")
            one.add_argument("--launcher", nargs="+", default=list(RUN), metavar="WORD", help="the process of one run (default: experiments/run.py)")
    commands.choices["start"].add_argument("--dirty", action="store_true", help="start although the repo has uncommitted changes (a trial)")
    commands.add_parser("table", help="write results.csv and results.json of every finished run").add_argument("--to", metavar="FOLDER")
    last = commands.add_parser("final", help="the final evaluation of a list whose runs have all ended: its test records, simulated and scored once")
    last.add_argument("list", help="a list file that names its final_records")
    last.add_argument("--to", metavar="FOLDER", help="the folder of the runs (default: experiments under the runs directory)")
    asked = parser.parse_args(arguments)
    where = folder() if asked.to is None else pathlib.Path(asked.to)
    if asked.command == "table":
        written, also = table.write(where)
        print(f"{len(table.rows(where))} rows: {written} and {also.name}")
        return 0
    if asked.command == "final":
        for run, found in final(read(asked.list), where).items():
            print(f"{run}: {', '.join(found['records'])}: rollout RMSE of the unmeasured joints "
                  f"{found['evaluation']['rollout']['model']['unmeasured']['rmse_mm']:.4g} mm")
        return 0
    if asked.command == "start":
        pid = start(asked.list, where, asked.launcher, asked.overrides, asked.poll, asked.dirty)
        print(f"{read(asked.list).name}: the supervisor is process {pid}; its log is {log_of(read(asked.list), where)}")
        return 0
    if asked.command == "run":
        return int(any(supervise(read(asked.list), where, asked.launcher, asked.overrides, asked.poll).values()))
    for one in status(read(asked.list), where):
        nmse = "" if one["last_nmse"] is None else f", validation rollout NMSE {one['last_nmse']:.4g} in its last epoch, {one['best_nmse']:.4g} at best"
        print(f"{one['run']}: {one['state']}{', running' if one['running'] else ''}, epoch {one['epochs']} of {one['of']}{nmse}")
    return 0

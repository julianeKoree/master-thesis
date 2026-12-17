"""Figures and numbers on why the hybrid is worse away from contact, at the steps of an event without contact.

    python scripts/figures/away_from_contact.py {away-from-contact,away-from-contact-figures,force-of-event} [--runs FILE] [--to FOLDER]

All three analyses write into ``results/figures/away-from-contact/``: the figures (10 inches at
160 dpi, so 1600 px wide) and the numbers (``away_from_contact.json``, ``force_of_event.json``).
Rerunning one regenerates what it wrote. None of them trains a model. All three read one run list,
``scripts/figures/away_from_contact_runs.json``, or the file that ``--runs`` names.
With ``--to`` they write their figures and numbers under another folder than ``results/``.

The script only calls the package and draws. The numbers are measured by the package and written
to the numbers file as the package gave them. Which runs, which events, which names and which
titles stand in the run list. The trained runs and the generated data set lie outside the
repository, by default in ``../vsgnn_runs/experiments/`` and in ``../vsgnn_data``.

**away-from-contact** takes the three measures of `vsgnn.phases` on the six stage-1 runs of
package 3b, over their validation events (Loma Prieta) and over the events of the final evaluation
they have had (San Fernando, which is open; nothing is chosen on it): the error of every run by
phase of an event, and of the core of a hybrid alone (`phases.error_by_phase`); the force of every
hybrid's network per support edge (`phases.force_by_edge`); and every hybrid rolled out with the
stored scalar in the place of its network's at the steps without contact, at the steps with
contact and at every step (`phases.swapped`). It draws the figures of the first and the third.

**away-from-contact-figures** draws those figures again from the numbers file, without scoring.

**force-of-event** rolls one hybrid out over one event (`phases.force_of_event`) and draws the
scalar its network gave beside the stored one at the steps without contact. Its numbers file
says which event and which stretch; the two histories themselves are not kept.

Runs are scored side by side, each in a process of its own on one thread.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import multiprocessing
import pathlib
import re

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import torch  # noqa: E402

from vsgnn import config, paths, phases, plots  # noqa: E402

REPO = pathlib.Path(__file__).resolve().parents[2]
RESULTS = REPO / "results"


#: The one folder of figures the three analyses write into.
FOLDER = "away-from-contact"


def runs_dir() -> pathlib.Path:
    return paths.runs_dir(config.load(config.BASELINE).storage.runs_dir)


def read(folder: pathlib.Path, name: str) -> dict:
    return json.loads((folder / name).read_text())


# =========================================================================== #
#  Writing the numbers
# =========================================================================== #


def as_json(numbers: dict) -> str:
    """``numbers`` as JSON, indented, with every list that holds no list or mapping on one line."""
    text = json.dumps(numbers, indent=1, default=lambda values: values.tolist())            # an array of the package as a list
    return re.sub(r"\[\s+([^\[\]{}]*?)\s+\]", lambda found: "[" + " ".join(found.group(1).split()) + "]", text) + "\n"


# =========================================================================== #
#  What every analysis of this script uses
# =========================================================================== #
def saver(out: pathlib.Path):
    def save(fig, name):
        fig.savefig(out / f"{name}.png", dpi=160)
        plt.close(fig)
        print(f"  {name}.png", flush=True)
    return save


def look(of: dict) -> plots.Look:
    """How a run list says a row is drawn: ``colour`` (a colour of `vsgnn.plots` by name), ``line`` and ``filled``."""
    return plots.Look(getattr(plots, of["colour"]), of.get("line", "-"), of.get("filled", True))


# =========================================================================== #
#  Several runs side by side
# =========================================================================== #
def side_by_side(function, tasks: dict[str, tuple[tuple, dict]], processes: int) -> dict:
    """``label -> function(*args, **named)`` for every task, up to ``processes`` at a time, each in a process of its own on
    one thread (a run is scored on the thread count it recorded). The order of ``tasks`` is kept."""
    with concurrent.futures.ProcessPoolExecutor(processes, mp_context=multiprocessing.get_context("spawn"), initializer=torch.set_num_threads,
                                                initargs=(1,)) as pool:
        waiting = {label: pool.submit(function, *args, **named) for label, (args, named) in tasks.items()}
        found = {}
        for label, of in waiting.items():
            found[label] = of.result()
            print(f"  {label}: {function.__name__}", flush=True)                   # a label is a name, or the names of a run and of its events
        return found


def keeper(path: pathlib.Path, numbers: dict):
    """Writes ``numbers`` to ``path`` when called: after every measure, so that a later one that fails does not cost it."""
    def keep() -> None:
        path.write_text(as_json(numbers))
    return keep


def opened(out: pathlib.Path, runs_file: pathlib.Path) -> tuple:
    """What every analysis starts with: how it saves a figure, its run list, the folder of its runs and the look of every row."""
    torch.set_num_threads(1)
    asked = json.loads(runs_file.read_text())
    return saver(out), asked, runs_dir() / asked["folder"], {label: look(of) for label, of in asked["looks"].items()}


# =========================================================================== #
#  Why the hybrid is worse away from contact
# =========================================================================== #
def drawn(save, asked: dict, looks: dict, numbers: dict) -> None:
    """The figures of the numbers of `away-from-contact`."""
    save(plots.figure_phases(numbers["by_phase"], looks, asked["titles"]["phases"]), asked["written_as"]["phases"])
    for name, of_events in numbers["swapped"].items():
        save(plots.figure_swaps(of_events, looks, asked["titles"]["swaps"][name]), asked["written_as"]["swaps"][name])


def away_from_contact(out: pathlib.Path, runs_file: pathlib.Path) -> None:
    save, asked, where, looks = opened(out, runs_file)
    numbers = {"runs": asked}
    keep = keeper(out / "away_from_contact.json", numbers)
    events, hybrids = asked["events"], {label: asked["runs"][label] for label in asked["hybrids"]}

    def over_the_events(function, of_runs: dict[str, str], *more, **named) -> dict:
        """label -> name of a set of events -> what ``function`` gives of the run over those events."""
        found = side_by_side(function, {(label, name): ((where / run, which, *more), named) for label, run in of_runs.items() for name, which in events.items()},
                             asked["processes"])
        return {label: {name: found[label, name] for name in events} for label in of_runs}

    # ---- measure 1: the error of every run by phase of an event, and of the core of a hybrid alone
    numbers["by_phase"] = over_the_events(phases.error_by_phase, asked["runs"])
    numbers["by_phase"] |= over_the_events(phases.error_by_phase, {label: asked["runs"][of] for label, of in asked["cores"].items()}, core_alone=True)
    keep()
    # ---- measure 2: the force of every hybrid's network per support edge
    numbers["force"] = over_the_events(phases.force_by_edge, hybrids)
    keep()
    # ---- measure 3: every hybrid with the stored scalar in the place of its network's, by phase
    numbers["swapped"] = {name: {label: {} for label in hybrids} for name in events}
    for at in phases.WHERE:
        for label, of_events in over_the_events(phases.swapped, hybrids, at).items():
            for name, found in of_events.items():
                numbers["swapped"][name][label][at] = found
        keep()
    print("  away_from_contact.json")
    drawn(save, asked, looks, numbers)


def away_from_contact_figures(out: pathlib.Path, runs_file: pathlib.Path) -> None:
    save, asked, _, looks = opened(out, runs_file)
    drawn(save, asked, looks, read(out, "away_from_contact.json"))


def force_of_event(out: pathlib.Path, runs_file: pathlib.Path) -> None:
    save, asked, where, looks = opened(out, runs_file)
    shown = asked["shown"]
    found = phases.force_of_event(where / asked["runs"][shown["run"]], asked["events"][shown["events"]], shown["bridge"], shown["variant"], shown["record"])
    save(plots.figure_force_of_event(found, shown["title"], tuple(shown["stretch_s"]), looks[shown["run"]]), asked["written_as"]["force_of_event"])
    (out / "force_of_event.json").write_text(as_json({"shown": shown, "run": found["run"], "scalar": found["scalar"], "dt": found["dt"], "edges": found["edges"],
                                                      "steps": found["steps"]}))
    print("  force_of_event.json")


ANALYSES = {"away-from-contact": away_from_contact, "away-from-contact-figures": away_from_contact_figures, "force-of-event": force_of_event}

#: The one run list of the three analyses.
RUNS_FILE = "away_from_contact_runs.json"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("analysis", choices=list(ANALYSES))
    parser.add_argument("--runs", type=pathlib.Path, metavar="FILE", help=f"the runs to draw from (default: {RUNS_FILE} beside this script)")
    parser.add_argument("--to", type=pathlib.Path, default=RESULTS, metavar="FOLDER",
                        help="where the figures and the numbers are written (default: results)")
    args = parser.parse_args()
    out = args.to / "figures" / FOLDER
    out.mkdir(parents=True, exist_ok=True)
    plots.use_style()
    print(f"writing to {out}")
    ANALYSES[args.analysis](out, args.runs or pathlib.Path(__file__).with_name(RUNS_FILE))


if __name__ == "__main__":
    main()

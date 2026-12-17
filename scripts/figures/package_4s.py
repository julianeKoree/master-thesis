"""Figures and numbers of package 4s: trained runs scored on further versions, records and bridges, without training.

    python scripts/figures/package_4s.py {held-back,boundary-zone,hector-mine,bridges,symmetric-lens,symmetric-haunch,symmetric-events} [--runs FILE] [--to FOLDER]

All seven analyses write into ``results/figures/package-4s/``: the figures (10 inches at 160 dpi,
so 1600 px wide) and one file of numbers each (``held_back.json``, ``boundary_zone.json``,
``hector_mine.json``, ``bridges.json``, ``symmetric_lens.json``, ``symmetric_haunch.json``,
``symmetric_events.json``). Rerunning one regenerates what it wrote. None of them trains a model.
Each reads its run list, ``scripts/figures/<analysis>_runs.json`` (the name of the
analysis with underscores), or the file that ``--runs`` names. With ``--to`` it writes its figures
and numbers under another folder than ``results/``. The runs an analysis simulates (held-back, the
two symmetric ones) go into the data set of the runs it scores whatever ``--to`` says: they join
it, and its manifest gains them.

The script only calls the package and draws. The numbers are measured by the package and written
to the numbers file as the package gave them. Which runs, which events, which names and which
titles stand in the run list. The trained runs and the generated data set lie outside the
repository, by default in ``../vsgnn_runs/experiments/`` and in ``../vsgnn_data``.

**held-back** scores the stage-2 pair of package 3 on further versions of the 2-span that it holds
back too (`train.changes_to_hold_back`): it simulates the validation record on those that are not
in the data set yet (`generate.generate`, joining it), scores every event alone
(`stage2.by_event`), gives the damping pair of every event beside the true and the design pair
(`stage2.damping_pairs`) and, for the hybrid, where its rollout leaves the truth
(`stage2.where_it_leaves`).

**boundary-zone** gives the boundary zone of every stage-1 run of package 3b to the interior of
the bridge as built (`split.with_the_boundary_of`).

**hector-mine** scores the baseline black box of package 1 over the test events of the run that
held Hector Mine out (`train.scored_on_the_test_events_of`), beside what that run recorded of
them and what both recorded of their validation events.

**bridges** writes the checks of every bridge that has a definition as numbers
(`variants.card`) and draws them one below the other with their sensors. It reads no run.

**symmetric-lens** and **symmetric-haunch** (the symmetric 2-span with either top chord) simulate
the test set of the bridge (`train.changes_to_test_on`, `generate.generate`), say what came out
(`generate.summary`), hold its inputs against those of the bridges every run validated on
(`train.inputs_at_rest`, `train.damping_beyond_the_fit`), and score every run on it
(`train.scored_on_its_test_events`), on the 2-span under the same records
(`train.scored_on_the_test_events_of`), and the cores of the hybrids alone at both places
(`train.core_scored`). The runs are the two of package 2b and the six stage-1 runs of package 3b.

**symmetric-events** draws one event on each of the two bridges (`train.event_of`): OpenSees and
the rollout of two runs at an unmeasured joint and at a support node.

Runs are scored side by side, each in a process of its own on one thread. Measured alone on the machine
named in the README (48 GB), one process scoring six events of a black box peaks at 2.1 GB, and one scoring a hybrid over the 30
events of a bridge at 4.4 GB in 525 s, so the run list of a symmetric bridge asks for six at a
time; lower ``processes`` there on a machine with less memory.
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

from vsgnn import config, generate, geometry, paths, plots, sensors, split, stage2, table, train, variants  # noqa: E402

REPO = pathlib.Path(__file__).resolve().parents[2]
RESULTS = REPO / "results"


#: The one folder of figures the seven analyses write into.
FOLDER = "package-4s"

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
            print(f"  {label}: {function.__name__}", flush=True)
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
#  The stage-2 pair on further versions it holds back too
# =========================================================================== #
def held_back(out: pathlib.Path, runs_file: pathlib.Path) -> None:
    save, asked, where, looks = opened(out, runs_file)
    numbers = {"runs": asked, "generated": {}, "by_event": {}, "pairs": {}}
    keep = keeper(out / "held_back.json", numbers)
    changes = {label: train.changes_to_hold_back(where / run, asked["further_versions"]) for label, run in asked["runs"].items()}
    # ---- the validation record on the further versions, simulated where the data set does not have it yet
    for label, run in asked["runs"].items():
        numbers["generated"][label] = generate.generate(train.changed_config(where / run, changes[label]), train.other_events(where / run, changes[label]),
                                                        processes=asked["processes"], joins=True)
    keep()
    # ---- every event alone, the two runs side by side; then the pairs, and where the hybrid's rollout leaves the truth
    of_runs = {label: ((where / run,), {"changes": changes[label]}) for label, run in asked["runs"].items()}
    numbers["by_event"] = side_by_side(stage2.by_event, of_runs, asked["processes"])
    keep()
    save(plots.figure_versions(numbers["by_event"], looks, asked["titles"]["versions"]), "held_back_versions")
    numbers["pairs"] = side_by_side(stage2.damping_pairs, of_runs, asked["processes"])
    keep()
    leaves = asked["leaves"]
    numbers["leaves"] = stage2.where_it_leaves(where / asked["runs"][leaves["run"]], leaves["role"], leaves["limits_mm"], changes=changes[leaves["run"]])
    keep()
    print("  held_back.json")


# =========================================================================== #
#  The boundary zone of the networks there are, given to the interior
# =========================================================================== #
def boundary_zone(out: pathlib.Path, runs_file: pathlib.Path) -> None:
    save, asked, where, looks = opened(out, runs_file)
    numbers = {"runs": asked}
    numbers["with_the_boundary_of"] = side_by_side(split.with_the_boundary_of, {label: ((where / run,), {}) for label, run in asked["runs"].items()},
                                                   asked["processes"])
    (out / "boundary_zone.json").write_text(as_json(numbers))
    print("  boundary_zone.json")
    save(plots.figure_boundary_zone(numbers["with_the_boundary_of"], looks, asked["titles"]["boundary_zone"]), "boundary_zone")


# =========================================================================== #
#  The baseline on Hector Mine
# =========================================================================== #
def hector_mine(out: pathlib.Path, runs_file: pathlib.Path) -> None:
    save, asked, where, looks = opened(out, runs_file)
    held_out, baseline = asked["held_out"], asked["baseline"]
    numbers = {"runs": asked, "tested": {}, "validated": {}}
    (numbers["tested"][held_out["name"]],) = table.evaluations(where, [held_out["run"]], "test")
    numbers["tested"][baseline["name"]] = train.scored_on_the_test_events_of(where / baseline["run"], where / held_out["run"],
                                                                             record=asked["record"])["evaluation"]
    for of in (held_out, baseline):
        (numbers["validated"][of["name"]],) = table.evaluations(where, [of["run"]], "validation")
    numbers["rows"] = {of["name"]: table.row(where / of["run"]) for of in (held_out, baseline)}
    (out / "hector_mine.json").write_text(as_json(numbers))
    print("  hector_mine.json")
    save(plots.figure_contact_by_model(numbers["tested"], looks, asked["titles"]["by_contact"], groups=tuple(asked["groups"]), hollow=None), "hector_mine_by_contact")


# =========================================================================== #
#  The bridges, and the symmetric 2-span as a near-transfer test
# =========================================================================== #
def bridges(out: pathlib.Path, runs_file: pathlib.Path) -> None:
    save = saver(out)
    baseline = config.load(config.BASELINE)
    numbers = {"cards": {name: variants.card(config.with_overrides(baseline, {"data.geometry": name})) for name in geometry.every()}}
    (out / "bridges.json").write_text(as_json(numbers))
    print("  bridges.json")
    every = {name: geometry.get(name) for name in geometry.every()}
    save(plots.figure_sensors(every, {name: sensors.sensor_nodes(bridge, baseline.sensors) for name, bridge in every.items()}), "bridges")


def symmetric(out: pathlib.Path, runs_file: pathlib.Path) -> None:
    save, asked, where, looks = opened(out, runs_file)
    titles, tested, written = asked["titles"], asked["tested_on"], asked["written_as"]
    numbers = {"runs": asked, "generated": {}}
    keep = keeper(out / f"{written}.json", numbers)

    # ---- the test set of the bridge, simulated where the data set does not have it yet, and what came out
    changes = train.changes_to_test_on(tested["bridges"], tested["versions"], tested["records"])
    for label, run in asked["runs"].items():
        numbers["generated"][label] = generate.generate(train.changed_config(where / run, changes), train.other_events(where / run, changes),
                                                        processes=asked["processes"], joins=True)
    summed_up_under = where / asked["runs"][asked["summed_up_under"]]
    numbers["simulated"] = generate.summary(train.changed_config(summed_up_under, changes), specs=train.other_events(summed_up_under, changes))
    keep()

    # ---- before scoring: where its inputs lie against the bridges every run validated on, and its damping pair against the fit
    of_runs = {label: ((where / run,), {"changes": changes}) for label, run in asked["runs"].items()}
    numbers["inputs_at_rest"] = side_by_side(train.inputs_at_rest, of_runs, asked["processes"])
    numbers["damping_beyond_the_fit"] = side_by_side(train.damping_beyond_the_fit, of_runs, asked["processes"])
    keep()

    # ---- every run on the bridge, and on the 2-span under the same records; the cores of the hybrids alone; what the runs recorded
    known = where / asked["known_events_of"]
    numbers["on_the_bridge"] = side_by_side(train.scored_on_its_test_events, of_runs, asked["processes"])
    keep()
    numbers["on_a_bridge_it_knows"] = side_by_side(train.scored_on_the_test_events_of, {label: ((where / run, known), {}) for label, run in asked["runs"].items()},
                                                   asked["processes"])
    keep()
    numbers["core_alone"] = side_by_side(train.core_scored, {label: ((where / run,), {"changes": changes}) for label, run in asked["cores"].items()},
                                         asked["processes"])
    numbers["core_alone_on_a_bridge_it_knows"] = side_by_side(train.scored_on_the_test_events_of, {label: ((where / run, known), {"core_alone": True})
                                                                                                   for label, run in asked["cores"].items()}, asked["processes"])
    numbers["validated"] = {}
    for label, run in asked["runs"].items():
        (numbers["validated"][label],) = table.evaluations(where, [run], "validation")
    numbers["rows"] = {label: table.row(where / run) for label, run in asked["runs"].items()}
    keep()
    places = titles["places"]
    transfer = {}
    for label in asked["runs"]:
        transfer[label] = {places["known"]: numbers["on_a_bridge_it_knows"][label]["evaluation"], places["new"]: numbers["on_the_bridge"][label]["evaluation"]}
    for label in asked["cores"]:
        transfer[label] = {places["known"]: numbers["core_alone_on_a_bridge_it_knows"][label]["evaluation"], places["new"]: numbers["core_alone"][label]["evaluation"]}
    save(plots.figure_transfer(transfer, looks, titles["transfer"]), f"{written}_transfer")
    on_the_bridge = {label: of[places["new"]] for label, of in transfer.items()}
    save(plots.figure_contact_by_model(on_the_bridge, looks, titles["by_contact"], groups=tuple(asked["groups"]), hollow=None), f"{written}_by_contact")

    print(f"  {written}.json")


def symmetric_events(out: pathlib.Path, runs_file: pathlib.Path) -> None:
    """One event on each symmetric bridge: an unmeasured joint and a support node, OpenSees beside the rollout of two runs."""
    save, asked, where, _ = opened(out, runs_file)
    numbers = {"runs": asked, "histories": {}}
    for written, shown in asked["shown"].items():
        tested = shown["tested_on"]
        changes = train.changes_to_test_on(tested["bridges"], tested["versions"], tested["records"])
        drawn = {of_row["name"]: train.event_of(where / of_row["run"], shown["role"], shown["bridge"], shown["variant"], shown["record"], changes=changes)
                 for of_row in shown["rows"]}
        chosen_on = drawn[shown["chosen_on"]]
        joints = plots.joints_to_show(chosen_on, geometry.get(shown["bridge"]), with_sensor=False)
        stretch = plots.stretch_from_first_contact(chosen_on, shown["seconds"], before=shown["before_contact_s"])
        numbers["histories"][written] = {"unit": chosen_on.unit.run.file, "stretch_s": list(stretch), "joints": joints}
        save(plots.figure_histories(drawn, {name: joints for name in drawn}, {name: stretch for name in drawn}, shown["title"],
                                    rows={of_row["name"]: (of_row["name"], look(of_row).colour) for of_row in shown["rows"]}), f"{written}_histories")
    (out / "symmetric_events.json").write_text(as_json(numbers))
    print("  symmetric_events.json")


ANALYSES = {"held-back": held_back, "boundary-zone": boundary_zone, "hector-mine": hector_mine, "bridges": bridges,
              "symmetric-lens": symmetric, "symmetric-haunch": symmetric, "symmetric-events": symmetric_events}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("analysis", choices=list(ANALYSES))
    parser.add_argument("--runs", type=pathlib.Path, metavar="FILE",
                        help="the runs to draw from (default: <analysis>_runs.json beside this script, with underscores)")
    parser.add_argument("--to", type=pathlib.Path, default=RESULTS, metavar="FOLDER",
                        help="where the figures and the numbers are written (default: results)")
    args = parser.parse_args()
    out = args.to / "figures" / FOLDER
    out.mkdir(parents=True, exist_ok=True)
    plots.use_style()
    print(f"writing to {out}")
    runs_file = args.runs or pathlib.Path(__file__).with_name(f"{args.analysis.replace('-', '_')}_runs.json")
    ANALYSES[args.analysis](out, runs_file)


if __name__ == "__main__":
    main()

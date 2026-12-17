"""Figures and numbers of package 3b: the main comparison after its continuation, the diagnosis of the stage-2 hybrid and the oracle test of the split hybrid.

    python scripts/figures/package_3b.py {package-3b,stage-2,split-oracle} [--runs FILE] [--to FOLDER]

All three analyses write into ``results/figures/package-3b/``: the figures (10 inches at 160 dpi,
so 1600 px wide) and one file of numbers each (``numbers.json``, ``stage_2.json``,
``split_oracle.json``). Rerunning one regenerates what it wrote. None of them trains a model.
Each reads its run list, ``scripts/figures/<analysis>_runs.json`` (the name of the
analysis with underscores), or the file that ``--runs`` names. With ``--to`` it writes everything
under another folder than ``results/``.

The script only calls the package and draws. The numbers are measured by the package and written
to the numbers file as the package gave them. Which runs, which event, which names and which
titles stand in the run list. The trained runs and the generated data set lie outside the
repository, by default in ``../vsgnn_runs/experiments/`` and in ``../vsgnn_data``.

**package-3b** draws from the six runs of `experiments/packages/package_3b.yaml`, the six stage-1
runs of package 3 continued, from the six runs they went on from, and from the two runs of
package 2b. The second evaluation on San Fernando
(`python experiments/batch.py final experiments/packages/package_3b.yaml`) has to have run. The
analysis scores no trained network again: it reads what the runs and their evaluations left, and
rolls out only the core of the hybrid of package 2b anew (`train.core_scored`, which needs the
generated data set). It

- sets the main comparison after the continuation beside the one after six epochs: per set of
  events the mean of the three repetitions of each model per group of joints, with every
  repetition on it (`table.summed_up`, `plots.figure_comparison`), and writes the same for the
  steps during contact and elsewhere and what the repetitions lean on (`table.leaning_summed_up`);
- draws the validation rollout of every epoch of the six runs (`plots.figure_rollout_by_epoch`);
- writes what each continuation cost by itself (`table.continuation`) and draws how the list
  played out (`batch.schedule`);
- for the unseen bridge sets what the two runs of package 2b recorded of their test events
  on the 1-span during contact and elsewhere, and the hybrid's core alone over the same events
  (`train.core_scored`), beside a bridge that does not move (`plots.figure_contact_by_model`);
- copies `run.json`, `results.json` and `final.json` of the six runs, the results table and the
  logs of the list to the folder of records the run list names
  (``results/package_3b_2026-12-15/``; the logs are not kept in the repository).

**stage-2** makes the diagnosis of the stage-2 hybrid of package 3 through the package
(`vsgnn.stage2`): every run of the run list scored on each version of the bridge alone, the core
alone, the true bearing laws in the core, the floor of a step, what the stage-2 hybrid leans on
over the version it held back, where its rollout leaves the truth there, with its scalar at that step
(`stage2.where_it_leaves`) and its scalar against the stored one early in the event, and what its
network is given of that version at rest against the versions it validated on
(`train.inputs_at_rest`); it draws the displacement histories of the stage-2 hybrid and of its
core alone over the event on that version, from before its first contact, with a mark where a
joint is first further off than a limit; and it copies what the runs recorded of their training
epoch by epoch. It trains nothing and reads no test record.

**split-oracle** runs the oracle test of the split hybrid over the validation events of the config
its run list names (`split.oracle`) and draws the interior error against the boundary error
(`plots.figure_split_oracle`). It reads no trained run.
"""

from __future__ import annotations

import argparse
import json
import pathlib
import re
import shutil

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import torch  # noqa: E402

from vsgnn import batch, config, geometry, paths, plots, split, stage2, table, train  # noqa: E402

REPO = pathlib.Path(__file__).resolve().parents[2]
RESULTS = REPO / "results"


#: The one folder of figures the three analyses write into.
FOLDER = "package-3b"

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
#  Package 3b: the six stage-1 runs of package 3, continued, and the unseen bridge by contact
# =========================================================================== #
def package_3b(out: pathlib.Path, runs_file: pathlib.Path) -> None:
    save = saver(out)
    torch.set_num_threads(1)
    asked = json.loads(runs_file.read_text())
    where, titles = runs_dir() / asked["folder"], asked["titles"]
    of_list = batch.read(REPO / asked["list"])
    looks = {label: look(of) for label, of in asked["looks"].items()}
    # Of every run its row of the results table; what it recorded in full is copied to the folder of records, below.
    numbers = {"rows": {entry.name: table.row(where / entry.name) for entry in of_list.entries},
               "rows_before": {run: table.row(where / run) for runs in asked["before"].values() for run in runs}}

    # ---- the main comparison after the continuation beside the one after six epochs, per set of events
    numbers["comparison"] = {title: {label: table.summed_up(table.evaluations(where, runs, scored)) for label, runs in asked["comparison"].items()}
                             for scored, title in asked["events"].items()}
    numbers["leaning"] = {title: {label: table.leaning_summed_up(table.leanings(where, runs, scored)) for label, runs in asked["comparison"].items()}
                          for scored, title in asked["events"].items()}

    # ---- every epoch of the six runs, what each continuation cost by itself, and how the list played out
    by_epoch = {label: read(where / run, "results.json") for label, run in asked["by_epoch"].items()}
    numbers["continuation"] = {entry.name: table.continuation(where / entry.name) for entry in of_list.entries}
    played = batch.schedule(batch.log_of(of_list, where))
    numbers["schedule"] = [span._asdict() for span in played]

    # ---- the unseen bridge: during contact and elsewhere on the test bridge, beside a bridge that does not move
    unseen, tested = asked["unseen_bridge"], {}
    for label, run in unseen["runs"].items():
        (tested[label],) = table.evaluations(where, [run], "test")
    tested[unseen["core"]["name"]] = train.core_scored(where / unseen["core"]["run"])["evaluation"]
    numbers["unseen_bridge"] = tested

    # ---- the numbers first, then the figures: a figure that cannot be drawn does not cost what was read
    (out / "numbers.json").write_text(as_json(numbers))
    print("  numbers.json")
    save(plots.figure_comparison(numbers["comparison"], looks, titles["comparison"]), "comparison")
    save(plots.figure_rollout_by_epoch(by_epoch, looks, titles["by_epoch"], held_from=asked["held_from"]), "rollout_by_epoch")
    save(plots.figure_schedule(played, titles["schedule"]), "schedule")
    save(plots.figure_contact_by_model(tested, looks, titles["unseen_bridge"], groups=tuple(unseen["groups"]), hollow=None), "unseen_bridge_by_contact")

    # ---- the records of the runs, the table and the logs, small, for the repo
    kept = out.parents[1] / asked["records"]
    kept.mkdir(exist_ok=True)
    for entry in of_list.entries:
        for name in ("run.json", "results.json", table.FINAL):
            shutil.copyfile(where / entry.name / name, kept / f"{entry.name}.{name}")
    for written in (where / "results.csv", batch.log_of(of_list, where), batch.final_log_of(of_list, where)):
        shutil.copyfile(written, kept / written.name)
    print(f"  {kept.name}/")


# =========================================================================== #
#  The stage-2 hybrid, diagnosed
# =========================================================================== #
def stage_2(out: pathlib.Path, runs_file: pathlib.Path) -> None:
    save = saver(out)
    torch.set_num_threads(1)
    asked = json.loads(runs_file.read_text())
    where, shown, titles = runs_dir() / asked["folder"], asked["shown"], asked["titles"]
    bridge = geometry.get(shown["bridge"])
    numbers = {"runs": asked, "by_event": {}, "core_alone": {}, "true_laws": {}, "floor_of_a_step": {}, "training": {}}

    def keep() -> None:                                                             # after every measure: a later one that fails does not cost it
        (out / "stage_2.json").write_text(as_json(numbers))

    # ---- the stage-2 hybrid and its core alone over the event on the version it held back: where each rollout leaves the truth
    hybrid_run, events, marked = where / asked["hybrid"], {}, {}
    numbers["leaves"] = {of_row["name"]: stage2.where_it_leaves(hybrid_run, "held_back", asked["limits_mm"], core_alone=of_row["core_alone"])
                         for of_row in shown["rows"]}
    keep()
    for of_row in shown["rows"]:
        prepared, model = train.core_of(hybrid_run) if of_row["core_alone"] else train.restored(hybrid_run)
        (event,) = train.events(prepared, model, [train.unit_of(prepared, "held_back", shown["bridge"], shown["variant"], shown["record"])])
        (passed,) = stage2.leaves(event, [shown["marked_at_mm"]])
        if passed["time_s"] is not None:
            marked[of_row["name"]] = (passed["time_s"], titles["marked"])
        events[of_row["name"]] = event
    chosen_on = events[shown["chosen_on"]]
    joints = plots.joints_to_show(chosen_on, bridge, with_sensor=False)
    stretch = plots.stretch_from_first_contact(chosen_on, shown["seconds"], before=shown["before_contact_s"])
    numbers["histories"] = {"unit": chosen_on.unit.run.file, "stretch_s": list(stretch), "joints": joints, "marked": marked}
    keep()
    save(plots.figure_histories(events, {name: joints for name in events}, {name: stretch for name in events}, titles["histories"],
                                rows={of_row["name"]: (of_row["name"], look(of_row).colour) for of_row in shown["rows"]}, marked=marked), "stage2_variant4")
    # ---- what the network is given of the version held back, at rest, against the versions the run validated on
    numbers["inputs_at_rest"] = train.inputs_at_rest(hybrid_run, against="held_back")
    keep()
    # ---- one step at a time: with the network, and with the stored scalar in its place
    for label, run in asked["floor_of_a_step"].items():
        numbers["floor_of_a_step"][label] = stage2.floor_of_a_step(where / run)
        print(f"  {run}: the floor of a step", flush=True)
        keep()
    # ---- the true bearing laws in the core of a run's config
    for label, of in asked["true_laws"].items():
        numbers["true_laws"][label] = stage2.with_the_true_laws(where / of["run"], pair=of["pair"])
        print(f"  {of['run']}: the true laws in its core, the pair {of['pair']}", flush=True)
        keep()
    # ---- the core alone, and every run on each version of the bridge alone
    for label, run in asked["core_alone"].items():
        numbers["core_alone"][label] = stage2.by_event(where / run, core_alone=True)
        print(f"  {run}: its core alone, event by event", flush=True)
        keep()
    for label, run in asked["by_event"].items():
        numbers["by_event"][label] = stage2.by_event(where / run)
        print(f"  {run}: event by event", flush=True)
        keep()
    # ---- the stage-2 hybrid over the version it held back: what it leans on, and its scalar early in the event
    numbers["leaning_held_back"] = stage2.leaning_on(hybrid_run, "held_back")
    (numbers["leaning_validation"],) = table.leanings(where, [asked["hybrid"]], "validation")
    numbers["force"] = {role: stage2.force_over_the_first(hybrid_run, role, asked["force_over_the_first"]) for role in stage2.ROLES}
    keep()
    # ---- what the runs recorded of their training, epoch by epoch
    for label, run in asked["training"].items():
        numbers["training"][label] = read(where / run, "results.json")["history"]
    keep()
    print("  stage_2.json")


# =========================================================================== #
#  The split hybrid: the oracle test
# =========================================================================== #
def split_oracle(out: pathlib.Path, runs_file: pathlib.Path) -> None:
    save = saver(out)
    torch.set_num_threads(1)
    asked = json.loads(runs_file.read_text())
    found = split.oracle(config.load(REPO / asked["config"]))
    (out / "split_oracle.json").write_text(as_json({"config": asked["config"], **found}))
    print("  split_oracle.json")
    save(plots.figure_split_oracle(found, asked["titles"]["oracle"]), "split_oracle")


ANALYSES = {"package-3b": package_3b, "stage-2": stage_2, "split-oracle": split_oracle}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("analysis", choices=list(ANALYSES))
    parser.add_argument("--runs", type=pathlib.Path, metavar="FILE",
                        help="the runs to draw from (default: <analysis>_runs.json beside this script, with underscores)")
    parser.add_argument("--to", type=pathlib.Path, default=RESULTS, metavar="FOLDER",
                        help="where the figures, the numbers and the records of the runs are written (default: results)")
    args = parser.parse_args()
    out = args.to / "figures" / FOLDER
    out.mkdir(parents=True, exist_ok=True)
    plots.use_style()
    print(f"writing to {out}")
    runs_file = args.runs or pathlib.Path(__file__).with_name(f"{args.analysis.replace('-', '_')}_runs.json")
    ANALYSES[args.analysis](out, runs_file)


if __name__ == "__main__":
    main()

"""Figures and numbers of training package 2.

    python scripts/figures/package_2.py [--runs FILE] [--to FOLDER]

Writes ``results/figures/package-2/*.png`` (10 inches at 160 dpi, so 1600 px wide) and
``numbers.json``, the numbers of the analysis. Rerunning it regenerates all of them. With
``--runs`` it draws the runs of another run list, and with ``--to`` it writes everything under
another folder than ``results``.

The script only calls the package and draws. Whatever a figure shows is measured by the package;
which joint and which stretch of an event are shown is chosen by functions of `vsgnn.train` and
`vsgnn.plots`.

It reads the twelve runs of `experiments/packages/package_2.yaml` and the black box of
package 1, their baseline, which lie in the runs directory under ``../vsgnn_runs/experiments/``
(`run.json`, `results.json` and the checkpoints of each), the short stage-2 hybrid run that
checks the damping update over one event, in ``../vsgnn_runs/``, and the generated data set.
Which run is drawn where, and under which name, stands in the run list
``scripts/figures/package_2_runs.json``. The script

- draws one bar chart per series against the baseline (`plots.figure_series`);
- scores the runs of the sensor series and the baseline on both sensor sets
  (`train.scored_on_both_sensor_sets`) and draws them against the sensor count;
- rolls the unseen-earthquake run and the two unseen-bridge runs out over one test event each (`train.events`), for the
  displacement histories of an earthquake and of a bridge the models never trained on;
- draws the validation rollout of every epoch of the black box whose rate falls beside the
  black box of package 1;
- restores the stage-2 hybrid of the check of the damping update with the update and without it
  (`train.restored`), rolls each out over every validation event, draws the pair of its core over
  one of them and scores each over all of them;
- draws how the list played out from the log of its supervisor (`batch.schedule`), beside what
  the projection from the cost of package 1 gave
  (``results/package_1_2026-12-14/projection.json``);
- copies `run.json` and `results.json` of the twelve runs and of the run of the damping check, the
  results table and the log of the list to ``results/package_2_2026-12-14/`` (the log is not kept in
  the repository).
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

from vsgnn import batch, config, geometry, paths, plots, table, train  # noqa: E402

REPO = pathlib.Path(__file__).resolve().parents[2]
RESULTS = REPO / "results"
FOLDER = "package-2"            # the folder of this script below results/figures
DATE = "2026-12-14"


#: The seconds of an event that the displacement histories show, around its largest displacement (as in `first_black_box.py`).
SHOWN_S = 6.0

#: The colours of the runs of a series: the baseline first, in grey.
SERIES_COLOURS = (plots.QUIET, plots.BLUE, plots.ORANGE, plots.AQUA)


def runs_dir() -> pathlib.Path:
    return paths.runs_dir(config.load(config.BASELINE).storage.runs_dir)


def read(folder: pathlib.Path, name: str) -> dict:
    return json.loads((folder / name).read_text())


def as_json(numbers: dict) -> str:
    """``numbers`` as JSON, indented, with every list that holds no list or mapping on one line."""
    text = json.dumps(numbers, indent=1)
    return re.sub(r"\[\s+([^\[\]{}]*?)\s+\]", lambda found: "[" + " ".join(found.group(1).split()) + "]", text) + "\n"


# =========================================================================== #
#  Package 2
# =========================================================================== #
def summary(folder: pathlib.Path) -> dict:
    """What `numbers.json` holds of one training run: what the run recorded, and its row of the results table."""
    told, results = read(folder, "run.json"), read(folder, "results.json")
    found, history, tested = results["validation"], results["history"], results.get("test")
    return {"run": folder.name, "commit": told["commit"], "stage": told["stage"], "rung": told["config"]["model"]["rung"], "weights": told["weights"],
            "changes": table.changes(told["config"]), "optimiser": told["config"]["training"]["optimiser"], "state_noise_m": told["state_noise_m"],
            "normaliser": told["normaliser"], "windows": told["experiment"]["units_in_use"], "epochs": results["cost"]["epochs"], "best": results["best"],
            "stopped": results["stopped"], "history": [{key: epoch.get(key) for key in ("epoch", "lr", "validation", "ran_away", "seconds", "training_seconds")}
                                                       for epoch in history],
            "rollout": found["rollout"], "one_step": found["one_step"], "one_step_rms_mm": found["one_step_rms_mm"],
            "by_contact": found["by_contact"], "events": found["units"], "steps": found["steps"], "ran_away": found["ran_away"],
            "force": found.get("force"), "damping": found["damping"], "leaning": results.get("leaning"),
            "test": None if tested is None else {key: tested[key] for key in ("units", "steps", "rollout", "by_contact", "ran_away", "damping")},
            "cost": results["cost"], "row_of_the_table": table.row(folder)}


def a_test_event(folder: pathlib.Path, bridge: str, variant: int, record: str):
    """The run in ``folder`` restored and rolled out over one event of its test set: ``record`` as recorded on the
    variant ``variant`` of ``bridge``."""
    prepared, model = train.restored(folder)
    unit = train.unit_of(prepared, "test", bridge, variant, record)
    print(f"  {folder.name}: rolled out over {unit.run.file}", flush=True)
    return train.events(prepared, model, [unit])[0]


def make(out: pathlib.Path, runs_file: pathlib.Path) -> None:
    def save(fig, name):
        fig.savefig(out / f"{name}.png", dpi=160)
        plt.close(fig)
        print(f"  {name}.png", flush=True)

    torch.set_num_threads(1)
    asked = json.loads(runs_file.read_text())
    where = runs_dir() / asked["folder"]
    every = sorted({asked["baseline"], asked["falling_rate"], asked["unseen_earthquake"]["run"], *asked["unseen_structure"]["runs"].values(),
                    *(run for of_series in asked["series"].values() for run in of_series["runs"].values())})
    results = {run: read(where / run, "results.json") for run in every}
    recorded = {run: config.to_dict(config.from_record(read(where / run, "run.json")["config"])[0]) for run in every}
    shown_on, variant = asked["shown"]["bridge"], asked["shown"]["variant"]         # the bridge and the variant whose events are drawn
    bridge = geometry.get(shown_on)
    baseline_rate = config.load(config.BASELINE).training.optimiser.lr
    numbers = {"baseline": asked["baseline"], "runs": {run: summary(where / run) for run in every}}

    # ---- one bar chart per series, against the baseline
    for series, of_series in asked["series"].items():
        looks = {label: plots.Look(colour) for label, colour in zip(of_series["runs"], SERIES_COLOURS)}
        save(plots.figure_series({label: results[run]["validation"] for label, run in of_series["runs"].items()}, looks,
                                 f"Package 2, {of_series['title']}: validation rollout over whole events, the kept checkpoints"), f"series_{series}")

    # ---- the sensor series and the baseline on both sensor sets
    both, colours = {}, {}
    for (training, of_counts), colour in zip(asked["sensors_on_both_sets"].items(), (plots.BLUE, plots.AQUA), strict=True):
        colours[training] = colour
        for count, run in of_counts.items():
            both.setdefault(training, {})[int(count)] = train.scored_on_both_sensor_sets(where / run)
            print(f"  {run}: scored on both sensor sets", flush=True)
    save(plots.figure_sensor_series({training: {count: {draw: found["evaluation"] for draw, found in of_run.items()} for count, of_run in of_counts.items()}
                                     for training, of_counts in both.items()}, colours,
                                    "Package 2, the sensors: each run scored on both sensor sets (validation events)"), "sensors_on_both_sets")
    numbers["sensors_on_both_sets"] = {training: {str(count): {draw: {"sensors": found["sensors"], "changes": found["changes"],
                                                                      "rollout": found["evaluation"]["rollout"]} for draw, found in of_run.items()}
                                                  for count, of_run in of_counts.items()} for training, of_counts in both.items()}

    # ---- an earthquake and a bridge the models never trained on: displacement histories of one test event each
    shown = {}
    for name, of_test, runs in (("unseen_earthquake", asked["unseen_earthquake"], {"the black box": asked["unseen_earthquake"]["run"]}),
                                ("unseen_structure", asked["unseen_structure"], asked["unseen_structure"]["runs"])):
        events = {label: a_test_event(where / run, shown_on, variant, of_test["record"]) for label, run in runs.items()}
        first = next(iter(events.values()))
        joints, stretch = plots.joints_to_show(first, bridge, with_sensor=False), plots.strongest_stretch(first, SHOWN_S)
        rows = {label: (label[0].upper() + label[1:], plots.run_of_a_package(recorded[runs[label]], baseline_rate)[1].colour) for label in events}
        save(plots.figure_histories(events, {label: joints for label in events}, {label: stretch for label in events},
                                    f"{of_test['title']}: variant {variant} of the {plots.BRIDGE_TITLE[shown_on]}, {plots.RECORD_TITLE[of_test['record']]} as recorded", rows=rows), name)
        shown[name] = {"unit": first.unit.run.file, "stretch_s": list(stretch), "joints": {what: list(which) for what, which in joints.items()}}
    numbers["histories"] = shown

    # ---- the black box whose rate falls, beside the black box of package 1
    named = plots.runs_of_a_package({run: recorded[run] for run in (asked["baseline"], asked["falling_rate"])}, baseline_rate)
    save(plots.figure_rollout_by_epoch({label: results[run] for label, (run, _) in named.items()}, {label: look for label, (_, look) in named.items()},
                                       "Package 2: the black box with the falling rate of the hybrid, beside the black box of package 1"), "falling_rate")

    # ---- the damping update: the pair of the core of a stage-2 hybrid over one event, with the update and without it
    of_check = runs_dir() / asked["damping_over_an_event"]["run"]
    of_events, of_event, scored = {}, {}, {}
    for label, changes in asked["damping_over_an_event"]["versions"].items():
        prepared, model = train.restored(of_check, changes=changes)
        unit = train.unit_of(prepared, "val", shown_on, variant, asked["damping_over_an_event"]["record"])
        of_events[label] = train.events(prepared, model)                            # every validation event: the pair of each version
        of_event[label] = {event.unit: event for event in of_events[label]}[unit]
        scored[label] = train.scored_again(of_check, changes=changes)["evaluation"]
        print(f"  {of_check.name}, {label}: rolled out and scored over the validation events; shown is {unit.run.file}", flush=True)
    event = next(iter(of_event.values()))
    save(plots.figure_damping_pair(event.time, {label: one.core_pair for label, one in of_event.items()}, event.pair, event.given_pair,
                                   f"The damping pair of the stage-2 hybrid's core over one event (variant {variant} of the {plots.BRIDGE_TITLE[shown_on]}, "
                                   f"{plots.RECORD_TITLE[event.unit.run.record]} as recorded)"), "damping_pair")
    numbers["damping_over_an_event"] = {"the_run_as_it_recorded_itself": summary(of_check), "shown": event.unit.run.file,
                      "events": {label: {one.unit.run.file: {"actual_pair": one.pair.tolist(), "design_pair": one.given_pair.tolist(),
                                                             "estimates": {str(step): pair.tolist() for step, pair in one.estimates.items()}}
                                         for one in events} for label, events in of_events.items()},
                      "evaluation": {label: {key: found[key] for key in ("rollout", "damping", "ran_away", "units", "steps")} for label, found in scored.items()}}

    # ---- how the list played out, beside what the projection gave
    played = batch.schedule(where / f"{asked['list']}.log")
    projection = json.loads((REPO / asked["projection"]["file"]).read_text())[asked["list"]][asked["projection"]["size"]]
    projected = {batch.run_name(run["run"], asked["projection"]["repetition"]): run["ends_after_h"] for run in projection["runs"]}
    save(plots.figure_schedule(played, f"Package 2: its runs, {asked['at_once']} at a time, each from its start to its end", projected), "schedule")
    numbers["schedule"] = {"runs": [span._asdict() for span in played], "projected_end_h": projected, "projected_hours": projection["hours"]}

    (out / "numbers.json").write_text(as_json(numbers))
    print("  numbers.json")

    # ---- the records of the runs and the table, small, for the repo
    kept = out.parents[1] / f"package_2_{DATE}"
    kept.mkdir(exist_ok=True)
    for folder in [where / run for run in every if run != asked["baseline"]] + [of_check]:          # the baseline is among the records of package 1
        for name in ("run.json", "results.json"):
            shutil.copyfile(folder / name, kept / f"{folder.name}.{name}")
    written, _ = table.write(where)
    shutil.copyfile(written, kept / written.name)
    shutil.copyfile(where / f"{asked['list']}.log", kept / f"{asked['list']}.log")
    print(f"  {kept.name}/")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--runs", type=pathlib.Path, default=pathlib.Path(__file__).with_name("package_2_runs.json"), metavar="FILE",
                        help="the runs to draw from (default: package_2_runs.json beside this script)")
    parser.add_argument("--to", type=pathlib.Path, default=RESULTS, metavar="FOLDER",
                        help="where the figures, the numbers and the records of the runs are written (default: results)")
    args = parser.parse_args()
    out = args.to / "figures" / FOLDER
    out.mkdir(parents=True, exist_ok=True)
    plots.use_style()
    print(f"writing to {out}")
    make(out, args.runs)


if __name__ == "__main__":
    main()

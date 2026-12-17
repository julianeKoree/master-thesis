"""Figures and numbers of training package 3, of the diagnosis of the unseen bridge and of package 2b.

    python scripts/figures/package_3.py {package-3,unseen-bridge,package-2b} [--runs FILE] [--to FOLDER]

Writes ``results/figures/<analysis>/*.png`` (10 inches at 160 dpi, so 1600 px wide) and
``numbers.json``, the numbers of the analysis. Rerunning it regenerates all of them. With
``--runs`` it draws the runs of another run list, and with ``--to`` it writes everything under
another folder than ``results``.

The script only calls the package and draws. Every number is measured by the package and written
to ``numbers.json`` as the package gave it. Which runs, which event, which names and which titles
stand in the run list of the analysis.

**package-3** draws from the eight runs of `experiments/packages/package_3.yaml`, which lie in
the runs directory under ``../vsgnn_runs/experiments/`` (`run.json`, `results.json`,
`final.json` and the checkpoints of each), and from the generated data set. The final evaluation
of the list (`python experiments/batch.py final experiments/packages/package_3.yaml`) has to
have run. The script scores nothing on the test record: it reads what that evaluation left, and
for the displacement histories it rolls two runs out again over one of its events
(`train.restored_with_its_final_events`, which opens those events only for a run that has had
its final evaluation). Which run is drawn where stands in
``scripts/figures/package_3_runs.json``. The script

- draws the main comparison: per set of events the mean of the three repetitions of each model
  per group of joints, with every repetition on it (`table.summed_up`,
  `plots.figure_comparison`), and writes the same for the steps during contact and elsewhere,
  and what the repetitions lean on (`table.leaning_summed_up`);
- rolls one run of each model out over one event of the final evaluation (`train.events`);
- rolls the two stage-2 runs out over the event on the variant they held back and draws the
  pair each estimates, and the pair the hybrid's core runs on, against the true and the design
  pair (`plots.figure_damping_pair`);
- draws how the list played out (`batch.schedule`) beside the projection from the cost of
  package 1 (``results/package_1_2026-12-14/projection.json``, `batch.projected_ends`);
- copies `run.json`, `results.json` and `final.json` of every run, the results table and the log
  of the list to the folder of ``results/`` that the run list names (the log is not kept in the
  repository).

**unseen-bridge** makes the diagnosis of the two unseen-bridge runs of package 2 (`p2_unseen_structure_*`) through the
package: each checkpoint as the run recorded it and scored again with its two damping inputs held
within the range of its training set (`train.scored_held_in_range`), the hybrid's core alone
(`train.core_scored`), the black box of package 1 over the same events
(`train.scored_on_the_test_events_of`), the inputs of the test bridge against those of the
training bridge (`train.inputs_at_rest`, `train.damping_beyond_the_fit`), what the hybrid leans
on (`train.leaning_held_in_range`), how far the damping pair of the test bridge lies outside the fit with the change to the
config that the run list names (``remedy``), and the displacement histories of one event. It
trains nothing. The runs are named in ``scripts/figures/unseen_bridge_runs.json``.

**package-2b** draws the unseen-bridge test with two training bridges: the two runs of
`experiments/packages/package_2b.yaml`, trained on the 2-span and the 3-span and tested on the
1-span. It sets what each recorded of its 30 test events beside a bridge that does not move and
the hybrid's core alone (`train.core_scored`), compares the inputs of the test bridge with those of
the training bridges (`train.inputs_at_rest`, `train.damping_beyond_the_fit`), and draws the
displacement histories of one test event. `run.json` and `results.json` of the two runs and the
log of the list are copied to the folder of ``results/`` that the run list names (the log is not
kept in the repository). The runs are named in ``scripts/figures/package_2b_runs.json``.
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


#: The seconds of an event that the displacement histories show, around its largest displacement (as in `first_black_box.py`).
SHOWN_S = 6.0
#: Where the histories of the diagnosis begin: this long before the first contact of the event.
BEFORE_CONTACT_S = 1.5

def runs_dir() -> pathlib.Path:
    return paths.runs_dir(config.load(config.BASELINE).storage.runs_dir)


def read(folder: pathlib.Path, name: str) -> dict:
    return json.loads((folder / name).read_text())


def as_json(numbers: dict) -> str:
    """``numbers`` as JSON, indented, with every list that holds no list or mapping on one line."""
    text = json.dumps(numbers, indent=1, default=lambda values: values.tolist())            # an array of the package as a list
    return re.sub(r"\[\s+([^\[\]{}]*?)\s+\]", lambda found: "[" + " ".join(found.group(1).split()) + "]", text) + "\n"


# =========================================================================== #
#  Package 3
# =========================================================================== #
def saver(out: pathlib.Path):
    def save(fig, name):
        fig.savefig(out / f"{name}.png", dpi=160)
        plt.close(fig)
        print(f"  {name}.png", flush=True)
    return save


def look_of(prepared, baseline_rate: float) -> plots.Look:
    """How the run of ``prepared`` is drawn in every figure of an analysis."""
    _, look = plots.run_of_a_package(config.to_dict(prepared.cfg), baseline_rate)
    return look


def package_3(out: pathlib.Path, runs_file: pathlib.Path) -> None:
    save = saver(out)
    torch.set_num_threads(1)
    asked = json.loads(runs_file.read_text())
    where, shown, titles = runs_dir() / asked["folder"], asked["shown"], asked["titles"]
    of_list = batch.read(REPO / asked["list"])
    bridge = geometry.get(shown["bridge"])
    baseline_rate = config.load(config.BASELINE).training.optimiser.lr
    # Of every run its row of the results table; what it recorded in full is copied to the folder of records, below.
    numbers = {"rows": {entry.name: table.row(where / entry.name) for entry in of_list.entries}}

    # ---- the main comparison: the repetitions of each model summed up, per set of events
    numbers["comparison"] = {title: {label: table.summed_up(table.evaluations(where, runs, scored)) for label, runs in asked["comparison"].items()}
                             for scored, title in asked["events"].items()}
    numbers["leaning"] = {title: {label: table.leaning_summed_up(table.leanings(where, runs, scored)) for label, runs in asked["comparison"].items()}
                          for scored, title in asked["events"].items()}

    # ---- one event of the final evaluation by one run of each model
    events, looks = {}, {}
    for label, run in shown["runs"].items():
        prepared, model = train.restored_with_its_final_events(where / run)
        unit = train.unit_of(prepared, "test", shown["bridge"], shown["variant"], shown["final_record"])
        (events[label],) = train.events(prepared, model, [unit])
        looks[label] = look_of(prepared, baseline_rate)
        print(f"  {run}: rolled out over {unit.run.file}", flush=True)
    chosen_on = events[shown["chosen_on"]]
    joints, stretch = plots.joints_to_show(chosen_on, bridge, with_sensor=False), plots.strongest_stretch(chosen_on, SHOWN_S)
    numbers["histories"] = {"unit": chosen_on.unit.run.file, "runs": shown["runs"], "stretch_s": list(stretch), "joints": joints}

    # ---- the stage-2 pair: the pair each model estimates on the variant it held back
    stage_2 = asked["stage_2"]
    pairs, of_pairs, held_back, numbers["stage_2"] = {}, {}, {}, {}
    for label, of_model in stage_2["runs"].items():
        prepared, model = train.restored(where / of_model["run"])
        unit = train.unit_of(prepared, "held_back", shown["bridge"], stage_2["held_back"]["variant"], stage_2["held_back"]["record"])
        (held_back[label],) = train.events(prepared, model, [unit])
        event, look = held_back[label], look_of(prepared, baseline_rate)
        pairs[of_model["estimate"]], of_pairs[of_model["estimate"]] = event.estimated_pair, look._replace(line=":")
        if "core" in of_model:
            pairs[of_model["core"]], of_pairs[of_model["core"]] = event.core_pair, look._replace(line="-")
        # On Loma Prieta a run of the pair has five versions as its validation events and the one it held back apart: together, the six.
        on_the_six = table.together([*table.evaluations(where, [of_model["run"]], "validation"), *table.evaluations(where, [of_model["run"]], "held_back")])
        numbers["stage_2"][label] = {"run": of_model["run"], "unit": event.unit.run.file, "actual_pair": event.pair, "design_pair": event.given_pair,
                                     "estimates": event.estimates, "validation_and_held_back_together": on_the_six,
                                     "final": table.final_of(where / of_model["run"])}           # with the five versions and variant 4 apart
        print(f"  {of_model['run']}: rolled out over {unit.run.file}", flush=True)
    # ---- how the list played out, beside what the projection gave
    played = batch.schedule(batch.log_of(of_list, where))
    projection = read(REPO, asked["projection"]["file"])[of_list.name][asked["projection"]["size"]]
    projected = batch.projected_ends(of_list, projection["runs"])
    numbers["schedule"] = {"runs": [span._asdict() for span in played], "projected_end_h": projected, "projected_hours": projection["hours"]}

    # ---- the numbers first, then the figures: a figure that cannot be drawn does not cost what was measured
    (out / "numbers.json").write_text(as_json(numbers))
    print("  numbers.json")
    save(plots.figure_comparison(numbers["comparison"], looks, titles["comparison"]), "comparison")
    save(plots.figure_histories(events, {label: joints for label in events}, {label: stretch for label in events}, titles["histories"],
                                rows={label: (titles["rows"][label], looks[label].colour) for label in events}), "histories_final")
    of_the_bridge = held_back[stage_2["chosen_on"]]                                 # one event for both: its time, its true and its design pair
    save(plots.figure_damping_pair(of_the_bridge.time, pairs, of_the_bridge.pair, of_the_bridge.given_pair, titles["damping_pair"], looks=of_pairs,
                                   what=titles["damping_axis"]), "damping_pair_held_back")
    save(plots.figure_schedule(played, titles["schedule"], projected), "schedule")

    # ---- the records of the runs and the table, small, for the repo
    kept = out.parents[1] / asked["records"]
    kept.mkdir(exist_ok=True)
    for entry in of_list.entries:
        for name in ("run.json", "results.json", table.FINAL):
            shutil.copyfile(where / entry.name / name, kept / f"{entry.name}.{name}")
    for written in (where / "results.csv", batch.log_of(of_list, where), batch.final_log_of(of_list, where)):
        shutil.copyfile(written, kept / written.name)
    print(f"  {kept.name}/")


# =========================================================================== #
#  The unseen bridge
# =========================================================================== #
def unseen_bridge(out: pathlib.Path, runs_file: pathlib.Path) -> None:
    save = saver(out)
    torch.set_num_threads(1)
    asked = json.loads(runs_file.read_text())
    where, shown, titles = runs_dir() / asked["folder"], asked["shown"], asked["titles"]
    bridge = geometry.get(shown["bridge"])
    baseline_rate = config.load(config.BASELINE).training.optimiser.lr
    numbers = {"runs": asked["runs"], "as_recorded": {}, "held_in_range": {}, "held_in_range_on_the_record": {}, "inputs_at_rest": {}}
    scores, looks, events, colours = {}, {}, {}, {}                                 # by the name of a row, in the order the rows are drawn

    # ---- the two runs: as each recorded its test events, and with its damping inputs held in range
    for label, of_run in asked["runs"].items():
        run_dir = where / of_run["run"]
        prepared, model = train.restored(run_dir)
        look = look_of(prepared, baseline_rate)
        (numbers["as_recorded"][label],) = table.evaluations(where, [of_run["run"]], "test")
        numbers["held_in_range"][label] = train.scored_held_in_range(run_dir)
        numbers["held_in_range_on_the_record"][label] = train.scored_held_in_range(run_dir, record=shown["record"])
        numbers["inputs_at_rest"][label] = train.inputs_at_rest(run_dir)
        scores[of_run["as_scored"]], looks[of_run["as_scored"]] = numbers["as_recorded"][label], look._replace(filled=False)
        scores[of_run["held_in_range"]], looks[of_run["held_in_range"]] = numbers["held_in_range"][label]["evaluation"], look
        unit = train.unit_of(prepared, "test", shown["bridge"], shown["variant"], shown["record"])
        with train.held_in_range(model):
            (events[of_run["held_in_range"]],) = train.events(prepared, model, [unit])
        colours[of_run["held_in_range"]] = look.colour
        print(f"  {of_run['run']}: scored again with its damping inputs held in range", flush=True)

    # ---- the hybrid's core alone, and what the hybrid leans on
    core = asked["core"]
    numbers["core_alone"] = train.core_scored(where / core["run"])
    numbers["core_alone_on_the_record"] = train.core_scored(where / core["run"], record=shown["record"])
    scores[core["name"]], looks[core["name"]], colours[core["name"]] = numbers["core_alone"]["evaluation"], plots.Look(plots.MUTED), plots.MUTED
    prepared, alone = train.core_of(where / core["run"])
    unit = train.unit_of(prepared, "test", shown["bridge"], shown["variant"], shown["record"])
    (events[core["name"]],) = train.events(prepared, alone, [unit])
    numbers["leaning_held_in_range"] = train.leaning_held_in_range(where / asked["leaning_of"], record=shown["record"])
    print(f"  {core['run']}: its core alone, and what it leans on", flush=True)

    # ---- the control: a black box trained on the test bridge, over the same events
    control = asked["control"]
    numbers["control"] = train.scored_on_the_test_events_of(where / control["run"], where / control["events_of"])
    numbers["control_on_the_record"] = train.scored_on_the_test_events_of(where / control["run"], where / control["events_of"], record=shown["record"])
    scores[control["name"]], looks[control["name"]] = numbers["control"]["evaluation"], plots.Look(plots.QUIET)
    print(f"  {control['run']}: scored over the same events", flush=True)

    # ---- how far outside the fit the damping pair of the test bridge lies: as the runs were trained, and with the change of config that the run list names (`remedy`)
    numbers["damping_beyond_the_fit"] = train.damping_beyond_the_fit(where / asked["fit_of"])
    numbers["remedy"] = {"changes": asked["remedy"], **train.damping_beyond_the_fit(where / asked["fit_of"], changes=asked["remedy"])}

    # The numbers first, then the figures: a figure that cannot be drawn does not cost what was measured.
    (out / "numbers.json").write_text(as_json(numbers))
    chosen_on = events[shown["chosen_on"]]
    joints = plots.joints_to_show(chosen_on, bridge, with_sensor=False)
    stretch = plots.stretch_from_first_contact(chosen_on, SHOWN_S, before=BEFORE_CONTACT_S)
    numbers["histories"] = {"unit": chosen_on.unit.run.file, "stretch_s": list(stretch), "joints": joints}
    (out / "numbers.json").write_text(as_json(numbers))
    print("  numbers.json")
    save(plots.figure_rollouts_on_a_log_axis(scores, looks, shown["group"], titles["rollouts"]), "rollouts")
    save(plots.figure_histories(events, {name: joints for name in events}, {name: stretch for name in events}, titles["histories"],
                                rows={name: (titles["rows"][name], colours[name]) for name in events}), "histories")


# =========================================================================== #
#  Package 2b: the unseen bridge again
# =========================================================================== #
def package_2b(out: pathlib.Path, runs_file: pathlib.Path) -> None:
    save = saver(out)
    torch.set_num_threads(1)
    asked = json.loads(runs_file.read_text())
    where, shown, titles = runs_dir() / asked["folder"], asked["shown"], asked["titles"]
    of_list = batch.read(REPO / asked["list"])
    bridge = geometry.get(shown["bridge"])
    baseline_rate = config.load(config.BASELINE).training.optimiser.lr
    numbers = {"rows": {entry.name: table.row(where / entry.name) for entry in of_list.entries}, "tested": {}, "validated": {}, "leaning": {},
               "inputs_at_rest": {}}
    scores, looks, events, colours = {}, {}, {}, {}                                 # by the name of a row, in the order the rows are drawn

    # ---- the two runs: what each recorded of its test events on the bridge it did not train on, and one of those events
    for label, of_run in asked["runs"].items():
        run_dir = where / of_run["run"]
        prepared, model = train.restored(run_dir)
        look = look_of(prepared, baseline_rate)
        (numbers["tested"][label],) = table.evaluations(where, [of_run["run"]], "test")
        (numbers["validated"][label],) = table.evaluations(where, [of_run["run"]], "validation")
        (numbers["leaning"][label],) = table.leanings(where, [of_run["run"]], "validation")
        numbers["inputs_at_rest"][label] = train.inputs_at_rest(run_dir)
        scores[of_run["name"]], looks[of_run["name"]], colours[of_run["name"]] = numbers["tested"][label], look, look.colour
        unit = train.unit_of(prepared, "test", shown["bridge"], shown["variant"], shown["record"])
        (events[of_run["name"]],) = train.events(prepared, model, [unit])
        print(f"  {of_run['run']}: rolled out over {unit.run.file}", flush=True)

    # ---- the hybrid's core alone on the test bridge
    core = asked["core"]
    numbers["core_alone"] = train.core_scored(where / core["run"])
    scores[core["name"]], looks[core["name"]], colours[core["name"]] = numbers["core_alone"]["evaluation"], plots.Look(plots.MUTED), plots.MUTED
    prepared, alone = train.core_of(where / core["run"])
    unit = train.unit_of(prepared, "test", shown["bridge"], shown["variant"], shown["record"])
    (events[core["name"]],) = train.events(prepared, alone, [unit])
    print(f"  {core['run']}: its core alone", flush=True)

    # ---- how far outside the fit the damping pair of the test bridge lies, and how the two runs played out
    numbers["damping_beyond_the_fit"] = train.damping_beyond_the_fit(where / asked["fit_of"])
    numbers["schedule"] = [span._asdict() for span in batch.schedule(batch.log_of(of_list, where))]

    # The numbers first, then the figures: a figure that cannot be drawn does not cost what was measured.
    (out / "numbers.json").write_text(as_json(numbers))
    chosen_on = events[shown["chosen_on"]]
    joints, stretch = plots.joints_to_show(chosen_on, bridge, with_sensor=False), plots.strongest_stretch(chosen_on, SHOWN_S)
    numbers["histories"] = {"unit": chosen_on.unit.run.file, "stretch_s": list(stretch), "joints": joints}
    (out / "numbers.json").write_text(as_json(numbers))
    print("  numbers.json")
    save(plots.figure_rollouts_on_a_log_axis(scores, looks, shown["group"], titles["rollouts"]), "rollouts")
    save(plots.figure_histories(events, {name: joints for name in events}, {name: stretch for name in events}, titles["histories"],
                                rows={name: (titles["rows"][name], colours[name]) for name in events}), "histories")

    # ---- the records of the runs and the log of the list, small, for the repo
    kept = out.parents[1] / asked["records"]
    kept.mkdir(exist_ok=True)
    for entry in of_list.entries:
        for name in ("run.json", "results.json"):
            shutil.copyfile(where / entry.name / name, kept / f"{entry.name}.{name}")
    shutil.copyfile(batch.log_of(of_list, where), kept / batch.log_of(of_list, where).name)
    print(f"  {kept.name}/")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("analysis", choices=["package-3", "unseen-bridge", "package-2b"])
    parser.add_argument("--runs", type=pathlib.Path, metavar="FILE",
                        help="the runs to draw from (default: <analysis>_runs.json beside this script, with underscores)")
    parser.add_argument("--to", type=pathlib.Path, default=RESULTS, metavar="FOLDER",
                        help="where the figures, the numbers and the records of the runs are written (default: results)")
    args = parser.parse_args()
    out = args.to / "figures" / args.analysis
    out.mkdir(parents=True, exist_ok=True)
    plots.use_style()
    print(f"writing to {out}")
    runs_file = args.runs or pathlib.Path(__file__).with_name(f"{args.analysis.replace('-', '_')}_runs.json")
    {"package-3": package_3, "unseen-bridge": unseen_bridge, "package-2b": package_2b}[args.analysis](out, runs_file)


if __name__ == "__main__":
    main()

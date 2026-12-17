"""Figures and numbers of training package 1.

    python scripts/figures/package_1.py [--runs FILE] [--to FOLDER]

Writes ``results/figures/package-1/*.png`` (10 inches at 160 dpi, so 1600 px wide) and
``numbers.json``, the numbers of the analysis. Rerunning it regenerates all of them. With
``--runs`` it draws the runs of another run list, and with ``--to`` it writes everything under
another folder than ``results``.

The script only calls the package and draws. Whatever a figure shows is measured by the package;
which joint and which stretch of an event are shown is chosen by functions of `vsgnn.verify` and
`vsgnn.plots`.

It reads the four runs of `experiments/packages/package_1.yaml`, which lie in the runs directory
under ``../vsgnn_runs/experiments/`` (`run.json`, `results.json` and the checkpoints of each),
the first black box in ``../vsgnn_runs/``, and the generated data set (232 GB, in
``../vsgnn_data/``). Which runs those are stands in the run list
``scripts/figures/package_1_runs.json``; what each of them is (the model, its learning rate) is
read from its `run.json`. The script

- rolls the black box and one hybrid out over one validation event (`train.events`), for the hop
  and for the displacement histories. The hybrid is the one the run list names
  (``shown_hybrid``): the script does not pick one by a score;
- evaluates the hybrid's physics core without a network over the validation events
  (`hybrid.core_alone`, `train.evaluate`), the reference beside a bridge that does not move;
- copies `run.json` and `results.json` of every run, and the results table of the package, to
  ``results/package_1_2026-12-14/``.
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

from vsgnn import config, geometry, paths, plots, table, train, verify  # noqa: E402
from vsgnn.models import hybrid  # noqa: E402

REPO = pathlib.Path(__file__).resolve().parents[2]
RESULTS = REPO / "results"
FOLDER = "package-1"            # the folder of this script below results/figures
DATE = "2026-12-14"


#: The variant whose event is drawn: every joint and bar of it has its own mass and EA.
VARIANT = 1

#: The seconds of an event that the figure of a hop shows, before and after the largest lift (as in `oracle.py`).
HOP_BEFORE_S, HOP_AFTER_S = 1.2, 1.8

#: The seconds of an event that the displacement histories show, around its largest displacement (as in `first_black_box.py`).
SHOWN_S = 6.0

#: The hybrid's physics core without a network (`hybrid.core_alone`): what a trained hybrid is read against.
CORE_ALONE = "the linear core alone"


def runs_dir() -> pathlib.Path:
    return paths.runs_dir(config.load(config.BASELINE).storage.runs_dir)


def read(folder: pathlib.Path, name: str) -> dict:
    return json.loads((folder / name).read_text())


def as_json(numbers: dict) -> str:
    """``numbers`` as JSON, indented, with every list that holds no list or mapping on one line."""
    text = json.dumps(numbers, indent=1)
    return re.sub(r"\[\s+([^\[\]{}]*?)\s+\]", lambda found: "[" + " ".join(found.group(1).split()) + "]", text) + "\n"


# =========================================================================== #
#  Package 1
# =========================================================================== #
def summary(folder: pathlib.Path) -> dict:
    """What `numbers.json` holds of one training run."""
    told, results = read(folder, "run.json"), read(folder, "results.json")
    found, history = results["validation"], results["history"]
    curve = [epoch["validation"]["unmeasured"]["nmse"] for epoch in history]
    return {"run": folder.name, "commit": told["commit"], "stage": told["stage"], "rung": told["config"]["model"]["rung"], "weights": told["weights"],
            "optimiser": told["config"]["training"]["optimiser"], "state_noise_mm": 1e3 * told["state_noise_m"],
            "loss_weights": told["config"]["training"]["loss_weights"], "repetition": told["repetition"],
            "windows": told["experiment"]["units_in_use"], "epochs": len(history), "best": results["best"], "stopped": results["stopped"],
            "lr": [epoch["lr"] for epoch in history], "train": [epoch["train"] for epoch in history],
            "validation_loss": [epoch.get("validation_loss") for epoch in history],
            "validation": [epoch["validation"] for epoch in history], "ran_away_per_epoch": [epoch.get("ran_away") for epoch in history],
            "validation_nmse_unmeasured": curve, "worst_over_best_after_epoch_3": table.settled(curve),
            "largest_jump_after_epoch_3": table.largest_jump(curve),
            "rollout": found["rollout"], "one_step": found["one_step"], "one_step_rms_mm": found["one_step_rms_mm"],
            "by_contact": found["by_contact"], "by_horizon": found["by_horizon"], "events": found["units"], "steps": found["steps"],
            # Not every run has these: which rollouts ran away, the force, the damping, the leaning (the first black box has only the damping).
            "ran_away": found.get("ran_away"), "force": found.get("force"), "damping": found.get("damping"), "leaning": results.get("leaning"),
            "cost": results["cost"], "training_seconds": [epoch["training_seconds"] for epoch in history]}


def make(out: pathlib.Path, runs_file: pathlib.Path) -> None:
    def save(fig, name):
        fig.savefig(out / f"{name}.png", dpi=160)
        plt.close(fig)
        print(f"  {name}.png", flush=True)

    torch.set_num_threads(1)
    asked = json.loads(runs_file.read_text())
    where = runs_dir() / asked["folder"]

    # ---- the runs of the package by what they are, and the first black box beside them
    recorded = {run: config.to_dict(config.from_record(read(where / run, "run.json")["config"])[0]) for run in asked["runs"]}
    named = plots.runs_of_a_package(recorded, config.load(config.BASELINE).training.optimiser.lr)
    folders, looks = {label: where / run for label, (run, _) in named.items()}, {label: look for label, (_, look) in named.items()}
    black_box = plots.BLACK_BOX
    first_black_box = f"the first black box ({read(runs_dir() / asked['first_black_box'], 'run.json')['experiment']['units_in_use']} windows)"
    looks |= {first_black_box: plots.Look(plots.AQUA, plots.DASHED, False), CORE_ALONE: plots.Look(plots.MUTED)}
    results = {label: read(folder, "results.json") for label, folder in folders.items()}
    told = read(folders[black_box], "run.json")
    sets = told["config"]["experiment"]

    def listed(names, titles) -> str:
        return " and ".join(titles[name] for name in names)

    size = (f"{told['experiment']['units_in_use']} training windows of the {listed(sets['train']['bridges'], plots.BRIDGE_TITLE)}, "
            f"{len(results[black_box]['history'])} epochs, stage {told['stage']['number']}")
    as_what = "as recorded" if sets["val"]["kinds"] == ["recorded"] else " and ".join(sets["val"]["kinds"])
    events_said = (f"{listed(sets['val']['records'], plots.RECORD_TITLE)} {as_what}, {results[black_box]['validation']['units']} versions of the "
                   f"{listed(sets['val']['bridges'], plots.BRIDGE_TITLE)}")
    on = results[black_box]["best"]["on"]

    # ---- the validation rollout of every epoch, on one plot
    earlier = read(runs_dir() / asked["first_black_box"], "results.json")
    save(plots.figure_rollout_by_epoch({**results, first_black_box: earlier}, looks, "Package 1: the validation rollout of every epoch"),
         "rollout_by_epoch")

    # ---- which hybrid is shown: the one the file names
    evaluations = {label: of["validation"] for label, of in results.items()}
    if asked["shown_hybrid"] is None:
        raise SystemExit(f"{runs_file}: shown_hybrid names the hybrid whose rollout is drawn; it is not set")
    shown = {folder.name: label for label, folder in folders.items()}[asked["shown_hybrid"]]
    print(f"  the hybrid that is shown: {shown}", flush=True)

    # ---- one validation event by the black box and that hybrid, and the core without a network
    events, prepared_of = {}, {}
    for label in (shown, black_box):
        prepared, model = train.restored(folders[label])
        unit = next(unit for unit in prepared.data.val if unit.run.geometry == "2span" and unit.run.seed == VARIANT)
        events[label], prepared_of[label] = train.events(prepared, model, [unit])[0], prepared
        print(f"  {label}: rolled out over {unit.run.file}", flush=True)
    prepared = prepared_of[shown]
    core_alone = train.evaluate(hybrid.core_alone(prepared.cfg, prepared.features), train.sets_of(prepared, prepared.data.val))
    print("  the core alone: evaluated", flush=True)

    # ---- the RMSE per group of joints, against a bridge that does not move and the core alone
    save(plots.figure_scores({**evaluations, CORE_ALONE: core_alone}, looks, f"Package 1: validation rollout over whole events ({events_said})"), "scores")

    # ---- displacement histories and the hop of the light abutment
    bridge = geometry.get("2span")
    true_event = events[black_box]
    dt = prepared.cfg.time.model_dt
    joint, lift_mm, at_s = verify.highest_lift(1e-3 * true_event.true, [support.node for support in bridge.supports], dt)
    window = (at_s - HOP_BEFORE_S, at_s + HOP_AFTER_S)
    shaken_by = f"{plots.RECORD_TITLE[true_event.unit.run.record]} {'as recorded' if true_event.unit.run.kind == 'recorded' else true_event.unit.run.kind}"
    save(plots.figure_hop_of_models(true_event.time, true_event.true[:, joint, 1], {"": {label: events[label].predicted[:, joint, 1] for label in events}},
                                    looks, window, f"One hop: joint {joint} of the 2-span (variant {VARIANT}), {shaken_by}, by the rollouts of two models"),
         "hop")
    joints = plots.joints_to_show(true_event, bridge, with_sensor=False)
    stretch = plots.strongest_stretch(true_event, SHOWN_S)
    two = {"hybrid": events[shown], "black box": events[black_box]}
    save(plots.figure_histories(two, {key: joints for key in two}, {key: stretch for key in two},
                                f"Variant {VARIANT} of the 2-span, {shaken_by}: the rollouts of two models",
                                rows={"hybrid": (shown[0].upper() + shown[1:], looks[shown].colour), "black box": ("The black box", looks[black_box].colour)}),
         "histories")

    # ---- the cost
    save(plots.figure_cost_of_runs({label: of["cost"] for label, of in results.items()}, looks,
                                   f"Package 1: what a run cost, {len(folders)} side by side on one core each"), "cost")

    # ---- the numbers
    numbers = {
        "size": size, "events": events_said, "selected_on": on, "shown_hybrid": shown,
        "runs": {label: summary(folder) for label, folder in folders.items()},
        "first_black_box": {"label": first_black_box, **summary(runs_dir() / asked["first_black_box"])},
        "linear_core_alone": {key: core_alone[key] for key in ("rollout", "by_contact", "by_horizon", "ran_away", "units", "steps")},
        "hop": {"unit": true_event.unit.run.file, "joint": joint, "lift_mm": lift_mm, "at_s": at_s, "window_s": list(window),
                "largest_lift_mm": {label: verify.largest_lift(1e-3 * event.predicted, joint, dt)[0] for label, event in events.items()}},
        "histories": {"stretch_s": list(stretch), "joints": {what: list(which) for what, which in joints.items()}},
    }
    (out / "numbers.json").write_text(as_json(numbers))
    print("  numbers.json")

    # ---- the records of the runs and the table of the package, small, for the repo
    kept = out.parents[1] / f"package_1_{DATE}"
    kept.mkdir(exist_ok=True)
    for folder in folders.values():
        for name in ("run.json", "results.json"):
            shutil.copyfile(folder / name, kept / f"{folder.name}.{name}")
    written, _ = table.write(where)
    shutil.copyfile(written, kept / written.name)
    print(f"  {kept.name}/")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--runs", type=pathlib.Path, default=pathlib.Path(__file__).with_name("package_1_runs.json"), metavar="FILE",
                        help="the runs to draw from (default: package_1_runs.json beside this script)")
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

"""Figures and numbers of the first trainings of the hybrid, beside the first black box.

    python scripts/figures/first_hybrids.py [--runs FILE] [--to FOLDER]

Writes ``results/figures/first-hybrids/*.png`` (10 inches at 160 dpi, so 1600 px wide) and
``numbers.json``, the numbers of the analysis. Rerunning it regenerates all of them. With
``--runs`` it draws the runs of another run list, and with ``--to`` it writes everything under
another folder than ``results``.

The script only calls the package and draws. Whatever a figure shows is measured by the package;
which joint and which stretch of an event are shown is chosen by functions of `vsgnn.verify` and
`vsgnn.plots`.

It reads the training runs in the runs directory ``../vsgnn_runs/`` (`run.json`, `results.json`
and the best checkpoint of each), the generated data set (232 GB, in ``../vsgnn_data/``), and
``results/figures/first-black-box/numbers.json`` for what the first black box reached on each
bridge. Which runs those are stands in the run list ``scripts/figures/first_hybrids_runs.json``;
what each of them is (the scalar of the hybrid, its state noise, the weight of the force term,
its repetition) is read from its `run.json`. The script

- runs the check of the model path on the validation events of each bridge
  (`verify.model_path_check`: the true laws through the hybrid's model path, beside the oracle),
  about ten minutes;
- rolls the models out over one validation event (`train.events`), for the hop and for the
  displacement histories;
- evaluates the hybrid's physics core without a network over the validation events
  (`hybrid.core_alone`, `train.evaluate`), the reference beside a bridge that does not move;
- measures what the first black box leans on (`train.leaning`). The hybrid runs recorded their
  own, and that record is taken as it is. A run without that record is measured here too;
- copies `run.json` and `results.json` of every hybrid run to ``results/hybrid_2026-12-14/``.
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

from vsgnn import config, geometry, paths, plots, train, verify  # noqa: E402
from vsgnn.models import hybrid  # noqa: E402

REPO = pathlib.Path(__file__).resolve().parents[2]
RESULTS = REPO / "results"
FOLDER = "first-hybrids"            # the folder of this script below results/figures
DATE = "2026-12-14"

NAMES = ["1span", "2span", "3span"]


#: The variant whose event is drawn: every joint and bar of it has its own mass and EA.
VARIANT = 1

#: The seconds of an event that the figure of a hop shows, before and after the largest lift (as in `oracle.py`).
HOP_BEFORE_S, HOP_AFTER_S = 1.2, 1.8

#: The seconds of an event that the displacement histories show, around its largest displacement (as in `first_black_box.py`).
SHOWN_S = 6.0

#: The four first trainings of the hybrid by (its scalar, trained with the state noise), as the figures name them.
HYBRIDS = {("difference", True): "difference, with noise", ("difference", False): "difference, no noise",
           ("real", True): "real, with noise", ("real", False): "real, no noise"}
BLACK_BOX = "the black box"

#: The hybrid's physics core without a network (`hybrid.core_alone`): what a trained hybrid is read against.
CORE_ALONE = "the linear core alone"

#: The smallest error the figure of the check of the model path draws [mm].
MODEL_PATH_FLOOR_MM = 1.0e-6


def runs_dir() -> pathlib.Path:
    return paths.runs_dir(config.load(config.BASELINE).storage.runs_dir)


def read(run: str, name: str) -> dict:
    return json.loads((runs_dir() / run / name).read_text())


# =========================================================================== #
#  The first trainings of the hybrid
# =========================================================================== #
#: What a row of the table of the check of the model path in `numbers.json` holds, in order.
COLUMNS = ["scalar", "loop", "versions on which the loop was stopped", "relative L2 distance: median", "worst",
           "RMSE of the unmeasured joints [mm]: median", "worst", "NMSE of the unmeasured joints: median", "worst",
           "RMSE of the unmeasured joints over all versions together [mm]"]


def table(check: dict) -> list[list]:
    """One check of the model path as rows of :data:`COLUMNS`, from `verify.oracle_summary`."""
    def pair(found: dict | None) -> list:
        return [None, None] if found is None else [float(f"{found['median']:.4g}"), float(f"{found['worst']:.4g}")]

    return [[row["forces"], row["coupling"], row["stopped"], *pair(row["disp"]),
             *pair(None if row["rmse_mm"] is None else row["rmse_mm"]["unmeasured"]), *pair(None if row["nmse"] is None else row["nmse"]["unmeasured"]),
             None if row["rmse_pooled_mm"] is None else float(f"{row['rmse_pooled_mm']['unmeasured']:.4g}")] for row in verify.oracle_summary(check)]


def as_json(numbers: dict) -> str:
    """``numbers`` as JSON, indented, with every list that holds no list or mapping on one line."""
    text = json.dumps(numbers, indent=1)
    return re.sub(r"\[\s+([^\[\]{}]*?)\s+\]", lambda found: "[" + " ".join(found.group(1).split()) + "]", text) + "\n"


def what_it_is(run: str) -> dict:
    """What a run of the hybrid is, from its `run.json`: its scalar, whether it trained with the
    state noise, the weight of the force term and its repetition."""
    told = read(run, "run.json")
    return {"scalar": told["config"]["model"]["hybrid"]["support_force"], "noise": told["state_noise_m"] > 0.0,
            "weight": told["config"]["training"]["loss_weights"]["force"], "repetition": told["repetition"]}


def summary(run: str, leaning: dict | None = None) -> dict:
    """What `numbers.json` holds of one training run."""
    told, results = read(run, "run.json"), read(run, "results.json")
    found = results["validation"]
    leaning = results.get("leaning", leaning)
    return {"run": run, "commit": told["commit"], "stage": told["stage"], "rung": told["config"]["model"]["rung"], "weights": told["weights"],
            "fields_the_record_lacks": config.from_record(told["config"])[1],
            "scalar": told["config"]["model"]["hybrid"]["support_force"] if told["config"]["model"]["rung"] == "full_physics" else None,
            "state_noise_mm": 1e3 * told["state_noise_m"], "loss_weights": told["config"]["training"]["loss_weights"],
            "repetition": told["repetition"], "windows": told["experiment"]["units_in_use"], "epochs": len(results["history"]),
            "best": results["best"], "stopped": results["stopped"], "first_batch": results["first_batch"],
            "train": [epoch["train"] for epoch in results["history"]],
            "validation_loss": [epoch.get("validation_loss") for epoch in results["history"]],
            "validation_nmse": [epoch.get("selected") for epoch in results["history"]],
            "ran_away_per_epoch": [epoch.get("ran_away") for epoch in results["history"]],
            "rollout": found["rollout"], "one_step": found["one_step"], "one_step_rms_mm": found["one_step_rms_mm"],
            "by_contact": found["by_contact"], "by_horizon": found["by_horizon"], "events": found["units"], "steps": found["steps"],
            "ran_away": found.get("ran_away"), "leaning": leaning, "cost": results["cost"]}


def make(out: pathlib.Path, runs_file: pathlib.Path) -> None:
    def save(fig, name):
        fig.savefig(out / f"{name}.png", dpi=160)
        plt.close(fig)
        print(f"  {name}.png", flush=True)

    torch.set_num_threads(1)
    runs = json.loads(runs_file.read_text())
    black_box, shown_weight, shown_repetition = runs["black_box"], runs["shown_weight"], runs["shown_repetition"]

    # ---- the runs: the four hybrids at the weight that is shown, and every weight and repetition beside them
    kinds = {run: what_it_is(run) for run in runs["hybrids"]}
    looks = {**{label: plots.look_of(scalar, noise) for (scalar, noise), label in HYBRIDS.items()}, BLACK_BOX: plots.look_of(None),
             CORE_ALONE: plots.Look(plots.MUTED)}
    four = {HYBRIDS[(kind["scalar"], kind["noise"])]: run for run, kind in kinds.items()
            if kind["weight"] == shown_weight and kind["repetition"] == shown_repetition}
    four = {label: four[label] for label in HYBRIDS.values()}
    five = {**four, BLACK_BOX: black_box}
    results = {label: read(run, "results.json") for label, run in five.items()}
    told = read(black_box, "run.json")
    sets = told["config"]["experiment"]

    def named(names, titles) -> str:
        return " and ".join(titles[name] for name in names)

    size = (f"{told['experiment']['units_in_use']} training windows of the {named(sets['train']['bridges'], plots.BRIDGE_TITLE)}, "
            f"{len(results[BLACK_BOX]['history'])} epochs, stage {told['stage']['number']}")
    as_what = "as recorded" if sets["val"]["kinds"] == ["recorded"] else " and ".join(sets["val"]["kinds"])
    events_said = (f"{named(sets['val']['records'], plots.RECORD_TITLE)} {as_what}, {results[BLACK_BOX]['validation']['units']} versions of the "
                   f"{named(sets['val']['bridges'], plots.BRIDGE_TITLE)}")

    # ---- the check of the model path: the true laws through it, beside the oracle
    reached = json.loads((RESULTS / "figures" / "first-black-box" / "numbers.json").read_text())["of_bridge"]
    checks, passes = {}, set()
    for name in NAMES:
        of_bridge = config.load(config.BASELINE.parent / "hybrid.yaml", overrides={"experiment.train.bridges": [name], "experiment.val.bridges": [name]})
        checks[name] = verify.model_path_check(of_bridge)
        passes.add(of_bridge.model.hybrid.inner_iterations)
        print(f"  the check of the model path on the {name}", flush=True)
    (inner_iterations,) = passes
    checked = {(plots.RECORD_TITLE[check["record"]], len(check["versions"])) for check in checks.values()}
    (record_checked, versions_checked), = checked
    references = {plots.BRIDGE_TITLE[name]: {"the first black box": reached[name]["rollout"]["model"]["unmeasured"]["rmse_mm"]} for name in NAMES}
    save(plots.figure_oracle_couplings({plots.BRIDGE_TITLE[name]: checks[name] for name in NAMES}, list(verify.MODEL_PATH_LOOPS), "unmeasured",
                                       f"The true laws through the hybrid's model path, {record_checked} as recorded, "
                                       f"{versions_checked} versions of each bridge", references, floor_mm=MODEL_PATH_FLOOR_MM), "model_path")

    # ---- the weight of the force term, and the repetitions
    on = results[BLACK_BOX]["best"]["on"]
    weights = sorted({kind["weight"] for kind in kinds.values()})
    searched = {label.replace(", ", ",\n"): {f"{weight:g}": [[epoch.get("selected") for epoch in read(run, "results.json")["history"]]
                                                               for run, kind in kinds.items() if (kind["scalar"], kind["noise"], kind["weight"]) == (*key, weight)]
                                              for weight in weights} for key, label in HYBRIDS.items()}
    save(plots.figure_tuning(searched, "The weight of the force term in the hybrid's loss (w_f, along each panel): the validation rollout of every epoch", on,
                             colours={label.replace(", ", ",\n"): looks[label].colour for label in HYBRIDS.values()}), "force_weight")

    # ---- one validation event by every model: the hop of one support, and displacement histories
    events, prepared_of = {}, {}
    for label, run in five.items():
        prepared, model = train.restored(runs_dir() / run)
        unit = next(unit for unit in prepared.data.val if unit.run.geometry == "2span" and unit.run.seed == VARIANT)
        events[label], prepared_of[label] = train.events(prepared, model, [unit])[0], (prepared, model)
        print(f"  {label}: rolled out over {unit.run.file}", flush=True)

    # ---- the five models side by side, and beside them the hybrid's core without a network
    said = f"The first trainings of the hybrid and the first black box ({size})"
    save(plots.figure_learning_side_by_side(results, looks, said), "learning_curves")
    evaluations = {label: of["validation"] for label, of in results.items()}
    of_a_difference_run = next(label for (scalar, _), label in HYBRIDS.items() if scalar == "difference")
    prepared, _ = prepared_of[of_a_difference_run]
    core_alone = train.evaluate(hybrid.core_alone(prepared.cfg, prepared.features), train.sets_of(prepared, prepared.data.val))
    beside = {**evaluations, CORE_ALONE: core_alone}
    save(plots.figure_scores(beside, looks, f"Validation rollout over whole events: {events_said}"), "scores")
    save(plots.figure_horizons(beside, looks, f"Rollout error against how long the rollout has run: {events_said}"), "horizon")
    save(plots.figure_contact_by_model(beside, looks, f"Error during contact steps and elsewhere: {events_said}"), "contact_error")

    bridge = geometry.get("2span")
    true_event = events[BLACK_BOX]
    dt = float(true_event.time[1] - true_event.time[0])
    joint, lift_mm, at_s = verify.highest_lift(1e-3 * true_event.true, [support.node for support in bridge.supports], dt)
    window = (at_s - HOP_BEFORE_S, at_s + HOP_AFTER_S)
    with_noise, without = ([label for (_, noise), label in HYBRIDS.items() if noise is flag] for flag in (True, False))
    panels = {"The hybrids trained with the state noise, and the black box": {label: events[label].predicted[:, joint, 1] for label in (*with_noise, BLACK_BOX)},
              "The hybrids trained without it, and the black box": {label: events[label].predicted[:, joint, 1] for label in (*without, BLACK_BOX)}}
    shaken_by = f"{plots.RECORD_TITLE[true_event.unit.run.record]} {'as recorded' if true_event.unit.run.kind == 'recorded' else true_event.unit.run.kind}"
    save(plots.figure_hop_of_models(true_event.time, true_event.true[:, joint, 1], panels, looks, window,
                                    f"One hop: joint {joint} of the 2-span (variant {VARIANT}), {shaken_by}, by the rollout of every model"), "hop")
    best = plots.nearest_model({label: evaluations[label] for label in four}, on)
    joints, stretch = plots.joints_to_show(true_event, bridge), plots.strongest_stretch(true_event, SHOWN_S)
    two = {"hybrid": events[best], "black box": events[BLACK_BOX]}
    save(plots.figure_histories(two, {key: joints for key in two}, {key: stretch for key in two},
                                f"Variant {VARIANT} of the 2-span: the rollouts of the black box and of the hybrid that is nearest on the {on} joints",
                                rows={"hybrid": (f"The hybrid ({best})", looks[best].colour), "black box": ("The black box", looks[BLACK_BOX].colour)}), "histories")

    # ---- what every model leans on
    def leaning_of(run: str) -> dict:
        recorded = read(run, "results.json").get("leaning")
        if recorded is not None:
            return recorded
        prepared, model = train.restored(runs_dir() / run)
        return train.leaning(model, train.sets_of(prepared, prepared.data.val))

    leanings = {run: leaning_of(run) for run in [*runs["hybrids"], black_box]}
    leaning = {label: leanings[run] for label, run in five.items()}
    levels = {"the frozen bridge": evaluations[BLACK_BOX]["rollout"]["frozen"][on]["rmse_mm"], CORE_ALONE: core_alone["rollout"]["model"][on]["rmse_mm"]}
    save(plots.figure_leaning(leaning, looks, on, "What a model leans on: its validation rollout with something taken away from what its network is given",
                              references=levels), "leaning")

    # ---- the numbers
    numbers = {
        "size": size, "events": events_said, "shown_weight": shown_weight, "shown_repetition": shown_repetition, "best_hybrid": best,
        "black_box": summary(black_box, leanings[black_box]),
        "hybrids": [{**kinds[run], **summary(run, leanings[run])} for run in runs["hybrids"]],
        "model_path": {"columns": COLUMNS, "inner_iterations": inner_iterations,
                       "of_bridge": {name: {"steps": check["steps"], "versions": check["versions"], "motion_rms_mm": check["motion_rms_mm"],
                                            "loops": table(check)} for name, check in checks.items()}},
        "linear_core_alone": {key: core_alone[key] for key in ("rollout", "by_contact", "by_horizon", "ran_away", "units", "steps")},
        # What a normalised force is divided by [N]: the force term of a loss is a mean square in these units.
        "force_scales_N": {name: float(prepared.features.norm.scales[name].divisor) for name in hybrid.QUANTITY.values()},
        "first_black_box": {name: reached[name]["rollout"]["model"]["unmeasured"]["rmse_mm"] for name in NAMES},
        "hop": {"unit": true_event.unit.run.file, "joint": joint, "lift_mm": lift_mm, "at_s": at_s, "window_s": list(window),
                "largest_lift_mm": {label: verify.largest_lift(1e-3 * event.predicted, joint, dt)[0] for label, event in events.items()}},
        "histories": {"stretch_s": list(stretch), "joints": {what: list(which) for what, which in joints.items()}},
    }
    (out / "numbers.json").write_text(as_json(numbers))
    print("  numbers.json")

    # ---- the records of the runs, small, for the repo
    kept = out.parents[1] / f"hybrid_{DATE}"
    kept.mkdir(exist_ok=True)
    for run in runs["hybrids"]:
        for name in ("run.json", "results.json"):
            shutil.copyfile(runs_dir() / run / name, kept / f"{run}.{name}")
    print(f"  {kept.name}/")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--runs", type=pathlib.Path, default=pathlib.Path(__file__).with_name("first_hybrids_runs.json"), metavar="FILE",
                        help="the runs to draw from (default: first_hybrids_runs.json beside this script)")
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

"""Figures and numbers of the first short trainings of the black box.

    python scripts/figures/first_black_box.py

Draws from training runs in the runs directory, ``../vsgnn_runs`` or ``$VSGNN_RUNS_DIR``
(`run.json`, `results.json` and the best checkpoint of each), and from the generated data set
(232 GB, in the data directory): it rolls the models out over one validation event per bridge,
and it reads one stored run for the distance to contact. The training runs are named in
``first_black_box_runs.json`` beside this script. The script simulates nothing.

Writes to ``results/figures/first-black-box/``: the figures as PNG (10 inches at 160 dpi, so
1600 px wide) and ``numbers.json``, the numbers of the analysis. Rerunning it regenerates all of
them. The animation is written next to the run it shows, not into the repository. `run.json` and
`results.json` of the first black box, of the run of the same config with the state noise `auto`
and of the two smoke runs are copied to ``results/black_box_2026-12-14/``.

The script only calls the package and draws. Whatever a figure shows against a limit is measured
by the package; which stretch, which joints and which bearings of an event are shown is chosen
by functions of `vsgnn.plots`.
"""

from __future__ import annotations

import argparse
import collections
import json
import pathlib
import shutil

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402

from vsgnn import config, geometry, graphs, metrics, paths, plots, rollout, train, verify  # noqa: E402

REPO = pathlib.Path(__file__).resolve().parents[2]
RESULTS = REPO / "results"
FOLDER = "first-black-box"            # the folder of this script below results/figures
DATE = "2026-12-14"

NAMES = ["1span", "2span", "3span"]


#: The variant whose event is drawn: every joint and bar of it has its own mass and EA.
VARIANT = 1

#: The seconds of an event that the displacement histories show, around its largest displacement.
SHOWN_S = 6.0


def runs_dir() -> pathlib.Path:
    return paths.runs_dir(config.load(config.BASELINE).storage.runs_dir)


def read(run: str, name: str) -> dict:
    return json.loads((runs_dir() / run / name).read_text())


# =========================================================================== #
#  The analysis
# =========================================================================== #
def summary(run: str) -> dict:
    """What `numbers.json` holds of one training run."""
    told, results = read(run, "run.json"), read(run, "results.json")
    quoted = {"run": run, "commit": told["commit"], "stage": told["stage"], "normaliser": told["normaliser"], "weights": told["weights"],
              "inputs": told["inputs"], "sensors": told["sensors"], "state_noise_mm": 1e3 * told["state_noise_m"],
              "bridges": told["config"]["experiment"]["train"]["bridges"], "windows": told["experiment"]["units_in_use"],
              "optimiser": told["config"]["training"]["optimiser"], "device": told["device"], "cost": results["cost"], "best": results["best"],
              "stopped": results["stopped"], "first_batch": results["first_batch"],
              "train": [epoch["train"] for epoch in results["history"]],
              "validation_loss": [epoch.get("validation_loss") for epoch in results["history"]],
              "validation_nmse": [epoch.get("selected") for epoch in results["history"]],
              "watch": [epoch["watch"] for epoch in results["history"]]}
    if "validation" in results:
        found = results["validation"]
        quoted.update(rollout=found["rollout"], one_step=found["one_step"], one_step_rms_mm=found["one_step_rms_mm"], by_contact=found["by_contact"],
                      by_horizon=found["by_horizon"], damping=found["damping"], events=found["units"], steps=found["steps"])
    return quoted


def make(out: pathlib.Path) -> None:
    def save(fig, name):
        fig.savefig(out / f"{name}.png", dpi=160)
        plt.close(fig)
        print(f"  {name}.png")

    cfg = config.load(config.BASELINE)
    runs = json.loads(pathlib.Path(__file__).with_name("first_black_box_runs.json").read_text())
    first, auto_noise = runs["first"], runs["auto_noise"]

    # ---- the first black box, the same with the state noise `auto`, and the smoke run in both stages
    of_first = read(first, "results.json")
    windows_in_use = read(first, "run.json")["experiment"]["units_in_use"]
    curves = {"the first black box, stage 1": of_first, **{f"the smoke run, {stage}": read(run, "results.json") for stage, run in runs["smoke"].items()}}
    save(plots.figure_learning_curves(curves), "learning_curves")
    save(plots.figure_horizon(of_first["validation"], f"The first black box ({windows_in_use} training windows) on Loma Prieta as recorded, "
                              f"{of_first['validation']['units']} versions of the 2-span"), "horizon")
    save(plots.figure_contact_error({"the first black box": of_first["validation"],
                                     **{f"repetition {read(run, 'run.json')['repetition']} of it": read(run, "results.json")["validation"]
                                        for run in runs["repetitions"]}}), "contact_error")

    # ---- the searches: the state noise, and everything else
    on = of_first["best"]["on"]
    every_search = {parameter: values for group in runs["searches"].values() for parameter, values in group.items()}
    sizes = {(read(run, "run.json")["experiment"]["units_in_use"], len(read(run, "results.json")["history"]))
             for values in every_search.values() for of_value in values.values() for run in of_value}
    size = "; ".join(f"{n} training windows of the 2-span, {e} epochs" for n, e in sorted(sizes))
    for group, of_group in runs["searches"].items():
        searched = {parameter: {value: [[epoch.get("selected") for epoch in read(run, "results.json")["history"]] for run in of_value]
                                for value, of_value in values.items()} for parameter, values in of_group.items()}
        save(plots.figure_tuning(searched, f"The searches: {size}", on), f"tuning_{group}")

    # ---- one validation event per bridge, by the model that was trained on that bridge
    events, joints, stretches, bridges = {}, {}, {}, {name: geometry.get(name) for name in NAMES}
    for name, run in runs["of_bridge"].items():
        prepared, model = train.restored(runs_dir() / run)
        unit = next(unit for unit in prepared.data.val if unit.run.geometry == name and unit.run.seed == VARIANT)
        events[name] = train.events(prepared, model, [unit])[0]
        joints[name], stretches[name] = plots.joints_to_show(events[name], bridges[name]), plots.strongest_stretch(events[name], SHOWN_S)
    save(plots.figure_histories(events, joints, stretches, f"Loma Prieta as recorded on variant {VARIANT}: the rollout of the black box that was "
                                "trained on that bridge"), "histories")
    event, bridge = events["2span"], bridges["2span"]
    scale = plots.drawing_scale(event)
    at = plots.peak_step(event)
    save(plots.figure_frame(event, bridge, at, scale), "frame")
    movie = plots.animate_event(event, bridge, runs_dir() / runs["of_bridge"]["2span"] / "lomaprieta_variant1.gif", every=40, scale=scale)
    print(f"  the animation: {movie}")

    # ---- the distance to contact on that event of the 2-span
    prepared, _ = train.restored(runs_dir() / first)
    sample = prepared.data.load(event.unit, rollout.NEEDED, lead=prepared.features.lags[-1])
    distance = verify.contact_distance(sample, prepared.features)
    shown = plots.busiest_edges(distance)
    save(plots.figure_contact_distance(distance, cfg.time.model_dt, shown, stretches["2span"],
                                       f"What a support edge is given: Loma Prieta as recorded on variant {VARIANT} of the 2-span"), "contact_distance")

    # ---- the numbers
    numbers = {
        "first": summary(first), "auto_noise": summary(auto_noise),
        "smoke": {stage: summary(run) for stage, run in runs["smoke"].items()},
        "of_bridge": {name: summary(run) for name, run in runs["of_bridge"].items()},
        "repetitions": [summary(run) for run in runs["repetitions"]],
        "searches": {parameter: {value: [{"run": run, "state_noise_mm": 1e3 * read(run, "run.json")["state_noise_m"],
                                          "commit": read(run, "run.json")["commit"],
                                          "validation_nmse": [epoch.get("selected") for epoch in read(run, "results.json")["history"]],
                                          "best": read(run, "results.json")["best"], "cost": read(run, "results.json")["cost"]}
                                         for run in of_value] for value, of_value in values.items()}
                     for parameter, values in every_search.items()},
        "shown": {name: {"unit": events[name].unit.run.file, "stretch_s": list(stretches[name]),
                         "joints": {what: list(which) for what, which in joints[name].items()},
                         "scores": metrics.as_numbers(metrics.scores(events[name].predicted, events[name].true, events[name].groups))}
                  for name in NAMES},
        "animation": {"file": str(movie), "megabytes": movie.stat().st_size / 1e6, "scale": scale, "frame_step": at, "frame_s": float(event.time[at])},
        "contact_distance": {"unit": event.unit.run.file, "kinds": [str(kind) for kind in distance["kinds"]], "shown": shown,
                             "range_mm": [[1e3 * float(distance["distance"][:, edge].min()), 1e3 * float(distance["distance"][:, edge].max())]
                                          for edge in range(len(distance["kinds"]))]},
        # How many edges lie between a joint and the nearest bearing node: without a pool, what a bearing does needs that many layers to reach the joint.
        "edges_to_a_bearing": {name: {"largest": int(graphs.edges_to_a_bearing(bridge).max()),
                                      "joints_per_distance": collections.Counter(graphs.edges_to_a_bearing(bridge).tolist())}
                               for name, bridge in bridges.items()},
    }
    (out / "numbers.json").write_text(json.dumps(numbers, indent=1, sort_keys=True) + "\n")
    print("  numbers.json")

    # ---- `run.json` and `results.json` of four of the runs, kept in results/
    kept = RESULTS / f"black_box_{DATE}"
    kept.mkdir(exist_ok=True)
    for run in (first, auto_noise, *runs["smoke"].values()):
        for name in ("run.json", "results.json"):
            shutil.copyfile(runs_dir() / run / name, kept / f"{run}.{name}")
    print(f"  {kept.name}/")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    args = parser.parse_args()
    out = RESULTS / "figures" / FOLDER
    out.mkdir(parents=True, exist_ok=True)
    plots.use_style()
    print(f"writing to {out}")
    make(out)


if __name__ == "__main__":
    main()

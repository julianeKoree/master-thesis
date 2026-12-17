"""Figures and numbers of the physics core against OpenSees, the sensor layouts and two experiments as tables.

    python scripts/figures/physics_core.py

Draws from one file in ``results/``:

    results/core_2026-12-13.json               vsgnn core --out ...

and from the package: the sensor layouts and the matrices are made here, the figure of one run
simulates the 2-span once in the `linear` mode, and two figures read the generated data set
(232 GB, in the data directory): the experiments count their windows and events, and the run with the stored
forces fed in is a run file. The script reads no trained run.

Writes to ``results/figures/physics-core/``: the figures as PNG (10 inches at 160 dpi, so 1600 px
wide) and ``numbers.json``, the numbers of the analysis. Rerunning it regenerates all of them.
The normaliser of an experiment is fitted and stored in the folder of the data set if it is not
there yet.

The script only calls the package and draws. Whatever a figure shows against a limit is measured
by the package.
"""

from __future__ import annotations

import argparse
import json
import pathlib

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402

from vsgnn import config, dataset, metrics, plots, sensors, survey, variants, verify  # noqa: E402

REPO = pathlib.Path(__file__).resolve().parents[2]
RESULTS = REPO / "results"
FOLDER = "physics-core"            # the folder of this script below results/figures
DATE = "2026-12-13"

NAMES = ["1span", "2span", "3span"]


#: The sensor layouts that are drawn: these counts, and these layout seeds for each.
SENSOR_COUNTS, SENSOR_SEEDS = (8, 7), (0, 1, 2)

#: The experiments that are drawn as tables: the config as it is, and one that trains on the
#: 2-span and tests on the other two bridges, with the switch for holding variants back turned on.
#: It is tested on bridges the model never trains on, so its normaliser is fitted on its own
#: training set.
EXPERIMENTS = {
    "The baseline of the config": {},
    "Train on the 2-span and test on the others": {
        "experiment.name": "two_span_to_others", "experiment.hold_back_variants": True, "data.normaliser_fit": "training_set",
        "experiment.test": {"bridges": ["1span", "3span"], "versions": ["design", 0, 1, 2, 3, 4], "records": ["lomaprieta"],
                            "modes": ["both"], "kinds": ["recorded"]}},
}

#: The run that is drawn against OpenSees: on the 2-span, the variant, record and version that
#: `vsgnn core` checked. Shown of it: a deck joint of the long span that carries no sensor, and
#: the support node of the light right abutment, for two seconds either side of its largest lift.
RUN_VIEW = {"geometry": "2span", "node": 5, "support": 16, "seconds_around_the_largest_lift": 2.0}


def settings(name: str, **overrides):
    return config.load(config.BASELINE, overrides={"data.geometry": name, **overrides})


def read(name: str) -> dict:
    return json.loads((RESULTS / name).read_text())


# =========================================================================== #
#  The analysis
# =========================================================================== #
def sensor_layouts(bridges: dict) -> dict:
    """Per bridge, one row of layouts per seed, and in each row one layout per sensor count."""
    def layout(name: str, n: int, seed: int) -> dict:
        cfg = settings(name, **{"sensors.n": n, "sensors.layout_seed": seed})
        nodes = sensors.sensor_nodes(bridges[name], cfg.sensors)
        return {"n": n, "seed": seed, "nodes": nodes.tolist(), "stretches": sensors.stretches(bridges[name], nodes),
                "limit": sensors.max_gap(bridges[name], n)}
    return {name: [[layout(name, n, seed) for n in SENSOR_COUNTS] for seed in SENSOR_SEEDS] for name in NAMES}


def one_run(core: dict):
    """The figure of the run of :data:`RUN_VIEW`, as `vsgnn core` checked it, and what it shows."""
    name, seed, record = RUN_VIEW["geometry"], core["seed"], core["record"]
    joints = {f"a joint without a sensor (node {RUN_VIEW['node']})": RUN_VIEW["node"],
              f"the support node of the right abutment (node {RUN_VIEW['support']})": RUN_VIEW["support"]}
    assert RUN_VIEW["node"] not in core["sensors"][name]
    views = verify.core_run_views(survey.Case(settings(name, **{"data.mode": "both"}), seed, record, core["version"]))

    def drawn(of_run: dict, which: str, colour, style):
        return of_run[which], verify.distance_mm(of_run[which], of_run["truth"], list(joints.values())), colour, style

    of_linear = next(row for row in core["linear"] if row["geometry"] == name)
    fed = next(row for row in core["stored"] if row["geometry"] == name and row["mode"] == "both")["feeds"]
    linear_run = {"title": "Nonlinearity off (the test-only mode `linear`)", "truth": views["linear"]["truth"], "core": {
        f"core, float64 ({of_linear['float64']['disp']:.0e} over the run)": drawn(views["linear"], "float64", plots.INK, "-"),
        f"core, float32 ({of_linear['float32']['disp']:.0e})": drawn(views["linear"], "float32", plots.ORANGE, (0, (4, 2)))}}
    nonlinear_run = {"title": "Mode `both`, as stored in the data set", "truth": views["stored"]["truth"], "core": {
        f"core alone ({fed['none']['disp']:.1f})": drawn(views["stored"], "none", plots.QUIET, "-"),
        f"core + stored difference force ({fed['difference']['disp']:.0e})": drawn(views["stored"], "difference", plots.INK, "-"),
        f"core + stored real force ({fed['real']['disp']:.0e})": drawn(views["stored"], "real", plots.ORANGE, (0, (4, 2)))}}
    lift_mm, at = verify.largest_lift(views["stored"]["truth"], RUN_VIEW["support"], views["dt"])
    around = RUN_VIEW["seconds_around_the_largest_lift"]
    view = {**RUN_VIEW, "seed": seed, "record": record, "version": core["version"], "dt": views["dt"], "file": views["file"],
            "window_s": [max(at - around, 0.0), at + around], "largest_lift_mm": lift_mm, "largest_lift_at_s": at}
    title = (f"The core against OpenSees: {plots.BRIDGE_TITLE[name]}, variant {seed}, version {core['version']} of the "
             f"three-minute run of {plots.RECORD_TITLE[record]}")
    return plots.figure_core_run(title, views["dt"], joints, tuple(view["window_s"]), linear_run, nonlinear_run), view


def make(out: pathlib.Path) -> None:
    def save(fig, name):
        fig.savefig(out / f"{name}.png", dpi=160)
        plt.close(fig)
        print(f"  {name}.png")

    cfg = settings("2span")
    core = read(f"core_{DATE}.json")

    bridges = {name: variants.design(settings(name)).bridge for name in NAMES}
    layouts = sensor_layouts(bridges)
    save(plots.figure_sensor_layouts(bridges, layouts), "sensor_layouts")

    experiments = {title: dataset.DataSet(settings("2span", **changes)).record() for title, changes in EXPERIMENTS.items()}
    save(plots.figure_experiments(experiments), "experiments")

    matrices = {name: verify.core_matrices(variants.of_seed(settings(name), core["seed"])) for name in NAMES}
    apart = {name: {which: verify.matrix_distance(of_bridge["core"][which], of_bridge["opensees"][which]) for which in "MCK"}
             for name, of_bridge in matrices.items()}
    save(plots.figure_core_matrices(apart, core["matrices"], core["limits"]["matrices"]), "core_matrices")

    figure, view = one_run(core)
    save(figure, "core_run")

    save(plots.figure_floor(core["floor"], list(metrics.GROUPS), list(cfg.data.val_records), core["damping_ratio"]), "floor")

    numbers = {
        "core": {"file": f"results/core_{DATE}.json", "commit": core["commit"], "seed": core["seed"], "record": core["record"]},
        "sensor_layouts": {name: [{key: layout[key] for key in ("n", "seed", "nodes", "limit")} | {"longest_stretch": max(layout["stretches"])}
                                  for row in layouts[name] for layout in row] for name in NAMES},
        "experiments": {told["name"]: {"title": title, "hold_back_variants": told["hold_back_variants"],
                                       "normaliser": told["normaliser"],
                                       "sets": {name: {**{key: value for key, value in of_set.items() if key != "runs"},
                                                       "runs": len(of_set["runs"])} for name, of_set in told["sets"].items()}}
                        for title, told in experiments.items()},
        "run_view": view,
        "floor": {group: verify.floor_summary(core["floor"], group, list(cfg.data.val_records)) for group in metrics.GROUPS},
    }
    (out / "numbers.json").write_text(json.dumps(numbers, indent=1) + "\n")
    print("  numbers.json")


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

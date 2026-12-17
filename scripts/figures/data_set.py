"""Figures and numbers of the generated data set: size, split, windows, normaliser and sensors.

    python scripts/figures/data_set.py

Draws from two files in ``results/``, so most figures can be redrawn without the data set
(232 GB, in the data directory):

    results/dataset_2026-12-13.json            vsgnn dataset --leakage-check --out ...
    results/hardware_check_2026-12-13.json     vsgnn hardware simulation --out ...

Only the figure of one training window needs the generated data set: the training and validation
runs of the baseline have to be there. The training runs are cut into windows, and the window
with the most contact of one run file is drawn. The figure of the sensor layouts builds the three
design bridges. The script simulates nothing and reads no trained run.

Writes to ``results/figures/data-set/``: the figures as PNG (10 inches at 160 dpi, so 1600 px
wide) and ``numbers.json``, the numbers of the analysis. Rerunning it regenerates all of them.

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

from vsgnn import config, dataset, plots, sensors, variants  # noqa: E402

REPO = pathlib.Path(__file__).resolve().parents[2]
RESULTS = REPO / "results"
FOLDER = "data-set"            # the folder of this script below results/figures
DATE = "2026-12-13"

NAMES = ["1span", "2span", "3span"]


#: The training window that is drawn in both kinds of units: of the three-minute run made from
#: El Centro (version 0) on the design 2-span in mode `both`, the window with the most contact.
#: Shown of it: a deck node of the long span and the vertical bearing of the light right abutment.
WINDOW_VIEW = {"geometry": "2span", "file": "2span/both/design/elcentro_v0.h5", "node": 5, "edge": 4}

def settings(name: str, **overrides):
    return config.load(config.BASELINE, overrides={"data.geometry": name, **overrides})


def read(name: str) -> dict:
    return json.loads((RESULTS / name).read_text())


# =========================================================================== #
#  The analysis
# =========================================================================== #
def make(out: pathlib.Path) -> None:
    def save(fig, name):
        fig.savefig(out / f"{name}.png", dpi=160)
        plt.close(fig)
        print(f"  {name}.png")

    cfg = settings("2span")
    found = read(f"dataset_{DATE}.json")
    training_set = found["training_set"]
    check = read(f"hardware_check_{DATE}.json")["simulation"]
    projected = next(entry for entry in check["projection"] if entry["dt"] == found["model_dt"])

    save(plots.figure_dataset(found, projected), "dataset")
    save(plots.figure_hard_landings(found), "hard_landings")
    save(plots.figure_split(training_set, cfg.data), "split")
    save(plots.figure_oversampling(training_set), "oversampling")
    save(plots.figure_normaliser(training_set), "normaliser")

    norm = dataset.Normaliser.from_dict(training_set["normaliser"]["scales"])
    data = dataset.DataSet(settings(WINDOW_VIEW["geometry"]))
    unit = dataset.most_contact(data.train, WINDOW_VIEW["file"])
    save(plots.figure_window(data.load(unit), norm, WINDOW_VIEW["node"], WINDOW_VIEW["edge"], cfg.data.history), "window")
    bridges = {name: variants.design(settings(name)).bridge for name in NAMES}
    layouts = {name: sensors.sensor_nodes(bridge, cfg.sensors) for name, bridge in bridges.items()}
    save(plots.figure_sensors(bridges, layouts), "sensors")

    numbers = {
        "dataset": {"file": f"results/dataset_{DATE}.json", "commit": found["commit"], "folder": found["folder"],
                    "runs": found["runs"], "bytes": found["bytes"], "wall_s": found["wall_s"], "simulated_s": found["simulated_s"],
                    "projected_bytes": projected["bytes"], "projected_wall_h": projected["wall_h"],
                    "settings_hash": found["settings_hash"]},
        "window": {"first": unit.first, "steps": unit.steps, "share_contact": unit.share_contact, **WINDOW_VIEW},
        "sensors": {name: nodes.tolist() for name, nodes in layouts.items()},
        "examples": {name: {"value": value, "written": written, "normalised": float(norm.normalise(name, value))}
                     for name, (value, written) in plots.EXAMPLE_VALUES.items() if name in norm.scales},      # the quantities this summary has a scale for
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

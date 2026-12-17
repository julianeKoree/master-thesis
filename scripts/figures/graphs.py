"""Figures and numbers of the graphs of the three bridges and of the input features of the models.

    python scripts/figures/graphs.py

Draws from two files in ``results/``:

    results/dataset_2026-12-13b.json           vsgnn dataset --leakage-check --out ...
    results/dataset_2026-12-13.json            a summary of the same data set whose normaliser is fitted on design
                                               masses and EA; only the scales of mass, EA and EA over length are read

and from the package: the graphs of the three bridges are built here from their models, without a
run, and the message-passing check builds its networks here. The script reads the normaliser of
each of the two stages from the generated data set (232 GB, in the data directory). It reads no
trained run.

Writes to ``results/figures/graphs/``: the figures as PNG (10 inches at 160 dpi, so 1600 px wide)
and ``numbers.json``, the numbers of the analysis. Rerunning it regenerates all of them. A
normaliser that is not in the folder of the data set yet is fitted and stored there.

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

from vsgnn import config, dataset, geometry, graphs, plots, sensors, simulate, variants, verify  # noqa: E402

REPO = pathlib.Path(__file__).resolve().parents[2]
RESULTS = REPO / "results"
FOLDER = "graphs"            # the folder of this script below results/figures
DATE = "2026-12-13"

NAMES = ["1span", "2span", "3span"]


#: The variant whose graphs and features are drawn: every joint and bar of it has its own mass and EA.
VARIANT = 1


def settings(name: str, **overrides):
    return config.load(config.BASELINE, overrides={"data.geometry": name, **overrides})


def read(name: str) -> dict:
    return json.loads((RESULTS / name).read_text())


def listed(values, factor: float = 1.0) -> list:
    """An array of a run file as a list for `numbers.json`, with None where a bearing has no such value."""
    return [None if value != value else factor * value for value in values.tolist()]


# =========================================================================== #
#  The analysis
# =========================================================================== #
def make(out: pathlib.Path) -> None:
    def save(fig, name):
        fig.savefig(out / f"{name}.png", dpi=160)
        plt.close(fig)
        print(f"  {name}.png")

    cfg = settings("2span")

    # The normaliser of each of the two stages, as it is stored with the data set.
    stages = {source: settings("2span", **{"graph.parameter_source": source}) for source in ("as_built", "design")}
    norms = {source: dataset.DataSet(of_stage).normaliser() for source, of_stage in stages.items()}

    # What a run file says of variant VARIANT of each bridge, and the sensors of the config on it.
    bridges = {name: geometry.get(name) for name in NAMES}
    statics = {name: dataset.static_of(simulate.build_model(variants.make(settings(name), VARIANT), cfg.data.mode), cfg.time.model_dt)
               for name in NAMES}
    layouts = {name: sensors.sensor_nodes(bridges[name], cfg.sensors) for name in NAMES}

    black_box = graphs.Features(cfg, norms["as_built"])
    of_bridge = {name: black_box.graph(statics[name], layouts[name]) for name in NAMES}
    save(plots.figure_graphs(bridges, of_bridge, {name: statics[name]["edge/kind"].tolist() for name in NAMES}), "graphs")

    # The inputs of the hybrid's network on the 2-span in both stages; the black box has all but one of them.
    hybrid = {source: graphs.Features(config.with_overrides(of_stage, {"model.rung": "full_physics"}), norms[source])
              for source, of_stage in stages.items()}
    two_span = {source: features.graph(statics["2span"], layouts["2span"]) for source, features in hybrid.items()}
    counts, inputs = plots.features_of_stages(hybrid, two_span)
    widths = {source: {kind: len(of_kind) for kind, of_kind in features.columns.items()} for source, features in hybrid.items()}
    save(plots.figure_features(hybrid["as_built"].groups, counts, inputs,
                               f"What the hybrid's network is given of the 2-span (variant {VARIANT}); the black box gets all but the last force"),
         "features")

    before, after = read(f"dataset_{DATE}.json")["training_set"]["normaliser"], read(f"dataset_{DATE}b.json")["training_set"]["normaliser"]
    save(plots.figure_normaliser_stages(before, after), "normaliser_stages")

    rows = verify.message_passing_check(cfg, norms["as_built"], statics, layouts)
    save(plots.figure_message_passing(rows, verify.RELABELLING_LIMIT), "message_passing")

    numbers = {
        "normalisers": {source: {"hash": norm.hash, "quantities": len(norm.scales)} for source, norm in norms.items()},
        "variant": VARIANT,
        "graphs": {name: {"joints": graph.n_joints, "bars": bridges[name].n_members, "member_edges": graph.n_member_edges,
                          "bearing_nodes": graph.n_bearing_nodes, "kinds": statics[name]["edge/kind"].tolist(),
                          "sensors": layouts[name].tolist()} for name, graph in of_bridge.items()},
        # Where every bearing of the drawn variant stands at dead load, and the gap of its stops.
        "bearings": {name: {"kinds": statics[name]["edge/kind"].tolist(),
                            "dead_load_closing_mm": listed(statics[name]["edge/d_static"], 1e3),
                            "gap_mm": listed(statics[name]["edge/gap"], 1e3),
                            "dead_load_force_kN": listed(statics[name]["edge/f_static"], 1e-3),
                            "k_lin_times_dead_load_closing_kN": listed(statics[name]["edge/k_lin"] * statics[name]["edge/d_static"], 1e-3)}
                     for name in NAMES},
        "features": {"widths": widths, "black_box_widths": {kind: len(of_kind) for kind, of_kind in black_box.columns.items()},
                     "groups": {kind: [[group.what, len(group.columns), group.live] for group in of_kind]
                                for kind, of_kind in hybrid["as_built"].groups.items()}},
        "normaliser_stages": {name: {stage: {key: block["scales"][name][key] for key in ("mean", "std", "low", "high")}
                                     | {"by_geometry": {bridge: {key: block["by_geometry"][bridge][name][key] for key in ("mean", "std")}
                                                        for bridge in NAMES}}
                                     for stage, block in (("design", before), ("as_built", after))}
                              for name in plots.STAGE_UNITS},
        "new_scales": {name: {key: after["scales"][name][key] for key in ("mean", "std", "low", "high")}
                       for name in ("displacement", "bearing_closing", "member_extension", "member_offset", "member_extension_rate")},
        "message_passing": {"limit": verify.RELABELLING_LIMIT, "layers": cfg.model.layers, "width": cfg.model.width, "rows": rows,
                            "largest_batch_difference": max(row["batch_difference"] for row in rows),
                            "largest_relabelling_difference": max(row["relabelling_difference"] for row in rows)},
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

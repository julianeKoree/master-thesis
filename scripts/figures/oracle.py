"""Figures and numbers of the oracle: the hybrid's coupling with the true bearing laws, and what a run costs.

    python scripts/figures/oracle.py

Draws from files in ``results/``, so it needs neither the generated data set nor a trained run:

- ``results/oracle_2026-12-14.json``, the three bridges under Loma Prieta, written by
  `vsgnn oracle --record lomaprieta --over-time 1.0 --out ...`;
- ``results/oracle_records_2026-12-14.json``, the 2-span under the four training records, written by
  `vsgnn oracle --geometry 2span --record elcentro --record kerncounty --record landers --record hectormine --error none --out ...`;
- ``results/timing_2026-12-14/*.json``, written by
  `python experiments/run.py <config> --timing N --out FILE` to a file outside the repository
  and copied here;
- ``results/figures/first-black-box/numbers.json``, written by ``first_black_box.py``, for what
  the first black box reached on each bridge (`of_bridge`: the run trained on that bridge), and
  ``results/black_box_2026-12-14/s8_cost_alone.*.json``, the run that measured what the first
  black box costs with no other run beside it.

For the figure of one hop and for the number of inner iterations it simulates Loma Prieta and
Kern County on one variant of the 2-span and runs the closed loop on them
(`verify.hop`, `verify.iterations_needed`), about four minutes.

Writes to ``results/figures/oracle/``: the figures as PNG (10 inches at 160 dpi, so 1600 px wide)
and ``numbers.json``, the numbers of the analysis. Rerunning it regenerates all of them.

The script only calls the package and draws. Whatever a figure shows is measured by the package.
`verify.hop` chooses the support node of the hop; the stretch shown is `HOP_BEFORE_S` before and
`HOP_AFTER_S` after its largest lift.
"""

from __future__ import annotations

import argparse
import json
import pathlib
import re

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import torch  # noqa: E402

from vsgnn import config, metrics, plots, sensors, survey, train, variants, verify  # noqa: E402

REPO = pathlib.Path(__file__).resolve().parents[2]
RESULTS = REPO / "results"
FOLDER = "oracle"            # the folder of this script below results/figures
DATE = "2026-12-14"

NAMES = ["1span", "2span", "3span"]


#: The variant whose hop is drawn: every joint and bar of it has its own mass and EA.
VARIANT = 1

#: The seconds of an event that the figure of a hop shows, before and after the largest lift.
HOP_BEFORE_S, HOP_AFTER_S = 1.2, 1.8

#: The timings, label -> file in results/timing_<date>/.
TIMINGS = {"black box\non the\nCPU": "black_box_cpu_alone", "black box\nas the trial\nchooses": "black_box_alone", "hybrid\nalone": "hybrid_alone",
           "black box\nbeside\nthe hybrid": "black_box_beside", "hybrid\nbeside the\nblack box": "hybrid_beside"}

#: The run that measured the first black box with no other run beside it, in results/black_box_2026-12-14/.
FIRST_BLACK_BOX_ALONE = "s8_cost_alone"

#: The size of package 1 and a smaller one with fewer windows, and the wall time the package was sized to stay within [h].
PACKAGE_1, SMALLER, BUDGET_H = {"windows": 288, "epochs": 12}, {"windows": 192, "epochs": 12}, 5.0


# =========================================================================== #
#  The analysis
# =========================================================================== #
#: What a row of a table of the oracle in `numbers.json` holds, in order.
COLUMNS = ["scalar", "coupling", "precision", "error on the scalar", "versions on which the loop was stopped",
           "relative L2 distance: median", "worst", "RMSE of the unmeasured joints [mm]: median", "worst",
           "NMSE of the unmeasured joints: median", "worst", "RMSE of all joints [mm]: median", "worst",
           "error of the acceleration at the sensors over what they measure: median",
           "RMSE of the unmeasured joints over all versions together [mm]"]


def table(check: dict) -> list[list]:
    """One check of the oracle as rows of :data:`COLUMNS`, from `verify.oracle_summary`."""
    def pair(found: dict | None) -> list:
        return [None, None] if found is None else [float(f"{found['median']:.4g}"), float(f"{found['worst']:.4g}")]

    rows = []
    for row in verify.oracle_summary(check):
        of = {name: None if row[name] is None else row[name]["unmeasured"] for name in ("rmse_mm", "nmse")}
        rows.append([row["forces"], row["coupling"], row["precision"], row["error"], row["stopped"], *pair(row["disp"]), *pair(of["rmse_mm"]),
                     *pair(of["nmse"]), *pair(None if row["rmse_mm"] is None else row["rmse_mm"]["all"]),
                     pair(row["sensor_acceleration_error_share"])[0],
                     None if row["rmse_pooled_mm"] is None else float(f"{row['rmse_pooled_mm']['unmeasured']:.4g}")])
    return rows


def as_json(numbers: dict) -> str:
    """``numbers`` as JSON, indented, with every list that holds no list or mapping on one line."""
    text = json.dumps(numbers, indent=1)
    return re.sub(r"\[\s+([^\[\]{}]*?)\s+\]", lambda found: "[" + " ".join(found.group(1).split()) + "]", text) + "\n"


def make(out: pathlib.Path) -> None:
    def save(fig, name):
        fig.savefig(out / f"{name}.png", dpi=160)
        plt.close(fig)
        print(f"  {name}.png")

    torch.set_num_threads(1)
    oracle = json.loads((RESULTS / f"oracle_{DATE}.json").read_text())
    of_records = json.loads((RESULTS / f"oracle_records_{DATE}.json").read_text())
    black_box = json.loads((RESULTS / "figures" / "first-black-box" / "numbers.json").read_text())["of_bridge"]
    by_bridge = {check["geometry"]: check for check in oracle["checks"]}
    two_span = by_bridge["2span"]
    reached = {name: {who: black_box[name]["rollout"][who]["unmeasured"]["rmse_mm"] for who in ("model", "frozen")} for name in NAMES}
    couplings = list(verify.COUPLINGS)

    # ---- the oracle: over time, per coupling and bridge, with errors, per record
    save(plots.figure_oracle_over_time(
        two_span, couplings, "The closed loop with the true laws, 2-span, Loma Prieta as recorded: error over time, per version of the bridge",
        reference_mm=reached["2span"]["model"], reference=f"the first black box: {reached['2span']['model']:.2f} mm over the event"),
        "oracle_over_time")
    references = {plots.BRIDGE_TITLE[name]: {"the first black box": reached[name]["model"], "a bridge that does not move": reached[name]["frozen"]}
                  for name in NAMES}
    save(plots.figure_oracle_couplings({plots.BRIDGE_TITLE[name]: by_bridge[name] for name in NAMES}, couplings, "unmeasured",
                                       "What the coupling costs with the law exact: Loma Prieta as recorded, six versions of each bridge", references),
         "oracle_couplings")
    errors = list(oracle["errors"])
    save(plots.figure_oracle_errors(two_span, ["lag", "extrapolated", "iterated twice", verify.OPEN_LOOP], errors, "unmeasured",
                                    "What an error on the scalar costs: 2-span, Loma Prieta as recorded, six versions",
                                    reference_mm=reached["2span"]["model"], reference="the first black box"), "oracle_errors")
    by_record = {plots.RECORD_TITLE[check["record"]]: check for check in [*of_records["checks"], two_span]}
    save(plots.figure_oracle_couplings(by_record, couplings, "unmeasured",
                                       "The same on the 2-span under every train and validation record as recorded, six versions"), "oracle_records")

    # ---- one hop, and how many inner iterations it takes
    cfg = config.load(config.BASELINE)
    nominal = variants.design(cfg)
    groups = metrics.node_groups(nominal.bridge, sensors.sensor_nodes(nominal.bridge, cfg.sensors), cfg.training.support_radius)
    iterations, hop = {}, {}
    for record in ("lomaprieta", "kerncounty"):
        model, run, _ = survey.shake(survey.Case(cfg, VARIANT, record, None))
        if record == "lomaprieta":
            found = verify.hop(model, run, ("lag", "extrapolated", "iterated twice"))
            window = (found["at_s"] - HOP_BEFORE_S, found["at_s"] + HOP_AFTER_S)
            save(plots.figure_hop(found["time_s"], found["truth_mm"], found["loops_mm"], window,
                                  f"One hop: joint {found['joint']} of the 2-span (variant {VARIANT}), Loma Prieta as recorded"), "hop")
            hop = {**{name: found[name] for name in ("joint", "lift_mm", "at_s", "largest_lift_mm")}, "window_s": list(window)}
        iterations[record] = {"from the lag": verify.iterations_needed(model, run, groups, "unmeasured"),
                              "from the closing carried one step on": verify.iterations_needed(model, run, groups, "unmeasured", look_ahead=True)}

    # ---- what a run costs, and package 1
    timings = {label: json.loads((RESULTS / f"timing_{DATE}" / f"{name}.json").read_text()) for label, name in TIMINGS.items()}
    kept = RESULTS / "black_box_2026-12-14"
    first_alone = train.measured_by_a_run(json.loads((kept / f"{FIRST_BLACK_BOX_ALONE}.run.json").read_text()),
                                         json.loads((kept / f"{FIRST_BLACK_BOX_ALONE}.results.json").read_text()))
    measured = {"the first\nblack box\n(CPU)": first_alone, **timings}
    projections = {label: {size: train.projected(one, **PACKAGE_1 if size == "288 windows" else SMALLER)
                           for size in ("288 windows", "192 windows")} for label, one in measured.items()}
    save(plots.figure_cost(timings, {label: of["288 windows"] for label, of in projections.items()}, BUDGET_H,
                           f"What a run costs (the baseline, stage 1), and a run of package 1 projected: "
                           f"{PACKAGE_1['windows']} windows, {PACKAGE_1['epochs']} epochs"), "cost")

    numbers = {
        "oracle": {"commit": oracle["commit"], "generated": oracle["generated"], "errors": errors, "columns": COLUMNS,
                   "of_bridge": {name: {"steps": check["steps"], "largest_motion_mm": check["largest_motion_mm"], "share_contact": check["share_contact"],
                                        "motion_rms_mm": check["motion_rms_mm"], "sensor_acceleration_rms": check["sensor_acceleration_rms"],
                                        "loops": table(check)} for name, check in by_bridge.items()},
                   "of_record": {check["record"]: {"commit": of_records["commit"], "steps": check["steps"], "largest_motion_mm": check["largest_motion_mm"],
                                                   "share_contact": check["share_contact"], "motion_rms_mm": check["motion_rms_mm"], "loops": table(check)}
                                 for check in of_records["checks"]}},
        "first_black_box": reached, "hop": hop, "variant_of_the_hop_and_the_iterations": VARIANT,
        "inner_iterations_rmse_unmeasured_mm": iterations,
        "timings": {name: {key: value for key, value in timings[label].items() if key != "config"} for label, name in TIMINGS.items()},
        "first_black_box_alone": {"run": FIRST_BLACK_BOX_ALONE, **first_alone},
        "projections": {label.replace("\n", " "): of for label, of in projections.items()},
        "package_1": PACKAGE_1, "smaller": SMALLER, "budget_h": BUDGET_H,
    }
    (out / "numbers.json").write_text(as_json(numbers))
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

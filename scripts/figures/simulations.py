"""Figures and numbers of the simulations: bridges, synthetic records, contact, time and size of data generation.

    python scripts/figures/simulations.py

Draws the long measurements from files in ``results/``, so the figures can be redrawn without
running them again (about a quarter of an hour on the machine named in the README):

    results/survey_modes_2026-12-13.json       vsgnn survey modes --out ...
    results/survey_caps_2026-12-13.json        vsgnn survey caps --cap 1.0 --cap 0.5 --cap 0.35 --cap 0.25 --cap 0.01 --out ...
    results/survey_steps_2026-12-13.json       vsgnn survey steps --out ...
    results/hardware_check_2026-12-13.json     vsgnn hardware simulation --out ...

It also reads two tables of `vsgnn intensity --out ...`: ``results/intensity_2026-12-13b.json``
and, with 50 cm² in the chords of the 1-span, ``results/intensity_2026-12-13.json``. These six
files were written with a model step of 2 ms (``model_dt`` in each), and the surveys with 10
steps in the step rule (``min_steps``). The baseline has 1.5 ms and 8 steps, so the listed
commands write other numbers today. The script reads neither the generated data set nor a
trained run.

What it computes itself takes about two minutes: the bridges at dead load, the synthetics
against their records, five versions of each record on the 2-span and one three-minute run per
mode. The last two are simulated here.

Writes to ``results/figures/simulations/``: the figures as PNG (10 inches at 160 dpi, so 1600 px
wide) and ``numbers.json``, the numbers of the analysis. Rerunning it regenerates all of them.

The script calls the package and draws. Most of what a figure shows against a limit is measured
by :mod:`vsgnn.verify`, :mod:`vsgnn.geometry.checks` and :mod:`vsgnn.survey`; the stress of every
bar and the Husid distance of every version are formed here, from `linear.bar_forces` and
`verify.husid`. Beside the package it imports ``frame_model``, which lies beside this script
(``scripts/figures/frame_model.py``): a frame model of a bridge for the frequencies of frame
against truss, since nothing in the package models bending.
"""

from __future__ import annotations

import argparse
import functools
import json
import pathlib
from typing import NamedTuple

REPO = pathlib.Path(__file__).resolve().parents[2]

import matplotlib  # noqa: E402

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Patch

import frame_model  # noqa: E402  (beside this script)
from vsgnn import bearings, config, excitation, geometry, linear, plots, records, survey, timestep, variants, verify  # noqa: E402
from vsgnn.geometry import checks, legacy  # noqa: E402

RESULTS = REPO / "results"
FOLDER = "simulations"            # the folder of this script below results/figures
DATE = "2026-12-13"

NAMES = ["1span", "2span", "3span"]
SEEDS = [0, 1, 2, 3, 4]

#: The name of the 1-span with chords of 50 cm² in `cases`, drawn for comparison. The 1-span itself has chords of 60 cm².
BEFORE = "1span 50 cm2"

#: The limit for the bar stress of the 1-span at dead load: 60 % of the yield strength of S355 [Pa].
STRESS_LIMIT = 0.60 * 355e6

#: Where the response spectra of the synthetics and of their record are compared [s], and how many versions per record.
PERIODS = np.geomspace(0.1, 3.0, 40)
WHOLE_RANGE_S = (0.1, 3.0)
N_VERSIONS = 20

#: Versions of each training record that are run on the 2-span next to their parent.
VERSIONS_ON_THE_BRIDGE = 5

#: What `plots.figure_run` shows of the 2-span: a deck node of the long span, the left stop and
#: the vertical bearing of the light right abutment.
RUN_VIEW = {"deck_node": 5, "slide_edge": 1, "force_edge": 4}


def settings(name: str, **overrides):
    return config.load(config.BASELINE, overrides={"data.geometry": name, **overrides})


def read(name: str) -> dict:
    return json.loads((RESULTS / name).read_text())


# =========================================================================== #
#  Numbers
# =========================================================================== #
class Case(NamedTuple):
    """One bridge definition, as it stands at dead load."""

    bridge: geometry.Bridge
    stream: str                        # the registered name whose settings and random streams it uses
    design: variants.Variant
    system: bearings.SupportSystem     # its support edges in mode `both`


@functools.cache
def cases() -> dict[str, Case]:
    """The three bridges by name, and the 1-span with chords of 50 cm² for comparison."""
    definitions = {BEFORE: (legacy.one_span_50cm2(), "1span"), **{name: (geometry.get(name), name) for name in NAMES}}
    found = {}
    for label, (bridge, stream) in definitions.items():
        design = variants.design(settings(stream), bridge=bridge)
        found[label] = Case(bridge, stream, design, bearings.build(design.bridge, design.values, mode="both"))
    return found


def describe(case: Case) -> dict:
    """Everything that depends on the geometry, for one bridge definition."""
    bridge, design, system = case.bridge, case.design, case.system
    rigid = variants.design(settings(case.stream, **{"bearings.substructure.enabled": False}), bridge=bridge)
    kinks = checks.kinks(checks.deck_line(bridge, system.u_static))
    spans = np.diff([bridge.nodes[support.node, 0] for support in bridge.supports])
    free = checks.zero_energy_modes(bridge)
    frame, truss = frame_model.pinned_frequencies(bridge, 3), verify.pinned_frequencies(bridge, 3)
    sag = checks.sag(bridge, system.u_static)
    forces = linear.bar_forces(bridge.nodes, bridge.members, bridge.EA, system.u_static)
    stress = forces / bridge.areas
    hardest = int(np.abs(stress).argmax())
    groups = np.array(bridge.member_groups)

    shifts = {}
    for spread in (0.10, 0.20):
        spread_cfg = settings(case.stream, **{"data.spread": spread})
        nominal = variants.design(spread_cfg, bridge=bridge)
        shifts[f"{spread:.2f}"] = [100 * variants.make(spread_cfg, seed, nominal).f1_shift for seed in SEEDS]
    many = {}
    for spring_spread in (0.10, 0.20):
        spring_cfg = settings(case.stream, **{"data.bearing_spread.pier_spring": spring_spread})
        shift = variants.frequency_shifts(spring_cfg, range(200), variants.design(spring_cfg, bridge=bridge))
        many[f"{spring_spread:.2f}"] = {"worst_percent_f1_f2_f3": (100 * np.abs(shift[:, :3]).max(axis=0)).tolist()}
    return {
        "nodes": bridge.n_nodes, "members": bridge.n_members, "mass_t": bridge.masses.sum() / 1e3,
        "steel_t": (bridge.masses.sum() - bridge.deck_mass_per_m * bridge.nodes[:, 0].max()) / 1e3,
        "areas_cm2": {group: sorted({round(1e4 * area, 6) for area in bridge.areas[groups == group]}) for group in plots.GROUP_COLOUR},
        "length_m": float(bridge.nodes[:, 0].max()), "spans_m": spans.tolist(),
        "zero_energy_modes": free.zero_modes, "fourth_eigenvalue_over_zero_ones": free.gap,
        "pinned_hz_frame": frame.tolist(), "pinned_hz_truss": truss.tolist(),
        "frame_to_truss_percent": (100 * (truss / frame - 1)).tolist(),
        "f_ref_kN": design.values.f_ref / 1e3, "f_ref_rigid_kN": rigid.values.f_ref / 1e3,
        "spring_kN_per_mm": design.values.k_spring / 1e6,
        "hz": design.frequencies_hz.tolist(),
        "f2_over_f1": float(design.frequencies_hz[1] / design.frequencies_hz[0]),
        "anchors_hz": list(design.rayleigh.anchors_hz), "anchor_rule": "f1 and 5 f1" if design.rayleigh.fallback else "modes 1 and 2",
        "alpha": design.rayleigh.alpha, "beta_ms": 1e3 * design.rayleigh.beta,
        "supports": [{"node": support.node, "role": support.role, "force_kN": vertical.f_static / 1e3,
                      "closing_mm": 1e3 * vertical.d_static, "k_lin_kN_per_mm": vertical.k_lin / 1e6,
                      "horizontal": horizontal.kind, "slide_outwards_mm": 1e3 * horizontal.d_static}
                     for support, vertical, horizontal in zip(bridge.supports, system.vertical, system.horizontal)],
        "sag_mm": 1e3 * sag, "span_over_sag": float(spans.max() / sag),
        "largest_kink_mm": float(1e3 * np.abs(kinks).max()), "kink_reversals": checks.reversals(kinks, resolve=1e-3),
        "largest_stress_MPa": checks.largest_stress(bridge, system.u_static) / 1e6,
        "largest_stress_MPa_by_group": {group: float(np.abs(stress[groups == group]).max() / 1e6) for group in plots.GROUP_COLOUR},
        "hardest_bar": {"nodes": bridge.members[hardest].tolist(), "group": bridge.member_groups[hardest],
                        "force_kN": float(forces[hardest] / 1e3)},
        "bars_above_the_stress_limit": int((np.abs(stress) > STRESS_LIMIT).sum()),
        "f1_shift_percent": shifts,
        "shift_200_seeds_by_spring_spread": many,
    }


def match_numbers(found: dict) -> dict:
    """The numbers of `verify.synthetic_match` for one record, as plain values per component."""
    numbers = {}
    in_band = (PERIODS >= verify.POUNDING_BAND_S[0]) & (PERIODS <= verify.POUNDING_BAND_S[1])
    for component, measured in found.items():
        ratio, husid = measured["spectrum_ratio"], measured["husid_difference"]
        numbers[component] = {
            "ratio_0p4_to_1p5_s": {"mean": verify.band_average(ratio, PERIODS, verify.POUNDING_BAND_S),
                                   "min": float(ratio[in_band].min()), "max": float(ratio[in_band].max())},
            "ratio_0p1_to_3_s": {"mean": verify.band_average(ratio, PERIODS, WHOLE_RANGE_S),
                                 "min": float(ratio.min()), "max": float(ratio.max())},
            "husid_mean": float(husid.mean()), "husid_worst": float(husid.max()),
            "husid_versions_above_0p1": int((husid > 0.1).sum())}
    return numbers


def synthetics_on_the_two_span() -> dict:
    """Each training record and a few synthetic versions of it (event 0) on the design 2-span,
    mode `both`, with the envelope imposed and the record's vertical peak: one row
    of `records.measure_one` each, without the wall time."""
    cfg = settings("2span")

    def row(record):
        found = records.measure_one(cfg, record)
        del found["wall_s"]                              # no timings: the file stays the same on a rerun
        return found

    found = {}
    for name in cfg.data.train_records:
        parent = records.load(name, cfg.data)
        found[name] = {"record": row(parent),
                       "versions": [row(excitation.synthetic(parent, cfg.excitation, version, event=0))
                                    for version in range(VERSIONS_ON_THE_BRIDGE)]}
    return found


def hand_calcs() -> dict:
    """The linear hand calc of the contact durations per support of every design bridge, with its
    range over the five variants, and the impact formula at three landing speeds."""
    found = {}
    for name in NAMES:
        cfg = settings(name)
        design = variants.design(cfg)
        built = [timestep.contact_durations(variant) for variant in variants.all_variants(cfg)]
        rows = timestep.contact_durations(design)
        for k, (row, landing) in enumerate(zip(rows, timestep.landing_durations(design, speeds=[0.3, 1.0, 2.0]))):
            row["touchdown_s_over_the_variants"] = [min(v[k]["touchdown_s"] for v in built), max(v[k]["touchdown_s"] for v in built)]
            row["landing"] = landing
        found[name] = {"f_ref_kN": design.values.f_ref / 1e3, "supports": rows}
    return found


def husid_curves(cfg) -> dict:
    """The normalised Husid curve of every training record and of 20 versions of it, per
    component, with the largest distance of each version."""
    found = {}
    for name in cfg.data.train_records:
        parent = records.load(name, cfg.data)
        versions = [excitation.synthetic(parent, cfg.excitation, version, event=0) for version in range(N_VERSIONS)]
        found[name] = {"dt": parent.dt}
        for component, series in parent.components.items():
            of_record = verify.husid(series)
            of_versions = [verify.husid(version.components[component]) for version in versions]
            found[name][component] = {"record": of_record, "versions": of_versions,
                                      "distance": [float(np.abs(curve - of_record).max()) for curve in of_versions]}
    return found


def vertical_peaks(cfg) -> dict:
    """The vertical peak of 20 versions of every training record, scaled by the intensity rule at
    the model step: as applied, and what it would be with one factor for both components."""
    found = {}
    for name in cfg.data.train_records:
        parent = records.load(name, cfg.data)
        motions = [records.at_intensity(excitation.synthetic(parent, cfg.excitation, version, event=0), cfg)
                   for version in range(N_VERSIONS)]
        found[name] = {"record": records.at_intensity(parent, cfg).pga_v_g,
                       "applied": [motion.pga_v_g for motion in motions],
                       "second_factor": [motion.scale_v_parent for motion in motions],
                       "with_one_factor": [motion.pga_v_g / (motion.scale_v_parent * motion.scale_v) for motion in motions]}
    return found


# =========================================================================== #
#  Figures
# =========================================================================== #


def bridge_rows(rows, width=10.0, side=0.08, title=0.42, ticks=0.30, legend=0.55, between=0.25):
    """A figure of stacked rows of drawings in true proportions: one metre is as long upwards as
    sideways, in every panel. ``rows`` is a list of rows, a row a list of ``(xlim, ylim)``, one
    per panel; the panels of a row share its width. Returns the figure and the axes row by row.
    ``title``, ``ticks`` and ``legend`` are the inches kept free above and below each row and at
    the bottom of the figure."""
    panel_width = [(width - 2 * side - between * (len(panels) - 1)) / len(panels) for panels in rows]
    heights = [max(w * (ylim[1] - ylim[0]) / (xlim[1] - xlim[0]) for xlim, ylim in panels)
               for panels, w in zip(rows, panel_width)]
    total = sum(heights) + len(rows) * (title + ticks) + legend
    fig = plt.figure(figsize=(width, total))
    axes, top = [], total
    for panels, w, height in zip(rows, panel_width, heights):
        top -= title
        row = []
        for column, (xlim, ylim) in enumerate(panels):
            ax = fig.add_axes([(side + column * (w + between)) / width, (top - height) / total, w / width, height / total])
            ax.set_xlim(*xlim)
            ax.set_ylim(*ylim)
            ax.set_aspect("equal")
            ax.set_autoscale_on(False)
            row.append(ax)
        axes.append(row)
        top -= height + ticks
    return fig, axes


def figure_bar_stress():
    """The bars of the 52.4 m 1-span at dead load against the stress limit, with its chords of
    60 cm². Above: every bar coloured by its stress as a share of the limit. Below: the stress
    of every bar where it sits along the bridge, tension up and compression down, and as a
    hollow ring what the same bar carries with 50 cm² in the chords."""
    def stress_of(case):
        return linear.bar_forces(case.bridge.nodes, case.bridge.members, case.bridge.EA, case.system.u_static) / case.bridge.areas / 1e6

    case = cases()["1span"]
    bridge = case.bridge
    stress, before = stress_of(case), stress_of(cases()[BEFORE])                         # [MPa]
    limit = STRESS_LIMIT / 1e6
    ramp = LinearSegmentedColormap.from_list("stress", ["#d6e6f8", "#0d4a94"])
    x_range = (-3.0, 55.4)

    below = 3.9                                          # inches under the drawing: the scale and the chart
    fig, ((drawing,),) = bridge_rows([[(x_range, (-3.4, 8.4))]], title=0.68, ticks=0.0, legend=below)
    height = fig.get_size_inches()[1]
    for (i, j), value, area in zip(bridge.members, stress, bridge.areas):
        beyond = abs(value) > limit
        drawing.plot(bridge.nodes[[i, j], 0], bridge.nodes[[i, j], 1], color=plots.ORANGE if beyond else ramp(abs(value) / limit),
                     lw=3.6 if area > 0.0055 else 2.4, solid_capstyle="round", zorder=3 if beyond else 2)
    hardest = int(np.abs(stress).argmax())
    x, y = bridge.nodes[bridge.members[hardest]].mean(axis=0)
    drawing.text(x, y - 0.55, f"{abs(stress[hardest]):.0f} MPa", ha="center", va="top", fontsize=8, color=plots.INK)
    plots.draw_supports(drawing, bridge, drop=1.6, size=7)
    drawing.axis("off")
    n_beyond, n_before = int((np.abs(stress) > limit).sum()), int((np.abs(before) > limit).sum())
    fig.suptitle(f"52.4 m 1-span under its own weight, chords of 60 cm²: {n_beyond} of {len(stress)} bars beyond {limit:.0f} MPa, "
                 f"the largest at {np.abs(stress).max():.0f} MPa", x=0.012, ha="left", fontsize=10, fontweight="bold")
    fig.text(0.012, 1 - 0.50 / height, f"With 50 cm² in the chords: {n_before} bars beyond the limit, the largest at {np.abs(before).max():.0f} MPa.",
             ha="left", va="top", fontsize=9, color=plots.MUTED)

    scale = fig.add_axes([0.30, (below - 0.42) / height, 0.28, 0.13 / height])
    scale.imshow(np.linspace(0, 1, 256)[None, :], aspect="auto", cmap=ramp, extent=(0, limit, 0, 1))
    scale.set_yticks([])
    scale.set_xticks([0, 50, 100, 150, 200])
    scale.tick_params(labelsize=7.5, pad=1)
    scale.grid(False)
    for side in scale.spines.values():
        side.set_visible(False)
    fig.text(0.295, (below - 0.355) / height, "bar stress [MPa]", ha="right", va="center", fontsize=8, color=plots.MUTED)
    fig.text(0.60, (below - 0.355) / height, "thick lines: the chord bars of 60 cm²; thin: the web of 50 cm²", ha="left", va="center",
             fontsize=8, color=plots.MUTED)

    along = fig.add_axes([0.085, 0.55 / height, 0.885, (below - 1.45) / height])
    along.axhspan(-limit, limit, color=plots.GRID, lw=0, alpha=0.55)
    for sign in (-1, 1):
        along.axhline(sign * limit, color=plots.INK, lw=1.0, ls=(0, (4, 3)))
    along.axhline(0.0, color=plots.AXIS, lw=0.8)
    middle = bridge.nodes[bridge.members].mean(axis=1)[:, 0]
    groups = np.array(bridge.member_groups)
    for group, colour in plots.GROUP_COLOUR.items():
        chosen = groups == group
        along.plot(middle[chosen], before[chosen], marker="o", ms=6.5, mfc="none", mec=colour, mew=1.0, ls="none", alpha=0.75)
        along.plot(middle[chosen], stress[chosen], color=colour, label=plots.GROUP_LABEL[group], **plots.DOT)
    along.plot([], [], marker="o", ms=6.5, mfc="none", mec=plots.MUTED, mew=1.0, ls="none", label="the same bar with 50 cm² in the chords")
    along.plot([], [], color=plots.INK, lw=1.0, ls=(0, (4, 3)), label=f"limit ±{limit:.0f} MPa: 60 % of the yield strength of S355")
    along.set_xlim(*x_range)
    along.set_ylim(-300, 400)
    along.set_yticks([-300, -200, -100, 0, 100, 200, 300])
    along.set_xlabel("middle of the bar along the bridge [m]")
    along.set_ylabel("bar stress [MPa]\ntension up, compression down")
    along.legend(loc="upper left", ncol=3)
    return fig


def figure_husid(curves: dict):
    """How the energy of a motion arrives over time: the normalised Husid curve of every training
    record, and of 20 synthetic versions of it with the envelope imposed. The grey band is
    0.1 on either side of the record's curve, the limit for the mean distance of the versions."""
    names = list(curves)
    fig, axes = plt.subplots(2, len(names), figsize=(10, 5.2), sharey=True, constrained_layout=True)
    for column, name in enumerate(names):
        for row, component in enumerate(("horizontal", "vertical")):
            ax, found = axes[row, column], curves[name][component]
            time = np.arange(len(found["record"])) * curves[name]["dt"]
            ax.fill_between(time, found["record"] - 0.1, found["record"] + 0.1, color=plots.GRID, lw=0)
            for curve in found["versions"]:
                ax.plot(time, curve, color=plots.BLUE, lw=0.6, alpha=0.55)
            ax.plot(time, found["record"], color=plots.INK, lw=1.6)
            distance = np.array(found["distance"])
            ax.text(0.97, 0.06, f"distance: mean {distance.mean():.3f}\nlargest {distance.max():.3f}", transform=ax.transAxes,
                    ha="right", va="bottom", fontsize=8, color=plots.MUTED)
            ax.set_xlim(0, time[-1])
            ax.set_ylim(-0.02, 1.02)
            if row == 0:
                ax.set_title(plots.RECORD_TITLE[name], fontsize=9.5)
            else:
                ax.set_xlabel("time [s]")
            if column == 0:
                ax.set_ylabel(f"{component}\nshare of the energy arrived")
    fig.legend(handles=[Line2D([], [], color=plots.INK, lw=1.6, label="the record"),
                        Line2D([], [], color=plots.BLUE, lw=0.8, label=f"{N_VERSIONS} synthetic versions"),
                        Patch(facecolor=plots.GRID, label="the record ± 0.1")],
               loc="outside lower center", ncol=3)
    return fig


def figure_vertical_peaks(peaks: dict, caps_tried):
    """The vertical peak of 20 versions of each training record, scaled by the intensity rule.
    Rings: with one factor for both components. Dots: as applied, where a second factor on the
    vertical puts its peak on the record's own (the bar)."""
    names = list(peaks)
    fig, ax = plt.subplots(figsize=(10, 3.6), constrained_layout=True)
    for x, name in enumerate(names):
        found = peaks[name]
        spread = np.linspace(-0.30, 0.30, len(found["applied"]))
        ax.plot(x + spread, found["with_one_factor"], marker="o", ms=6, mfc="none", mec=plots.MUTED, mew=1.0, ls="none")
        ax.plot(x + spread, found["applied"], color=plots.BLUE, marker="o", ms=5.5, mec="white", mew=1.0, ls="none")
        ax.plot([x - 0.38, x + 0.38], [found["record"]] * 2, color=plots.INK, lw=1.6, zorder=1)
        ax.text(x + 0.40, found["record"], f" {found['record']:.2f} g", va="center", fontsize=8, color=plots.INK)
    for cap in caps_tried:
        if 0.2 < cap < 0.8:
            ax.axhline(cap, color=plots.ORANGE, lw=0.9, ls=(0, (4, 3)))
            ax.text(-0.52, cap, f"cap {cap:g} g ", ha="left", va="bottom", fontsize=8, color=plots.ORANGE)
    ax.set_xticks(range(len(names)))
    ax.set_xticklabels([plots.RECORD_TITLE[name] for name in names])
    ax.set_xlim(-0.55, len(names) - 0.3)
    ax.set_ylim(0.2, 0.8)
    ax.set_ylabel("vertical peak [g]\nat a horizontal peak of 0.70 g")
    ax.grid(axis="x", visible=False)
    ax.legend(handles=[Line2D([], [], color=plots.INK, lw=1.6, label="the record"),
                       Line2D([], [], color=plots.BLUE, marker="o", ms=5.5, mec="white", mew=1.0, ls="none",
                              label=f"{N_VERSIONS} versions as applied"),
                       Line2D([], [], marker="o", ms=6, mfc="none", mec=plots.MUTED, mew=1.0, ls="none",
                              label="the same versions with one factor for both components")],
              loc="upper left", ncol=3)
    return fig


def figure_synthetics_on_the_two_span(found):
    """What five synthetic versions of each training record do to the design 2-span, next to
    what the record itself does (envelope imposed, the record's vertical peak)."""
    quantities = [("share_uplift", "Steps with a bearing lifted [%]", 100.0), ("max_lift_mm", "Largest lift [mm]", 1.0),
                  ("share_pounding", "Steps with a stop closed [%]", 100.0), ("pga_v_g", "Vertical peak [g]", 1.0)]
    names = list(found)
    fig, axes = plt.subplots(1, 4, figsize=(10, 3.4), constrained_layout=True)
    for ax, (key, title, factor) in zip(axes, quantities):
        for x, name in enumerate(names):
            versions = [factor * row[key] for row in found[name]["versions"]]
            ax.plot(x + np.linspace(-0.2, 0.2, len(versions)), versions, color=plots.BLUE, marker="o", ms=5.5, mec="white", mew=1.0, ls="none")
            ax.plot([x], [np.mean(versions)], color=plots.BLUE, marker="_", ms=22, mew=1.6, ls="none")
            ax.plot([x], [factor * found[name]["record"][key]], color=plots.INK, marker="_", ms=30, mew=2.2, ls="none", zorder=1)
        ax.set_title(title, fontsize=9)
        ax.set_xticks(range(len(names)))
        ax.set_xticklabels([plots.RECORD_TITLE[name] for name in names], rotation=25, ha="right")
        ax.set_xlim(-0.6, len(names) - 0.4)
        ax.set_ylim(0.0, 1.08 * ax.get_ylim()[1])
        ax.grid(axis="x", visible=False)
    fig.legend(handles=[Line2D([], [], color=plots.INK, marker="_", ms=18, mew=2.2, ls="none", label="the record"),
                        Line2D([], [], color=plots.BLUE, marker="o", ms=5.5, mec="white", mew=1.0, ls="none",
                               label=f"{VERSIONS_ON_THE_BRIDGE} synthetic versions"),
                        Line2D([], [], color=plots.BLUE, marker="_", ms=14, mew=1.6, ls="none", label="their mean")],
               loc="outside lower center", ncol=3)
    return fig


def figure_throughput(section: dict, machine: dict):
    """The hardware check: simulated minutes per minute of wall time against the number of
    processes, for a batch of three-minute runs that are simulated and written."""
    found = section["throughput"]
    processes = [entry["processes"] for entry in found]
    rate = [entry["simulated_min_per_wall_min"] for entry in found]
    fig, ax = plt.subplots(figsize=(10, 3.5), constrained_layout=True)
    ax.plot([0, max(processes)], [0, rate[0] / processes[0] * max(processes)], color=plots.AXIS, lw=1.0, ls=(0, (4, 3)))
    ax.text(max(processes), rate[0] / processes[0] * max(processes), "as fast as one process, times the count ", ha="right", va="bottom",
            fontsize=8, color=plots.MUTED)
    ax.plot(processes, rate, color=plots.BLUE, lw=1.6, **{**plots.DOT, "ls": "-"})
    for count, value in zip(processes, rate):
        ax.text(count, value + 0.035 * max(rate), f"{value:.0f}", ha="center", va="bottom", fontsize=8.5, color=plots.INK)
    ax.axvline(machine["performance_cores"], color=plots.ORANGE, lw=0.9, ls=(0, (2, 3)))
    ax.text(machine["performance_cores"] + 0.1, 0.04 * max(rate), f"{machine['performance_cores']} performance cores", fontsize=8,
            color=plots.ORANGE, va="bottom")
    ax.set_xticks(processes)
    ax.set_xlim(0, max(processes) + 0.6)
    ax.set_ylim(0, 1.18 * max(max(rate), rate[0] / processes[0] * max(processes)))
    ax.set_xlabel("processes, one OpenSees model each")
    ax.set_ylabel("simulated minutes\nper minute of wall time")
    return fig


def figure_storage(section: dict):
    """The hardware check: the size of the data set of the config at each measured model step, by
    geometry, against what is free on the disk and what `storage.min_free_gb` lets it use."""
    found = section["projection"]
    fig, ax = plt.subplots(figsize=(10, 3.9), constrained_layout=True)
    at = np.arange(len(found))
    bottom = np.zeros(len(found))
    for name in section["projected_geometries"]:
        size = np.array([entry["bytes_by_geometry"][name] / 1e9 for entry in found])
        ax.bar(at, size, bottom=bottom, width=0.5, color=plots.BRIDGE_COLOUR[name], edgecolor="white", lw=1.5, label=plots.BRIDGE_TITLE[name])
        bottom += size
    for x, entry in zip(at, found):
        ax.text(x, bottom[x] + 8, f"{entry['bytes'] / 1e9:.0f} GB\n{entry['wall_h']:.1f} h to generate", ha="center", va="bottom",
                fontsize=8.5, color=plots.INK)
    free, available = section["free_bytes"] / 1e9, found[0]["available_bytes"] / 1e9
    for value, text, style in ((free, f"free now: {free:.0f} GB", "-"),
                               (available, f"usable: {available:.0f} GB ({section['min_free_gb']:.0f} GB stay free)", (0, (4, 3)))):
        ax.axhline(value, color=plots.INK, lw=1.0, ls=style)
        ax.text(len(found) - 0.52, value + 6, text, ha="right", va="bottom", fontsize=8, color=plots.MUTED)
    ax.set_xticks(at)
    ax.set_xticklabels([f"model step {1e3 * entry['dt']:g} ms" for entry in found])
    ax.set_xlim(-0.5, len(found) - 0.5)
    ax.set_ylim(0, 1.12 * max(free, bottom.max()))
    ax.set_ylabel("size of the planned data set [GB]")
    ax.set_axisbelow(True)
    ax.grid(axis="x", visible=False)
    ax.legend(loc="upper left", ncol=3)
    return fig


# =========================================================================== #
#  The analysis
# =========================================================================== #
def make(out: pathlib.Path) -> None:
    def save(fig, name):
        fig.savefig(out / f"{name}.png", dpi=160)
        plt.close(fig)
        print(f"  {name}.png")

    cfg = settings("2span")
    numbers = {"bridges": {label: describe(case) for label, case in cases().items()}}


    # the chords of the 1-span
    save(figure_bar_stress(), "one_span_bar_stress")
    now, before = read("intensity_2026-12-13b.json"), read("intensity_2026-12-13.json")
    compared = ("share_uplift", "share_pounding", "share_contact", "uplift_events", "max_lift_mm", "hard_landings",
                "min_steps_hard_landing", "peak_bearing_force_f_ref")
    numbers["intensity"] = {
        "table": "results/intensity_2026-12-13b.json", "commit": now["commit"],
        "table_before": "results/intensity_2026-12-13.json", "commit_before": before["commit"],
        "one_span": [{"record": new["record"], **{f"{key}_before": old[key] for key in compared}, **{key: new[key] for key in compared}}
                     for old, new in zip(before["runs"], now["runs"]) if new["geometry"] == "1span"],
        "pooled_over_the_five_records": {name: survey.pooled_shares([row for row in now["runs"] if row["geometry"] == name]) for name in NAMES},
        "one_span_pooled_before": survey.pooled_shares([row for row in before["runs"] if row["geometry"] == "1span"]),
        "other_bridges_unchanged": all(all(old[key] == new[key] for key in old if key != "wall_s")
                                       for old, new in zip(before["runs"], now["runs"]) if new["geometry"] != "1span"),
    }

    # the synthetics on the baseline
    numbers["synthetics"] = {name: match_numbers(verify.synthetic_match(records.load(name, cfg.data), cfg.excitation, N_VERSIONS, PERIODS))
                             for name in cfg.data.train_records}
    save(figure_husid(husid_curves(cfg)), "synthetics_husid")
    peaks = vertical_peaks(cfg)
    numbers["vertical_peaks_g"] = peaks
    caps = read(f"survey_caps_{DATE}.json")
    save(figure_vertical_peaks(peaks, list(dict.fromkeys(group["pga_v_cap_g"] for group in caps["groups"]))), "synthetics_vertical_peaks")
    numbers["synthetics_on_the_2span"] = synthetics_on_the_two_span()
    save(figure_synthetics_on_the_two_span(numbers["synthetics_on_the_2span"]), "synthetics_on_the_2span")

    # hand calcs
    numbers["hand_calcs"] = hand_calcs()

    # one run per mode, the modes, the cap and the step
    for mode in bearings.NONLINEAR_MODES:
        case = survey.Case(settings("2span", **{"data.mode": mode}), None, "elcentro", 0)
        model, run, _strung = survey.shake(case)
        save(plots.figure_run(model, run, title=f"2-span, mode {mode}: version 0 of the three-minute run made from El Centro, design bridge",
                              **RUN_VIEW), f"run_mode_{mode}")
    modes = read(f"survey_modes_{DATE}.json")
    save(plots.figure_modes(modes), "modes_contact_share")
    save(plots.figure_vertical_cap(caps), "vertical_cap")
    steps = read(f"survey_steps_{DATE}.json")
    save(plots.figure_hard_landings(steps), "hard_landings")
    numbers["surveys"] = {name: {"file": f"results/survey_{name}_{DATE}.json", "commit": report["commit"], "runs": report["runs"]}
                          for name, report in (("modes", modes), ("caps", caps), ("steps", steps))}

    # the hardware check: time and size of data generation
    check = read(f"hardware_check_{DATE}.json")
    save(figure_throughput(check["simulation"], check["machine"]), "hardware_throughput")
    save(figure_storage(check["simulation"]), "hardware_storage")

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

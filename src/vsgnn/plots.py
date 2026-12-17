"""Drawing helpers shared by the notebooks and the scripts in ``scripts/figures/``.

Drawing: the numbers a figure shows are measured by the rest of the package, which the caller
calls or, for a response spectrum, an envelope or a normalised value, the figure itself.
Each ``figure_*`` function returns a matplotlib figure and leaves saving or showing it to the caller.
What a figure shows of a long event (which stretch, which joints, which bearings) is chosen here
too, by functions of their own, so that a figure script and a notebook show the same.

Colour: three categorical slots in a fixed order, which stay apart for colour-blind readers, and
neutral inks for everything that is not a series. A bridge keeps its colour in every figure.
"""

from __future__ import annotations

import pathlib
import textwrap
from typing import NamedTuple, Sequence

import matplotlib.pyplot as plt
import numpy as np
from matplotlib import animation
from matplotlib.collections import LineCollection
from matplotlib.lines import Line2D
from matplotlib.patches import Patch, Rectangle
from matplotlib.ticker import FuncFormatter, NullFormatter

from vsgnn import bearings, contacts, dataset, excitation, linear, sensors, survey, verify

BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
#: A fourth colour, for the bridges that are only tested on (the two symmetric 2-spans): the reddish purple that goes with a blue, an orange and a
#: bluish green in the Okabe-Ito set, which the three above are close to. A bridge is always named in words beside it.
PINK = "#cc79a7"
INK, MUTED, GRID, AXIS, QUIET = "#191919", "#666666", "#e7e7e7", "#c2c2c2", "#b5b5b5"

#: The colour of each bridge, wherever bridges are compared.
BRIDGE_COLOUR = {"1span": BLUE, "2span": ORANGE, "3span": AQUA, "2span_sym_lens": PINK, "2span_sym_haunch": PINK}

#: Member groups. "diagonal" holds every web member, verticals included.
GROUP_COLOUR = {"bottom_chord": BLUE, "top_chord": ORANGE, "diagonal": AQUA}
GROUP_LABEL = {"bottom_chord": "bottom chord", "top_chord": "top chord", "diagonal": "web (diagonals and verticals)"}

#: The horizontal support edge of a support, by kind.
EDGE_COLOUR = {"stop": ORANGE, "spring": BLUE, "free": QUIET}

#: A dot with a white ring, so that overlapping dots stay apart.
DOT = dict(marker="o", ms=7, mec="white", mew=1.5, ls="none")


def use_style() -> None:
    """The look of every figure: light, thin marks, a quiet grid, titles on the left."""
    plt.rcParams.update({
        "figure.dpi": 110, "savefig.dpi": 160, "figure.facecolor": "white", "axes.facecolor": "white",
        "font.family": "sans-serif", "font.size": 9, "text.color": INK,
        "axes.edgecolor": AXIS, "axes.linewidth": 0.8, "axes.labelcolor": MUTED,
        "axes.titlesize": 10, "axes.titleweight": "bold", "axes.titlelocation": "left",
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "grid.linestyle": "-",
        "xtick.color": MUTED, "ytick.color": MUTED, "xtick.major.size": 0, "ytick.major.size": 0,
        "lines.linewidth": 1.8, "lines.solid_capstyle": "round",
        "legend.frameon": False, "legend.fontsize": 8,
    })


# =========================================================================== #
#  Bridges
# =========================================================================== #
def draw_truss(ax, bridge, nodes=None, colour=None, lw=1.6, zorder=2) -> None:
    """Every member as a line, coloured by its group unless one colour is given. ``nodes``
    replaces the node positions, for a deflected shape or a mode."""
    nodes = bridge.nodes if nodes is None else nodes
    for (i, j), group in zip(bridge.members, bridge.member_groups):
        ax.plot(nodes[[i, j], 0], nodes[[i, j], 1], color=colour or GROUP_COLOUR[group], lw=lw, zorder=zorder)


def draw_supports(ax, bridge, drop=1.0, size=8) -> None:
    """A triangle below every abutment and a square below every pier."""
    for support in bridge.supports:
        x, y = bridge.nodes[support.node]
        ax.plot(x, y - drop, marker="^" if support.role == "abutment" else "s", ms=size, color=INK,
                mec="white", mew=1.5, ls="none", zorder=3)


def draw_bearing_nodes(ax, bridge, edges, offset=1.5, size=6) -> None:
    """The two bearing nodes of every support: one below it for the vertical edge, and one
    beside it for the horizontal edge, coloured by what that edge is (stop, spring or free). The
    one beside sits where the edge direction says: on the outside at an abutment."""
    for edge in edges:
        x, y = bridge.nodes[edge.node]
        if edge.axis == "vertical":
            ax.plot(x, y - offset, marker="o", ms=size, color=INK, mec="white", mew=1.2, ls="none", zorder=4)
        else:
            ax.plot(x - offset * edge.direction[0], y, marker="D", ms=size, color=EDGE_COLOUR[edge.kind],
                    mec="white", mew=1.2, ls="none", zorder=4)


def bare(ax, bridge=None) -> None:
    """Axes for a drawing of a bridge: no grid, no y axis, and the supports as x ticks."""
    ax.grid(False)
    ax.set_yticks([])
    ax.spines["left"].set_visible(False)
    if bridge is not None:
        at = [bridge.nodes[support.node, 0] for support in bridge.supports]
        ax.set_xticks(at)
        ax.set_xticklabels([f"{x:.1f} m" for x in at])


# =========================================================================== #
#  A run
# =========================================================================== #
def contact_strip(ax, time, active, row: float, colour, height: float = 0.6) -> None:
    """Mark where the boolean history ``active`` is True as bars on the line ``y = row``, drawn
    over the grid: a grid line across the bars would read as two rows of them."""
    dt = time[1] - time[0]
    ax.broken_barh([(time[start], length * dt) for start, length in contacts.stretches(np.asarray(active, dtype=bool))],
                   (row - height / 2, height), facecolors=colour, linewidth=0, zorder=3)


def figure_run(model, run, deck_node: int, slide_edge: int, force_edge: int, title: str, window=None):
    """One run at a glance, on a shared time axis: the ground motion, a deck displacement, the
    slide at a stop, the force of one bearing, and when each bearing was lifted or each stop closed.

    ``deck_node`` is the node whose vertical displacement is drawn, ``slide_edge`` the stop whose
    closing is drawn against its gap, ``force_edge`` the bearing whose force is drawn. In a mode
    without stops the slide is drawn without a gap, and the last panel lists the bearings that
    can lift and the stops that the mode of the model has.
    """
    g = linear.G
    edges = model.system.edges
    time = run.time
    keep = slice(None) if window is None else slice(int(window[0] / run.dt), int(window[1] / run.dt) + 1)
    fig, axes = plt.subplots(5, 1, figsize=(10, 8.6), sharex=True, constrained_layout=True,
                             gridspec_kw={"height_ratios": [1, 1, 1, 1, 0.9]})

    ax = axes[0]
    ax.plot(time[keep], run.ground[keep, 0] / g, color=BLUE, lw=0.8, label="horizontal")
    ax.plot(time[keep], run.ground[keep, 1] / g, color=ORANGE, lw=0.8, label="vertical")
    ax.set_ylabel("ground\nacceleration [g]")
    ax.set_title(title)
    ax.legend(loc="upper right", ncol=2)

    ax = axes[1]
    rise = 1e3 * (run.disp[keep, deck_node, 1] - run.u_static[deck_node, 1])
    ax.plot(time[keep], rise, color=BLUE, lw=0.9)
    ax.set_ylabel(f"node {deck_node}: up from\nthe dead-load position [mm]")

    ax = axes[2]
    stop = edges[slide_edge]
    slide = 1e3 * (run.closing[keep, slide_edge] - stop.d_static)
    ax.plot(time[keep], slide, color=BLUE, lw=0.9)
    if stop.kind == "stop":
        ax.axhline(1e3 * stop.gap, color=ORANGE, lw=0.9, ls=(0, (4, 3)))
        ax.text(0.005, 1e3 * stop.gap, f" gap {1e3 * stop.gap:.0f} mm: the stop closes above this line",
                transform=ax.get_yaxis_transform(), color=MUTED, fontsize=8, va="bottom")
        ax.set_ylabel(f"node {stop.node}: slide towards\nits stop [mm]")
    else:
        ax.text(0.005, 0.96, f" no stop in mode {model.mode}", transform=ax.transAxes, color=MUTED, fontsize=8, va="top")
        ax.set_ylabel(f"node {stop.node}: slide\noutwards [mm]")

    ax = axes[3]
    bearing = edges[force_edge]
    ax.plot(time[keep], run.force[keep, force_edge] / 1e3, color=BLUE, lw=0.9)
    ax.axhline(bearing.f_static / 1e3, color=AXIS, lw=0.9)
    ax.text(0.005, bearing.f_static / 1e3, f" at rest {bearing.f_static / 1e3:,.0f} kN", transform=ax.get_yaxis_transform(),
            color=MUTED, fontsize=8, va="bottom")
    ax.set_ylabel(f"node {bearing.node}: force of the\nvertical bearing [kN]")

    ax = axes[4]
    rows, labels = [], []
    for k, edge in enumerate(edges):
        if edge.kind == "elastomer":
            active, colour, label = run.state[keep, k] == bearings.LIFTED, BLUE, f"node {edge.node} lifted"
        elif edge.kind == "stop":
            active, colour, label = run.state[keep, k] == bearings.CLOSED, ORANGE, f"node {edge.node} stop closed"
        else:
            continue
        contact_strip(ax, time[keep], active, len(rows), colour)
        rows.append(len(rows))
        labels.append(label)
    ax.set_yticks(rows)
    ax.set_yticklabels(labels)
    ax.set_ylim(len(rows) - 0.4, -0.6)
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("time [s]")
    ax.set_xlim(time[keep][0], time[keep][-1])
    return fig


def figure_force_against_closing(model, run, vertical_edge: int, stop_edge: int):
    """What the bearings did against what their laws say: every recorded (closing, force) pair of
    one vertical bearing and of one stop as a dot, on top of its law as a line."""
    edges = model.system.edges
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6), constrained_layout=True)
    for ax, k, what in zip(axes, (vertical_edge, stop_edge), ("vertical bearing", "stop")):
        edge = edges[k]
        d = run.closing[:, k]
        grid = np.linspace(d.min() - 1e-3, d.max() + 1e-3, 800)
        ax.plot(1e3 * (grid - edge.d_static), edge.force(grid) / 1e3, color=ORANGE, lw=2.2, label="the law")
        ax.plot(1e3 * (d - edge.d_static), run.force[:, k] / 1e3, color=BLUE, marker="o", ms=2.2, ls="none",
                label="recorded, one dot per step")
        ax.plot(0.0, edge.f_static / 1e3, color=INK, **DOT)
        ax.annotate("dead load", (0.0, edge.f_static / 1e3), xytext=(6, 8), textcoords="offset points",
                    color=MUTED, fontsize=8)
        ax.set_title(f"Node {edge.node}: {what}")
        ax.set_xlabel("closing from the dead-load position [mm]" + ("  (negative: lifted)" if what != "stop" else ""))
        ax.set_ylabel("force on the support node [kN]")
        ax.legend(loc="upper left")
    return fig


def figure_intensity(rows, earlier=None, safeguard=None, earlier_geometry="2span",
                     earlier_label="reference values"):
    """What each record, scaled by the intensity rule, does to each bridge, one group of bars
    per record: the share of steps with a bearing lifted, the uplift events and the largest
    lift; the share of steps with a stop closed, the pounding events, and the share of steps
    with either. ``earlier`` maps a record to reference numbers for the bridge
    ``earlier_geometry``, in the units of ``rows``, drawn as black ticks on the bars of that
    bridge where it has them and named ``earlier_label`` in the legend. ``safeguard`` is the
    smallest contact share that is accepted, drawn as a line on the last panel."""
    quantities = [("share_uplift", "Steps with a bearing lifted [%]", 100.0),
                  ("uplift_events", "Uplift events", 1.0),
                  ("max_lift_mm", "Largest lift [mm]", 1.0),
                  ("share_pounding", "Steps with a stop closed [%]", 100.0),
                  ("pounding_events", "Pounding events", 1.0),
                  ("share_contact", "Steps with either [%]", 100.0)]
    names = list(dict.fromkeys(row["record"] for row in rows))
    geometries = list(dict.fromkeys(row["geometry"] for row in rows))
    value = {(row["geometry"], row["record"]): row for row in rows}
    width = 0.8 / len(geometries)
    fig, axes = plt.subplots(2, 3, figsize=(10, 6.2), constrained_layout=True)
    for ax, (key, title, factor) in zip(axes.ravel(), quantities):
        for g, geometry in enumerate(geometries):
            x = np.arange(len(names)) - 0.4 + (g + 0.5) * width
            ax.bar(x, [factor * value[geometry, name][key] for name in names], width=width * 0.86,
                   color=BRIDGE_COLOUR[geometry], label=geometry)
            if earlier and geometry == earlier_geometry:
                known = [(xi, factor * earlier[name][key]) for xi, name in zip(x, names)
                         if name in earlier and key in earlier[name]]
                if known:
                    ax.plot([xi for xi, _ in known], [v for _, v in known], color=INK, marker="_", ms=11, mew=2.0,
                            ls="none", label=earlier_label)
        ax.set_title(title)
        ax.set_xticks(range(len(names)))
        ax.set_xticklabels(names, rotation=25, ha="right")
        ax.grid(axis="x", visible=False)
    if safeguard is not None:
        axes[1, 2].axhline(100 * safeguard, color=INK, lw=1.0, ls=(0, (4, 3)))
        axes[1, 2].set_title(f"With either [%]  (dashed: safeguard {100 * safeguard:.0f} %)")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    order = sorted(range(len(labels)), key=lambda k: labels[k] == earlier_label)           # bridges first
    fig.legend([handles[k] for k in order], [labels[k] for k in order], loc="outside lower center", ncol=4)
    return fig


# =========================================================================== #
#  Synthetic records
# =========================================================================== #
def figure_synthetics(parent, versions, settings, periods, mean_ratio, n_versions: int):
    """A training record and two synthetic versions of it, as stored at 5 ms and
    before the intensity rule scales them. One row per component, three views each: the three
    motions over time, their response spectra with the mean over many versions, and their
    smoothed envelopes.

    ``versions`` are the two synthetic records, ``settings`` the ``excitation`` group of the
    config (for the window of the envelope), ``periods`` [s] where the spectra are drawn, and
    ``mean_ratio`` the mean spectrum ratio of ``n_versions`` versions per component, as
    :func:`vsgnn.verify.synthetic_match` gives it.
    """
    colours = [BLUE, ORANGE, AQUA]
    labels = ["the record"] + [f"synthetic version {made.realisation[0]}" for made in versions]
    time = np.arange(len(parent.horizontal)) * parent.dt
    low, high = verify.POUNDING_BAND_S
    fig = plt.figure(figsize=(10, 7.4), constrained_layout=True)
    outer = fig.add_gridspec(2, 3, width_ratios=[1.45, 1.0, 1.0])
    for row, (component, series_of_the_parent) in enumerate(parent.components.items()):
        series = [series_of_the_parent] + [made.components[component] for made in versions]
        top = np.abs(series).max()

        stacked = outer[row, 0].subgridspec(3, 1, hspace=0.0)
        for k, (motion, colour, label) in enumerate(zip(series, colours, labels)):
            ax = fig.add_subplot(stacked[k])
            ax.plot(time, motion, color=colour, lw=0.6)
            ax.set_ylim(-1.08 * top, 1.08 * top)
            ax.set_xlim(time[0], time[-1])
            ax.text(0.995, 0.9, label, transform=ax.transAxes, ha="right", va="top", color=MUTED, fontsize=8)
            ax.tick_params(labelbottom=k == 2)
            if k == 0:
                ax.set_title(f"{component.capitalize()}: acceleration [m/s²]")
            if k == 2:
                ax.set_xlabel("time [s]")

        ax = fig.add_subplot(outer[row, 1])
        ax.axvspan(low, high, color=GRID, lw=0)
        spectra = [verify.response_spectrum(motion, parent.dt, periods, verify.SPECTRUM_DAMPING) for motion in series]
        for spectrum, colour, label, width in zip(spectra, colours, labels, (2.4, 1.0, 1.0)):
            ax.plot(periods, spectrum, color=colour, lw=width, label=label)
        ax.plot(periods, mean_ratio[component] * spectra[0], color=INK, lw=1.2, ls=(0, (4, 2)),
                label=f"mean of {n_versions} versions")
        ax.set_xscale("log")
        ax.set_xticks([0.1, 0.2, 0.4, 1.0, 1.5, 3.0])
        ax.set_xticklabels(["0.1", "0.2", "0.4", "1", "1.5", "3"])
        ax.set_xticks([], minor=True)
        ax.set_xlim(periods[0], periods[-1])
        ax.set_ylim(bottom=0.0)
        ax.set_title(f"Response spectrum, {100 * verify.SPECTRUM_DAMPING:g} % [m/s²]")
        ax.set_xlabel(f"period [s]  (shaded: {low:g} to {high:g} s)")

        ax = fig.add_subplot(outer[row, 2])
        for motion, colour, width in zip(series, colours, (2.8, 0.9, 0.9)):       # the record below, wide
            ax.plot(time, excitation.envelope(motion, parent.dt, settings.envelope_window_s), color=colour, lw=width)
        ax.set_xlim(time[0], time[-1])
        ax.set_ylim(bottom=0.0)
        ax.set_title(f"Envelope over {settings.envelope_window_s:g} s [m/s²]")
        ax.set_xlabel("time [s]")
        if row == 0:
            handles, names = fig.axes[3].get_legend_handles_labels()
    fig.legend(handles, names, loc="outside lower center", ncol=4)
    return fig


def figure_strung_run(run):
    """A long training run: both components of the ground acceleration over the whole
    run, with the stretches of rest shaded and every event named with its peaks."""
    g = linear.G
    time = np.arange(len(run.ground)) * run.dt
    fig, axes = plt.subplots(2, 1, figsize=(10, 4.6), sharex=True, constrained_layout=True)
    for ax, column, name, colour in zip(axes, (0, 1), ("horizontal", "vertical"), (BLUE, ORANGE)):
        for first, length in contacts.stretches(run.at_rest):
            ax.axvspan(time[first], time[first + length - 1], color=GRID, lw=0)
        ax.plot(time, run.ground[:, column] / g, color=colour, lw=0.6)
        top = 1.25 * np.abs(run.ground[:, column]).max() / g
        ax.set_ylim(-top, top)
        ax.set_ylabel(f"{name} [g]")
        ax.grid(axis="x", visible=False)
    for k, event in enumerate(run.events):
        axes[0].text(time[event.first], 0.97, f"event {k}: {event.motion.pga_h_g:.2f} g horizontal, {event.motion.pga_v_g:.2f} g vertical",
                     transform=axes[0].get_xaxis_transform(), color=MUTED, fontsize=8, va="top")
    axes[0].set_title(f"{run.record}, version {run.version}: {len(run.events)} synthetic events in "
                      f"{time[-1]:.0f} s at a step of {1e3 * run.dt:g} ms (shaded: at rest)")
    axes[1].set_xlabel("time [s]")
    axes[1].set_xlim(time[0], time[-1])
    return fig


# =========================================================================== #
#  Surveys (the reports of `vsgnn survey`)
# =========================================================================== #
BRIDGE_TITLE = {"1span": "1-span", "2span": "2-span", "3span": "3-span", "2span_sym_lens": "symmetric 2-span, a lens per span",
                "2span_sym_haunch": "symmetric 2-span, deepest over its pier"}
RECORD_TITLE = {"tohoku": "Tohoku", "sanfernando": "San Fernando",
                "elcentro": "El Centro", "kerncounty": "Kern County", "landers": "Landers", "hectormine": "Hector Mine",
                "lomaprieta": "Loma Prieta"}
MODE_COLOUR = {"horizontal": ORANGE, "vertical": BLUE, "both": AQUA}

#: The target of the cap on the vertical: a largest lift of about 12 cm [mm].
LIFT_TARGET_MM = 120.0


def _in_order(groups, key: str) -> list:
    """The values the groups of a survey report have under ``key``, in order of first appearance."""
    return list(dict.fromkeys(group[key] for group in groups))


def _cap_label(cap: float, baseline: float) -> str:
    return f"{cap:g} g\n(baseline)" if cap == baseline else f"{cap:g} g"


def figure_vertical_cap(report: dict):
    """The choice of the cap on the vertical, from the report of ``survey.caps``. Per
    bridge, against the cap: above, the largest lift of a bearing, under the records as recorded
    and under the synthetic training runs, with the target of 12 cm (:data:`LIFT_TARGET_MM`);
    below, the share of steps of the training runs with a bearing lifted and with any contact,
    with the safeguard."""
    groups = report["groups"]
    cap_values, names = _in_order(groups, "pga_v_cap_g"), _in_order(groups, "geometry")
    at = np.arange(len(cap_values))
    fig, axes = plt.subplots(2, len(names), figsize=(10, 5.6), sharex=True, sharey="row", constrained_layout=True, squeeze=False)
    for column, name in enumerate(names):
        of_bridge = [group for group in groups if group["geometry"] == name]
        lift, share = axes[0, column], axes[1, column]
        lift.axhline(LIFT_TARGET_MM, color=INK, lw=1.0, ls=(0, (4, 3)))
        lift.plot(at, [group["records"]["max_lift_mm"] for group in of_bridge], color=BLUE, marker="o", ms=6.5, mec="white", mew=1.2,
                  lw=1.4)
        if all(group["synthetic_runs"] for group in of_bridge):
            lift.plot(at, [group["synthetic_runs"]["max_lift_mm"] for group in of_bridge], color=ORANGE, marker="o", ms=6.5,
                      mec="white", mew=1.2, lw=1.4)
        lift.set_title(BRIDGE_TITLE[name], fontsize=9.5)
        share.axhline(100 * report["safeguard"], color=INK, lw=1.0, ls=(0, (4, 3)))
        share.plot(at, [100 * group["training"]["share_contact"] for group in of_bridge], color=AQUA, marker="o", ms=6.5, mec="white",
                   mew=1.2, lw=1.4)
        share.plot(at, [100 * group["training"]["share_uplift"] for group in of_bridge], color=MUTED, marker="o", ms=6.5, mec="white",
                   mew=1.2, lw=1.4)
        share.set_xticks(at)
        share.set_xticklabels([_cap_label(cap, report["pga_v_cap_g"]) for cap in cap_values], fontsize=8)
        share.set_xlim(-0.5, len(at) - 0.5)
        share.set_xlabel("cap on the vertical peak")
        for ax in (lift, share):
            ax.grid(axis="x", visible=False)
    for row_of_panels in axes:                                  # shared per row: from zero, with room above the data
        row_of_panels[0].set_ylim(0.0, 1.08 * row_of_panels[0].get_ylim()[1])
    axes[0, 0].set_ylabel("largest lift of a bearing [mm]")
    axes[1, 0].set_ylabel("share of the steps of the\ntraining runs [%]")
    axes[0, -1].text(len(at) - 0.55, LIFT_TARGET_MM + 5, "12 cm", ha="right", va="bottom", fontsize=8, color=MUTED)
    axes[1, -1].text(len(at) - 0.55, 100 * report["safeguard"] + 0.3, f"safeguard {100 * report['safeguard']:g} %", ha="right",
                     va="bottom", fontsize=8, color=MUTED)
    fig.legend(handles=[Line2D([], [], color=BLUE, marker="o", mec="white", label="largest lift, records as recorded"),
                        Line2D([], [], color=ORANGE, marker="o", mec="white", label="largest lift, synthetic three-minute runs"),
                        Line2D([], [], color=AQUA, marker="o", mec="white", label="steps with any contact"),
                        Line2D([], [], color=MUTED, marker="o", mec="white", label="steps with a bearing lifted")],
               loc="outside lower center", ncol=4)
    return fig


#: A lighter blue, for the bars between the orange and the blue ones of :func:`figure_hard_landings`: enough steps for the step rule, fewer than about 10.
LIGHT_BLUE = "#a9c9f2"


def figure_hard_landings(report: dict, longest: int = 30, min_steps: int | None = None):
    """How many model steps the hard landings get, from the report of ``survey.steps``: per
    bridge (rows) and model step (columns), the number of hard landings of each duration over
    all runs. The step rule, about 10 steps per hard landing, asks for at least ``min_steps``
    steps (default: the ``min_steps`` the report was made with) for nearly all of them. Orange:
    fewer than that; light blue: enough for the rule, fewer than about 10
    (:data:`vsgnn.survey.ABOUT_STEPS`); blue: that many or more."""
    about = survey.ABOUT_STEPS
    groups = report["groups"]
    dt_values, names = _in_order(groups, "dt"), _in_order(groups, "geometry")
    min_steps = report["min_steps"] if min_steps is None else min_steps
    fig, axes = plt.subplots(len(names), len(dt_values), figsize=(10, 0.6 + 1.95 * len(names)), sharex=True,
                             constrained_layout=True, squeeze=False)
    at = np.arange(longest + 2)
    colours = [ORANGE if steps < min_steps else LIGHT_BLUE if steps < about else BLUE for steps in at]
    for row, name in enumerate(names):
        for column, dt in enumerate(dt_values):
            ax = axes[row, column]
            found = next(group for group in groups if group["geometry"] == name and group["dt"] == dt)["all"]["hard_landings"]
            counts = np.zeros(longest + 2)
            for steps, count in found["histogram"].items():        # "> 50" stands for every longer one
                counts[min(int(steps), longest + 1) if steps.isdigit() else longest + 1] += count
            ax.bar(at, counts, width=0.82, color=colours)
            ax.axvline(min_steps - 0.5, color=INK, lw=1.0, ls=(0, (4, 3)))
            if about != min_steps:
                ax.axvline(about - 0.5, color=INK, lw=1.0, ls=(0, (1, 2)))
            note = "no hard landing" if not found["count"] else (
                f"{found['count']:,} hard landings\nshortest {found['shortest']} steps = {1e3 * dt * found['shortest']:.1f} ms\n"
                f"{100 * survey.share_shorter_than(found, min_steps):.2f} % below {min_steps} steps"
                + (f"\n{100 * survey.share_shorter_than(found, about):.0f} % below {about} steps" if about != min_steps else ""))
            ax.text(0.945, 0.93, note, transform=ax.transAxes, ha="right", va="top", fontsize=8, color=INK)
            ax.set_xlim(0, longest + 1.6)
            ax.grid(axis="x", visible=False)
            if row == 0:
                ax.set_title(f"model step {1e3 * dt:g} ms", fontsize=9.5)
            if row == len(names) - 1:
                ticks = list(range(0, longest, 5))
                ax.set_xlabel("duration of a hard landing [model steps]")
                ax.set_xticks([*ticks, longest + 1])
                ax.set_xticklabels([*map(str, ticks), f"> {longest}"])
            if column == 0:
                ax.set_ylabel(f"{BRIDGE_TITLE[name]}\nhard landings")
    handles = [Patch(facecolor=ORANGE, label=f"fewer than {min_steps} model steps")]
    if about != min_steps:
        handles += [Patch(facecolor=LIGHT_BLUE, label=f"{min_steps} to {about - 1} steps"), Patch(facecolor=BLUE, label=f"{about} steps or more"),
                    Line2D([], [], color=INK, lw=1.0, ls=(0, (4, 3)), label=f"the step rule: at least {min_steps} steps for nearly all"),
                    Line2D([], [], color=INK, lw=1.0, ls=(0, (1, 2)), label=f"about {about} steps per hard landing")]
    else:
        handles += [Patch(facecolor=BLUE, label=f"{min_steps} steps or more"),
                    Line2D([], [], color=INK, lw=1.0, ls=(0, (4, 3)), label=f"at least {min_steps} steps")]
    fig.legend(handles=handles, loc="outside lower center", ncol=len(handles))
    return fig


def figure_modes(report: dict):
    """The share of steps with a bearing lifted or a stop closed, per record, bridge and mode,
    from the report of ``survey.modes``: one dot per bridge (the design bridge and its
    variants), per geometry."""
    groups = report["groups"]
    record_names, names = _in_order(groups, "record"), _in_order(groups, "geometry")
    shares = [100 * bridge["share_contact"] for found in groups for bridge in found["by_bridge"]]
    lowest = 0.6 * min([share for share in shares if share > 0.0], default=1.0)        # a bridge at zero sits on the axis
    fig, axes = plt.subplots(1, len(names), figsize=(10, 3.9), sharey=True, constrained_layout=True, squeeze=False)
    axes = axes[0]
    for ax, name in zip(axes, names):
        for x, record in enumerate(record_names):
            for offset, (mode, colour) in zip((-0.27, 0.0, 0.27), MODE_COLOUR.items()):
                found = next(group for group in groups if (group["geometry"], group["mode"], group["record"]) == (name, mode, record))
                of_bridges = np.maximum([100 * bridge["share_contact"] for bridge in found["by_bridge"]], lowest)
                ax.plot(x + offset + np.linspace(-0.09, 0.09, len(of_bridges)), of_bridges, color=colour, marker="o", ms=4.8,
                        mec="white", mew=0.8, ls="none")
        ax.axhline(100 * report["safeguard"], color=INK, lw=1.0, ls=(0, (4, 3)))
        ax.set_title(BRIDGE_TITLE[name], fontsize=9.5)
        ax.set_xticks(range(len(record_names)))
        ax.set_xticklabels([RECORD_TITLE.get(record, record) for record in record_names], rotation=25, ha="right")
        ax.set_xlim(-0.6, len(record_names) - 0.4)
        ax.set_yscale("log")
        ax.set_ylim(lowest, 1.8 * max(shares))
        ticks = [tick for tick in (0.01, 0.03, 0.1, 0.3, 1, 2, 5, 10, 20, 50) if lowest <= tick <= 1.8 * max(shares)]
        ax.set_yticks(ticks)
        ax.set_yticklabels([f"{tick:g}" for tick in ticks])
        ax.minorticks_off()
        ax.grid(axis="x", visible=False)
    axes[0].set_ylabel("steps with a bearing lifted\nor a stop closed [%]")
    fig.legend(handles=[Line2D([], [], color=colour, marker="o", ms=5.5, mec="white", ls="none", label=f"mode {mode}")
                        for mode, colour in MODE_COLOUR.items()]
               + [Line2D([], [], color=INK, lw=1.0, ls=(0, (4, 3)), label=f"safeguard: {100 * report['safeguard']:g} % of the steps")],
               loc="outside lower center", ncol=4)
    return fig


# =========================================================================== #
#  The data set
# =========================================================================== #
def figure_dataset(found: dict, projected: dict):
    """The generated data set against the projection of the hardware check: size per geometry
    (stacked by mode), then size and generation time in all."""
    fig, (per_bridge, size, hours) = plt.subplots(1, 3, figsize=(10, 3.9), constrained_layout=True,
                                                  gridspec_kw={"width_ratios": [3.4, 1, 1]})
    cells = found["by_geometry_mode_and_role"]
    outline = dict(facecolor="white", edgecolor=MUTED, lw=1.0, hatch="////")
    names = _in_order(cells, "geometry")
    for k, name in enumerate(names):
        bottom = 0.0
        for mode in bearings.NONLINEAR_MODES:
            of_mode = sum(cell["bytes"] for cell in cells if (cell["geometry"], cell["mode"]) == (name, mode)) / 1e9
            per_bridge.bar(k - 0.2, of_mode, bottom=bottom, width=0.36, color=MODE_COLOUR[mode], edgecolor="white", lw=1.5)
            per_bridge.text(k - 0.2, bottom + of_mode / 2, f"{of_mode:.1f}", ha="center", va="center", fontsize=7.5, color="white")
            bottom += of_mode
        per_bridge.text(k - 0.2, bottom + 1.5, f"{bottom:.1f} GB", ha="center", va="bottom", fontsize=8, color=INK)
        expected = projected["bytes_by_geometry"][name] / 1e9
        per_bridge.bar(k + 0.2, expected, width=0.36, **outline)
        per_bridge.text(k + 0.2, expected + 1.5, f"{expected:.1f} GB", ha="center", va="bottom", fontsize=8, color=MUTED)
    runs = {(name, role): sum(cell["runs"] for cell in cells if (cell["geometry"], cell["role"]) == (name, role))
            for name in names for role in ("train", "val")}
    per_bridge.set_xticks(range(len(names)))
    per_bridge.set_xticklabels([f"{BRIDGE_TITLE[name]}\n{runs[name, 'train']} train + {runs[name, 'val']} val runs" for name in names])
    per_bridge.set_ylabel("size of the run files [GB]")
    per_bridge.set_ylim(0, 1.22 * max(projected["bytes_by_geometry"].values()) / 1e9)
    per_bridge.set_title("Per bridge, by mode")

    for ax, title, unit, pair in (
            (size, "All run files", "GB", (projected["bytes"] / 1e9, found["bytes"] / 1e9)),
            (hours, "Generation", "h", (projected["wall_h"], found["wall_s"] / 3600))):
        ax.bar(0, pair[0], width=0.6, **outline)
        ax.bar(1, pair[1], width=0.6, color=INK)
        for x, value in enumerate(pair):
            ax.text(x, value * 1.015, f"{value:.1f} {unit}" if unit == "GB" else f"{value:.2f} {unit}", ha="center", va="bottom", fontsize=8.5)
        ax.set_xticks([0, 1])
        ax.set_xticklabels(["projected", "measured"])
        ax.set_xlim(-0.6, 1.6)
        ax.set_ylim(0, 1.2 * max(pair))
        ax.set_title(title)
        ax.set_ylabel(f"[{unit}]")
    for ax in (per_bridge, size, hours):
        ax.grid(axis="x", visible=False)
        ax.set_axisbelow(True)
    fig.legend(handles=[*(Patch(facecolor=MODE_COLOUR[mode], label=f"mode {mode}") for mode in bearings.NONLINEAR_MODES),
                        Patch(label="projected by the hardware check", **outline), Patch(facecolor=INK, label="measured, in all")],
               loc="outside lower center", ncol=5)
    return fig


# =========================================================================== #
#  What a model is trained on
# =========================================================================== #
#: The sets of an experiment (:data:`vsgnn.dataset.SETS`): fill, ink on it, and what a cell of it holds.
FEEDS = {"train": (BLUE, "white", "training windows"), "val": (ORANGE, "white", "validation events"),
         "test": (AQUA, "white", "test events"), "held_back": ("#d9d9d9", MUTED, "held-back variant: test events")}


def figure_split(training_set: dict, data_cfg):
    """Which records and bridges feed what: one cell per record (rows), kind of run and bridge
    (columns), summed over the geometries and modes of the training set. The number in a cell
    is its windows or events; where a cell feeds none, its runs in brackets. A cell is drawn
    for one set: where a record on a bridge version feeds two (it validates on one geometry and
    tests on another), for the first of them in the order of :data:`FEEDS`."""
    feeding = {}
    for role in reversed(list(FEEDS)):                  # the first set of FEEDS is written last and stays
        feeding.update({(row["record"], row["kind"], row["seed"]): row for row in training_set["feeding"] if row["role"] == role})
    names = [*data_cfg.train_records, *data_cfg.val_records, *data_cfg.test_records]
    bridges = [None, *data_cfg.variant_seeds]
    fig, ax = plt.subplots(figsize=(10, 4.4))
    fig.subplots_adjust(left=0.115, right=0.99, top=0.80, bottom=0.25)
    for block, kind in enumerate(("synthetic", "recorded")):
        for column, seed in enumerate(bridges):
            x = block * (len(bridges) + 0.6) + column
            for row, name in enumerate(names):
                found = feeding.get((name, kind, seed))
                y = len(names) - 1 - row
                if found is None:
                    quarantined = name in data_cfg.test_records
                    ax.add_patch(Rectangle((x + 0.04, y + 0.06), 0.92, 0.88, facecolor="white", edgecolor=AXIS, lw=0.8,
                                           ls=(0, (2, 2)) if quarantined else "-"))
                    ax.text(x + 0.5, y + 0.5, "not\ngenerated" if quarantined and kind == "recorded" else "–",
                            ha="center", va="center", fontsize=6.3, color=MUTED)
                    continue
                face, ink, _ = FEEDS[found["role"]]
                ax.add_patch(Rectangle((x + 0.04, y + 0.06), 0.92, 0.88, facecolor=face, edgecolor="white", lw=0.8))
                ax.text(x + 0.5, y + 0.5, f"{found['units']:,}" if found["units"] else f"({found['runs']})",
                        ha="center", va="center", fontsize=7.5, color=ink)
            ax.text(x + 0.5, len(names) + 0.12, "design" if seed is None else f"variant {seed}", ha="center", va="bottom",
                    fontsize=7.5, color=MUTED)
        ax.text(block * (len(bridges) + 0.6) + len(bridges) / 2, len(names) + 0.62,
                "three-minute synthetic runs" if kind == "synthetic" else "records as recorded",
                ha="center", va="bottom", fontsize=9, fontweight="bold")
    roles = [("train", data_cfg.train_records), ("validation", data_cfg.val_records), ("test, quarantined", data_cfg.test_records)]
    for row, name in enumerate(names):
        role = next(label for label, of_role in roles if name in of_role)
        ax.text(-0.15, len(names) - 0.5 - row, f"{RECORD_TITLE.get(name, name)}\n{role}", ha="right", va="center", fontsize=8,
                color=INK, linespacing=1.15)
    ax.set_xlim(-0.1, 2 * len(bridges) + 0.7)
    ax.set_ylim(0, len(names) + 1.2)
    ax.axis("off")
    check = training_set.get("leakage_check")
    if check:
        fig.text(0.012, 0.035, (
            f"Leakage check on this data set: with garbage written in the place of the {check['spoiled_runs']:,} run files of the "
            f"experiment that do not feed training\n(its validation, test and held-back runs), the {training_set['units']['train']:,} training "
            f"windows, the normaliser ({check['normaliser'][1]}), the order of {len(check['epochs_compared'])} epochs\nand "
            f"{check['samples_compared']} loaded windows are {'bit-identical' if check['same'] else 'NOT identical'}."),
                 ha="left", va="bottom", fontsize=8.5, color=INK, linespacing=1.35)
    fig.legend(handles=[Patch(facecolor=FEEDS[role][0], label=FEEDS[role][2])
                        for role in FEEDS if any(row["role"] == role for row in training_set["feeding"])],
               loc="upper left", ncol=3, bbox_to_anchor=(0.005, 0.925))
    fig.suptitle("The split: which records and bridges feed training windows and validation events",
                 x=0.012, ha="left", fontsize=10, fontweight="bold")
    return fig


def figure_oversampling(training_set: dict):
    """The oversampling of contact windows: per bridge and mode, the share of contact windows
    among the training windows and the share of steps with contact, before (outline) and after
    (filled) oversampling."""
    rows = training_set["contact_windows"]
    fig, (windows, steps) = plt.subplots(1, 2, figsize=(10, 0.9 + 0.42 * len(rows)), sharey=True, constrained_layout=True)
    at = np.arange(len(rows))[::-1]
    for y, row in zip(at, rows):
        colour = BRIDGE_COLOUR[row["geometry"]]
        for ax, key in ((windows, lambda numbers: numbers["contact_windows"] / numbers["windows"]), (steps, lambda numbers: numbers["share_contact"])):
            before, after = 100 * key(row["before"]), 100 * key(row["after"])
            ax.barh(y + 0.19, before, height=0.34, facecolor="white", edgecolor=colour, lw=1.4)
            ax.barh(y - 0.19, after, height=0.34, color=colour)
            ax.text(before, y + 0.19, f" {before:.1f} %", ha="left", va="center", fontsize=7.5, color=MUTED)
            ax.text(after, y - 0.19, f" {after:.1f} %" + (f"   contact windows × {row['factor']}" if ax is steps and row["factor"] > 1 else ""),
                    ha="left", va="center", fontsize=7.5, color=INK)
    safeguard = 100 * training_set["safeguard"]
    steps.axvline(safeguard, color=INK, lw=1.0, ls=(0, (4, 3)))
    steps.text(safeguard, len(rows) - 0.42, f" safeguard {safeguard:g} %", ha="left", va="bottom", fontsize=8, color=MUTED)
    windows.set_yticks(at)
    windows.set_yticklabels([f"{BRIDGE_TITLE[row['geometry']]}, {row['mode']}" for row in rows])
    windows.set_ylim(-0.6, len(rows) - 0.1)
    windows.set_title("Contact windows among the training windows")
    steps.set_title("Steps with a bearing lifted or a stop closed")
    windows.set_xlabel(f"share of the windows that have {safeguard:g} % of their steps or more in contact [%]")
    steps.set_xlabel("share of the steps of all windows [%]")
    for ax in (windows, steps):
        ax.set_xlim(0, 1.3 * ax.get_xlim()[1])
        ax.grid(axis="y", visible=False)
        ax.set_axisbelow(True)
    fig.legend(handles=[Patch(facecolor="white", edgecolor=INK, lw=1.4, label="as generated"),
                        Patch(facecolor=INK, label="in an epoch, contact windows repeated"),
                        *(Patch(facecolor=BRIDGE_COLOUR[name], label=BRIDGE_TITLE[name])
                          for name in _in_order(rows, "geometry"))],
               loc="outside lower center", ncol=5)
    return fig


#: One physical value per quantity, to show what it is in normalised units (the same on every bridge).
EXAMPLE_VALUES = {
    "displacement_increment": (1e-4, "0.1 mm"), "sensor_acceleration": (1.0, "1 m/s²"), "ground_acceleration": (1.0, "1 m/s²"),
    "bearing_force": (5e5, "500 kN"), "difference_force": (1e5, "100 kN"), "node_mass": (5e3, "5 t"),
    "member_EA": (1.2e9, "1.2 GN"), "member_EA_over_L": (2e8, "200 MN/m"), "member_length": (5.24, "5.24 m"),
    "gap": (0.04, "40 mm"), "bearing_stiffness": (3e8, "300 MN/m"), "bearing_force_scale": (5e5, "500 kN"),
    "substructure_stiffness": (1.8e9, "1.8 GN/m"), "rayleigh_alpha": (0.25, "0.25 1/s"), "rayleigh_beta": (1.5e-3, "1.5 ms"),
    "displacement": (0.01, "10 mm"), "bearing_closing": (-0.01, "a lift of 10 mm"), "member_extension": (1e-3, "1 mm"),
    "member_offset": (0.01, "10 mm"), "member_extension_rate": (0.1, "0.1 m/s"),
}


def figure_normaliser(training_set: dict, examples: dict = EXAMPLE_VALUES):
    """The normaliser: one row per quantity with its mean, its standard deviation and its SI
    unit; what one physical value becomes (the same on every bridge); and where the values of
    each bridge lie in normalised units (dot: their mean, bar: one standard deviation either
    side)."""
    described = training_set["normaliser"]
    norm = dataset.Normaliser.from_dict(described["scales"])
    names, bridges = list(described["scales"]), list(described["by_geometry"])
    fig, (table, spread) = plt.subplots(1, 2, figsize=(10, 1.25 + 0.33 * len(names)), gridspec_kw={"width_ratios": [2.55, 1]})
    fig.subplots_adjust(left=0.008, right=0.985, top=0.86, bottom=0.11, wspace=0.03)
    columns = [(0.00, "left", "quantity"), (0.385, "right", "mean"), (0.525, "right", "standard\ndeviation"),
               (0.545, "left", "unit"), (0.725, "right", "one value ..."), (0.745, "left", "... normalised"), (0.995, "right", "values")]
    for x, align, title in columns:
        table.text(x, len(names) + 0.15, title, ha=align, va="bottom", fontsize=8, color=MUTED)
    table.plot([0, 1], [len(names), len(names)], color=AXIS, lw=0.8)
    for row, name in enumerate(names):
        y = len(names) - 1 - row + 0.5
        scale = described["scales"][name]
        value, written = examples[name]
        if scale["samples"]:
            cells = [name.replace("_", " "), f"{scale['mean']:.4g}", f"{scale['std']:.4g}", scale["unit"].replace("^2", "²"), written,
                     f"{float(norm.normalise(name, value)):+.3f}", f"{scale['samples']:,}"]
        else:                                               # a training set without stops has no gap, for one
            cells = [name.replace("_", " "), "", "", scale["unit"].replace("^2", "²"), "", "no value, no scale", "0"]
        for (x, align, _), text in zip(columns, cells):
            table.text(x, y, text, ha=align, va="center", fontsize=8, color=INK,
                       fontweight="bold" if x == 0 and described["quantities"][name]["history"] else "normal")
        for k, geometry in enumerate(bridges):
            of_bridge = described["by_geometry"][geometry][name]
            if of_bridge["samples"]:
                at = y + 0.22 * ((len(bridges) - 1) / 2 - k)
                spread.plot([of_bridge["normalised_mean"] - of_bridge["normalised_std"], of_bridge["normalised_mean"] + of_bridge["normalised_std"]],
                            [at, at], color=BRIDGE_COLOUR[geometry], lw=1.6)
                spread.plot(of_bridge["normalised_mean"], at, color=BRIDGE_COLOUR[geometry], **{**DOT, "ms": 5, "mew": 1.0})
        if row % 2 == 0:
            for ax in (table, spread):
                ax.axhspan(y - 0.5, y + 0.5, color="#f6f6f6", zorder=0)
    table.set_xlim(0, 1)
    table.axis("off")
    spread.axvline(0, color=AXIS, lw=0.8)
    for at in (-1, 1):
        spread.axvline(at, color=AXIS, lw=0.8, ls=(0, (2, 2)))
    spread.set_yticks([])
    spread.grid(False)
    spread.spines["left"].set_visible(False)
    spread.set_xlim(-3.2, 3.2)
    spread.set_xlabel("normalised units")
    spread.set_title("Each bridge in the shared scale", fontsize=8.5, fontweight="normal", color=MUTED)
    for ax in (table, spread):
        ax.set_ylim(0, len(names) + 0.9)
    fig.legend(handles=[Line2D([], [], color=BRIDGE_COLOUR[name], lw=1.6, marker="o", ms=5, mec="white", label=BRIDGE_TITLE[name])
                        for name in bridges], loc="upper right", ncol=3, bbox_to_anchor=(0.99, 0.955))
    scaled_only = any(not scale["centred"] for scale in described["scales"].values())
    fig.text(0.008, 0.02, "bold: a time history (its values per step and node, x and y together)"
             + (", divided by its standard deviation without its mean taken off" if scaled_only else "")
             + "; the others are properties of the bridge, once per training window", ha="left", va="bottom", fontsize=7.5, color=MUTED)
    fig.suptitle(f"The normaliser {described['hash']}: one scale per quantity, fitted on {described['units']:,} training windows", x=0.008, ha="left", fontsize=10, fontweight="bold")
    return fig


def figure_window(sample: dataset.Sample, norm: dataset.Normaliser, node: int, edge: int, history: int):
    """One training window in physical units (left) and as a model sees it (right)."""
    values = dataset.quantities(sample, "as_built")         # only its histories are drawn; they are the same for `as_built` and `design`
    unit = sample.unit
    dt = sample.static["dt"]
    time = unit.first * dt + np.arange(unit.steps) * dt
    at_sensor = int(np.flatnonzero(dataset.sensor_carriers(sample.static) == node)[0])
    rows = [
        ("ground_acceleration", "ground acceleration", "m/s²", 1.0, [(values["ground_acceleration"][:, 0], "horizontal"),
                                                                    (values["ground_acceleration"][:, 1], "vertical")]),
        ("sensor_acceleration", f"total acceleration of node {node}", "m/s²", 1.0,
         [(values["sensor_acceleration"][:, at_sensor, 0], "x"), (values["sensor_acceleration"][:, at_sensor, 1], "y")]),
        ("displacement_increment", f"displacement increment of node {node}", "mm per step", 1e3,
         [(values["displacement_increment"][:, node, 0], "x"), (values["displacement_increment"][:, node, 1], "y")]),
        ("bearing_force", f"force of bearing edge {edge}", "kN", 1e-3, [(values["bearing_force"][:, edge], None)]),
        ("difference_force", f"difference force of bearing edge {edge}", "kN", 1e-3, [(values["difference_force"][:, edge], None)]),
    ]
    fig, axes = plt.subplots(len(rows), 2, figsize=(10, 1.0 + 1.5 * len(rows)), sharex=True, constrained_layout=True)
    for (name, title, written, factor, series), (physical, normalised) in zip(rows, axes):
        for (of_series, label), colour in zip(series, (BLUE, ORANGE)):
            physical.plot(time, factor * of_series, color=colour if label else INK, lw=0.8, label=label)
            normalised.plot(time, norm.normalise(name, of_series), color=colour if label else INK, lw=0.8)
        physical.set_title(f"{title} [{written}]", fontsize=8.5)
        normalised.set_title(f"{name}, normalised [-]", fontsize=8.5)
        if series[0][1]:
            physical.legend(loc="upper right", ncol=2, fontsize=7.5)
        for ax in (physical, normalised):
            ax.axvspan(time[0], time[0] + history * dt, color=AXIS, lw=0)
    for ax in axes[-1]:
        ax.set_xlabel("time in the run [s]")
        ax.set_xlim(time[0], time[-1])
    return fig


# =========================================================================== #
#  Sensor layouts
# =========================================================================== #
def figure_sensors(bridges: dict, layouts: dict):
    """Sensor layouts: on each bridge of ``bridges`` (name -> bridge) the nodes of ``layouts``
    that carry an accelerometer, and how many each zone (a chord of a span) holds."""
    fig, axes = plt.subplots(len(bridges), 1, figsize=(10, 0.5 + 2.3 * len(bridges)), constrained_layout=True, squeeze=False)
    for ax, (name, bridge) in zip(axes[:, 0], bridges.items()):
        supports = [support.node for support in bridge.supports]
        nodes = [int(node) for node in layouts[name]]
        draw_truss(ax, bridge, colour=QUIET, lw=1.2)
        free = [node for node in range(bridge.n_nodes) if node not in supports and node not in nodes]
        ax.plot(bridge.nodes[free, 0], bridge.nodes[free, 1], marker="o", ms=3.5, color=QUIET, ls="none", zorder=3)
        ax.plot(bridge.nodes[nodes, 0], bridge.nodes[nodes, 1], color=BLUE, zorder=5, **{**DOT, "ms": 9})
        draw_supports(ax, bridge)
        height = bridge.nodes[:, 1].max()
        for (span, chord), zone in sensors.zones(bridge).items():
            y, align = (height + 1.2, "bottom") if chord == "top" else (-3.4, "top")
            ax.text(bridge.nodes[zone, 0].mean(), y, f"span {span + 1}, {chord} chord: {sum(node in nodes for node in zone)}",
                    ha="center", va=align, fontsize=8, color=MUTED)
        for support in bridge.supports[1:-1]:
            ax.axvline(bridge.nodes[support.node, 0], color=AXIS, lw=0.8, ls=(0, (2, 2)), zorder=1)
        ax.set_title(f"{BRIDGE_TITLE[name]}: {len(nodes)} sensors in {2 * (len(supports) - 1)} zones (nodes {', '.join(map(str, nodes))})")
        ax.set_aspect("equal")
        ax.set_ylim(-6.5, height + 4.2)
        bare(ax, bridge)
    fig.legend(handles=[Line2D([], [], color=BLUE, label="carries an accelerometer (x and y)", **{**DOT, "ms": 9}),
                        Line2D([], [], color=QUIET, marker="o", ms=3.5, ls="none", label="no sensor"),
                        Line2D([], [], color=INK, marker="^", ms=8, mec="white", ls="none", label="abutment: never a sensor"),
                        Line2D([], [], color=INK, marker="s", ms=8, mec="white", ls="none", label="pier: never a sensor")],
               loc="outside lower center", ncol=4)
    return fig


# =========================================================================== #
#  Engineered sensor layouts, experiments, the physics core
# =========================================================================== #
def figure_sensor_layouts(bridges: dict, layouts: dict):
    """The engineered sensor layouts (``sensors.layout: even``). ``layouts`` holds, per bridge
    name, a list of rows of layouts and per row a list of layouts side by side, each a dict with
    ``n`` (sensors), ``seed``, ``nodes``, ``stretches`` (:func:`vsgnn.sensors.stretches`) and
    ``limit`` (:func:`vsgnn.sensors.max_gap`). On every drawing the longest stretch of the bridge
    without a sensor is marked and written beside its limit."""
    rows = [(name, row) for name in bridges for row in layouts[name]]
    columns = max(len(row) for _, row in rows)
    fig, axes = plt.subplots(len(rows), columns, figsize=(10, 0.7 + 1.22 * len(rows)), constrained_layout=True, squeeze=False)
    for axes_of_row, (name, row) in zip(axes, rows):
        bridge = bridges[name]
        supports = [support.node for support in bridge.supports]
        left, height = float(bridge.nodes[supports[0], 0]), float(bridge.nodes[:, 1].max())
        for ax, layout in zip(axes_of_row, row):
            nodes = [int(node) for node in layout["nodes"]]
            draw_truss(ax, bridge, colour=QUIET, lw=0.9)
            ax.plot(bridge.nodes[nodes, 0], bridge.nodes[nodes, 1], color=BLUE, zorder=5, **{**DOT, "ms": 6.5, "mew": 1.0})
            draw_supports(ax, bridge, drop=1.2, size=6)
            # The stretches lie one after another from the left end: the longest one is marked.
            ends = left + np.concatenate([[0.0], np.cumsum(layout["stretches"])])
            longest = int(np.argmax(layout["stretches"]))
            ax.plot(ends[longest:longest + 2], [height + 2.6] * 2, color=ORANGE, lw=2.2, solid_capstyle="butt", zorder=4)
            for end in ends[longest:longest + 2]:
                ax.plot([end, end], [height + 1.6, height + 3.6], color=ORANGE, lw=1.2, zorder=4)
            ax.set_title(f"{BRIDGE_TITLE[name]}, {layout['n']} sensors, seed {layout['seed']}: longest stretch "
                         f"{layout['stretches'][longest]:.2f} m (limit {layout['limit']:.2f} m)", fontsize=8, fontweight="normal")
            ax.set_aspect("equal")
            ax.set_ylim(-4.2, height + 4.6)
            bare(ax)
            ax.set_xticks([])
            ax.spines["bottom"].set_visible(False)
    fig.legend(handles=[Line2D([], [], color=BLUE, label="carries an accelerometer (x and y)", **{**DOT, "ms": 6.5, "mew": 1.0}),
                        Line2D([], [], color=ORANGE, lw=2.2, label="the longest stretch without a sensor"),
                        Line2D([], [], color=INK, marker="^", ms=6, mec="white", ls="none", label="abutment"),
                        Line2D([], [], color=INK, marker="s", ms=6, mec="white", ls="none", label="pier")],
               loc="outside lower center", ncol=4)
    return fig


def _listed(values: list, known: dict | None = None, per_line: int = 3) -> str:
    """The entries of a list of an experiment, in words, a few per line."""
    names = [(known or {}).get(value, str(value)) for value in values]
    return ",\n".join(", ".join(names[k:k + per_line]) for k in range(0, len(names), per_line)) if names else "–"


def _versions(values: list) -> str:
    variants_listed = [value for value in values if value != "design"]
    parts = (["the design bridge"] if "design" in values else []) + (
        [f"variant{'s' if len(variants_listed) > 1 else ''} " + ", ".join(map(str, variants_listed))] if variants_listed else [])
    return ",\n".join(parts) if parts else "–"


SET_TITLE = {"train": "training", "val": "validation", "test": "test", "held_back": "held back"}
RUN_KIND = {"synthetic": "three-minute synthetic runs", "recorded": "the record as recorded"}


def figure_experiments(experiments: dict):
    """Experiments as tables: ``experiments`` maps a title to the record of an experiment
    (:meth:`vsgnn.dataset.DataSet.record`). One row per set, with the lists that define it and
    the runs and units they select."""
    headers = ["set", "bridges", "bridge versions", "records", "modes", "runs are", "runs", "units"]
    widths = np.array([1.0, 1.3, 1.5, 2.7, 0.9, 1.9, 0.6, 1.1])
    left = np.concatenate([[0.0], np.cumsum(widths)])
    fig, axes = plt.subplots(len(experiments), 1, figsize=(10, 0.4 + 2.8 * len(experiments)), constrained_layout=True, squeeze=False)
    for ax, (title, told) in zip(axes[:, 0], experiments.items()):
        sets = list(told["sets"].items())
        for column, header in enumerate(headers):
            ax.text(left[column] + 0.08, len(sets) + 0.28, header, ha="left", va="center", fontsize=8, color=MUTED)
        ax.plot([0, left[-1]], [len(sets), len(sets)], color=AXIS, lw=0.8)
        for row, (name, of_set) in enumerate(sets):
            y = len(sets) - 1 - row
            empty = not of_set["runs"]
            face, _, _ = FEEDS[name]
            ax.add_patch(Rectangle((0.08, y + 0.36), 0.16, 0.28, facecolor="white" if empty else face,
                                   edgecolor=AXIS if empty else face, lw=0.8))
            unit = of_set["unit"] if of_set["units"] != 1 else of_set["unit"].rstrip("s")
            cells = [SET_TITLE[name], _listed(of_set["bridges"], BRIDGE_TITLE), _versions(of_set["versions"]),
                     _listed(of_set["records"], RECORD_TITLE, per_line=2), _listed(of_set["modes"]),
                     "–" if empty else _listed([RUN_KIND[kind] for kind in of_set["kinds"]], per_line=1),
                     "–" if empty else f"{len(of_set['runs']):,}", "–" if empty else f"{of_set['units']:,} {unit}"]
            for column, cell in enumerate(cells):
                ax.text(left[column] + (0.32 if column == 0 else 0.08), y + 0.5, cell, ha="left", va="center", fontsize=8,
                        color=MUTED if empty and column else INK, linespacing=1.25)
            ax.plot([0, left[-1]], [y, y], color=GRID, lw=0.8)
        held = "variants held back" if told["hold_back_variants"] else "no variant held back"
        fitted_on = {"data_set": "the whole data set", "training_set": "its training set"}[told["normaliser"]["fitted_on"]]
        ax.set_title(f"{title}: `{told['name']}`\n{held}; normaliser {told['normaliser']['hash']}, fitted on {fitted_on}",
                     fontsize=9.5, linespacing=1.4)
        ax.set_xlim(0, left[-1])
        ax.set_ylim(-0.05, len(sets) + 0.6)
        ax.axis("off")
    return fig


def figure_core_matrices(apart: dict, differences: dict, limit: float):
    """M, C and K of the physics core against OpenSees, per bridge. ``apart`` maps a bridge name
    to ``{"M" | "C" | "K": map}``, each map how far every entry of the core's matrix is from
    that of OpenSees as a share of the largest entry (:func:`vsgnn.verify.matrix_distance`), and
    ``differences`` to :func:`vsgnn.verify.core_matrix_differences`. Every entry is shaded on a
    logarithmic scale that ends at ``limit``; where the two are the same to the last bit the
    map stays white."""
    names = list(apart)
    floor = 1.0e-18
    fig, axes = plt.subplots(len(names), 3, figsize=(10, 0.5 + 3.05 * len(names)), constrained_layout=True, squeeze=False)
    shading = None
    for row, name in enumerate(names):
        for column, which in enumerate("MCK"):
            ax = axes[row, column]
            distance = np.asarray(apart[name][which])
            shown = np.ma.masked_where(distance == 0.0, np.log10(np.clip(distance, floor, None)))
            shading = ax.imshow(shown, cmap="Blues", vmin=np.log10(floor), vmax=np.log10(limit), interpolation="nearest")
            largest = differences[name][f"{which} against opensees"]
            ax.set_title(f"{BRIDGE_TITLE[name]}, {which}: " + (f"{largest:.1e} at most" if largest else "the same to the last bit"),
                         fontsize=9, fontweight="normal")
            ax.grid(False)
            ax.set_xticks([])
            ax.set_yticks([])
            for side in ("top", "right"):
                ax.spines[side].set_visible(True)
            if column == 0:
                ax.set_ylabel(f"{len(distance)} x {len(distance)} degrees of freedom")
    bar = fig.colorbar(shading, ax=axes, location="bottom", fraction=0.035, pad=0.02, aspect=50)
    ticks = np.arange(np.log10(floor), np.log10(limit) + 0.5, 3.0)
    bar.set_ticks(ticks)
    bar.set_ticklabels([f"1e{int(tick)}" + (" (the limit)" if np.isclose(tick, np.log10(limit)) else "") for tick in ticks])
    bar.set_label("difference between the core and OpenSees, as a share of the largest entry of the matrix (white: none at all)")
    bar.outline.set_visible(False)
    return fig


def _envelope(values: np.ndarray, block: int) -> np.ndarray:
    """The largest value in every block of ``block`` samples: a long history thinned out for
    drawing without losing its peaks."""
    whole = len(values) // block * block
    return np.asarray(values[:whole]).reshape(-1, block).max(axis=1)


def figure_core_run(title: str, dt: float, joints: dict[str, int], window: tuple[float, float], linear_run: dict,
                    nonlinear_run: dict):
    """One run of the physics core against OpenSees, with nonlinearity off (left) and with the
    stored forces of a nonlinear run fed in (right).

    Each of ``linear_run`` and ``nonlinear_run`` holds ``title``, ``truth`` (n_steps + 1,
    n_nodes, 2) [m], the displacement of OpenSees about the dead-load state, and ``core``: a
    dict of label -> (displacement of the core, its distance from OpenSees at every step in mm,
    colour, line style), drawn in that order (the distances from
    :func:`vsgnn.verify.distance_mm`). ``joints`` names the joints that are drawn, what each is
    -> its node: their vertical displacement within ``window`` [s], and below them the distance
    of each core over the whole run, on a logarithmic scale.
    """
    fig, axes = plt.subplots(len(joints) + 1, 2, figsize=(10, 2.9 * (len(joints) + 1)), constrained_layout=True, sharex="row",
                             squeeze=False)
    block = 200
    for column, run in enumerate((linear_run, nonlinear_run)):
        truth = run["truth"]
        time = np.arange(len(truth)) * dt
        inside = (time >= window[0]) & (time <= window[1])
        for row, (what, joint) in enumerate(joints.items()):
            ax = axes[row, column]
            ax.plot(time[inside], 1e3 * truth[inside, joint, 1], color=LIGHT_BLUE, lw=5.0, solid_capstyle="butt")
            for found, _, colour, style in run["core"].values():
                ax.plot(time[inside], 1e3 * found[inside, joint, 1], color=colour, lw=1.3, ls=style)
            ax.set_ylabel("vertical displacement [mm]")
            ax.set_title(f"{run['title']}\n{what}" if row == 0 else what, fontsize=9)
        ax = axes[-1, column]
        thinned = time[:len(time) // block * block:block]
        for _, distance, colour, style in run["core"].values():
            ax.semilogy(thinned, np.clip(_envelope(distance, block), 1e-12, None), color=colour, lw=1.1, ls=style)
        ax.axvspan(*window, color=GRID, zorder=0)
        ax.set_ylim(1e-11, 1e3)
        ax.set_ylabel("distance from OpenSees [mm]")
        ax.set_xlabel("time [s]")
        ax.set_title("the whole run, at these joints (grey: the stretch drawn above)", fontsize=9, fontweight="normal")
        fig.legend(handles=[Line2D([], [], color=LIGHT_BLUE, lw=5.0, label="OpenSees")]
                   + [Line2D([], [], color=colour, lw=1.3, ls=style, label=label) for label, (_, _, colour, style) in run["core"].items()],
                   loc="outside lower left" if column == 0 else "outside lower right", ncol=2, fontsize=8)
    fig.suptitle(title, x=0.012, ha="left", fontsize=10, fontweight="bold")
    return fig


def figure_floor(rows: list[dict], groups: list[str], highlighted: list[str], damping_ratio: float):
    """The design-parameter floor from the rows of :func:`vsgnn.verify.core_floor`: per bridge
    (rows of panels) and node group (columns), the NMSE of the core given design parameters, for
    every variant and record. The records ``highlighted`` (the validation records) are drawn in
    colour, the others quietly. The bar beside every variant is the hand estimate
    (:func:`vsgnn.verify.frequency_shift_estimate`) for the shift of its first frequency at
    ``damping_ratio``, which is written under the variant."""
    names = list(dict.fromkeys(row["geometry"] for row in rows))
    seeds_listed = list(dict.fromkeys(row["seed"] for row in rows))
    lowest = 3.0e-4
    fig, axes = plt.subplots(len(names), len(groups), figsize=(10, 0.9 + 2.6 * len(names)), constrained_layout=True,
                             sharey=True, squeeze=False)
    for row_at, name in enumerate(names):
        for column, group in enumerate(groups):
            ax = axes[row_at, column]
            ticks = []
            for at, seed in enumerate(seeds_listed):
                of_variant = [row for row in rows if row["geometry"] == name and row["seed"] == seed]
                quiet = [max(row["nmse"][group], lowest) for row in of_variant if row["record"] not in highlighted]
                loud = [max(row["nmse"][group], lowest) for row in of_variant if row["record"] in highlighted]
                ax.plot([at - 0.12] * len(quiet), quiet, color=QUIET, marker="o", ms=4.5, mec="white", mew=0.8, ls="none", zorder=3)
                ax.plot([at - 0.12] * len(loud), loud, color=BRIDGE_COLOUR[name], zorder=4, **{**DOT, "ms": 6.5, "mew": 1.0})
                ax.plot([at + 0.10, at + 0.34], [max(of_variant[0]["estimates"][0], lowest)] * 2, color=INK, lw=2.0,
                        solid_capstyle="butt", zorder=3)
                ticks.append(f"{seed}\n{100 * of_variant[0]['frequency_shifts'][0]:+.2f} %")
            ax.axhline(1.0, color=INK, lw=0.8, ls=(0, (4, 3)))
            ax.set_yscale("log")
            ax.set_ylim(lowest * 0.8, 3.0)
            ax.set_xlim(-0.6, len(seeds_listed) - 0.4)
            ax.set_xticks(range(len(seeds_listed)))
            ax.set_xticklabels(ticks, fontsize=7)                         # every bridge has its own shifts
            ax.grid(axis="x", visible=False)
            if row_at == 0:
                ax.set_title(f"{group} nodes" if group != "all" else "all nodes", fontsize=9.5)
            if row_at == len(names) - 1:
                ax.set_xlabel("variant, and its first frequency\nagainst what the core is given", fontsize=8)
            if column == 0:
                ax.set_ylabel(f"{BRIDGE_TITLE[name]}\nNMSE of the displacements")
    fig.legend(handles=[
        Line2D([], [], color=MUTED, label=f"{', '.join(RECORD_TITLE.get(name, name) for name in highlighted)} as recorded (validation), "
                                          "in the bridge's colour", **{**DOT, "ms": 6.5, "mew": 1.0}),
        Line2D([], [], color=QUIET, marker="o", ms=4.5, mec="white", ls="none", label="a training record as recorded"),
        Line2D([], [], color=INK, lw=2.0, label=f"hand estimate from the first frequency, at {100 * damping_ratio:g} % damping"),
        Line2D([], [], color=INK, lw=0.8, ls=(0, (4, 3)), label="1: what predicting no motion at all scores")],
        loc="outside lower center", ncol=2)
    return fig


# =========================================================================== #
#  Graphs and features
# =========================================================================== #
#: A bearing node and its support edge, by the kind of bearing.
KIND_COLOUR = {"elastomer": INK, "linear": INK, "spring": BLUE, "stop": ORANGE, "free": QUIET}
KIND_LABEL = {"elastomer": "an elastomer, which can lift off", "linear": "a linear spring, which cannot", "spring": "the horizontal spring",
              "stop": "a stop behind its gap", "free": "nothing: the support slides freely"}

#: The five kinds of things a model is given features of, with what one of them is called.
FEATURE_KINDS = {"joint": "a joint", "member": "a member edge", "bearing": "a bearing node", "support": "a support edge",
                 "globals": "the whole bridge"}


def figure_graphs(bridges: dict, graphs_: dict, kinds: dict):
    """The two graphs of every bridge. ``bridges`` maps a name to its bridge, for
    the drawing only: no coordinate is a model input. ``graphs_`` maps it to its
    :class:`vsgnn.graphs.Graph` and ``kinds`` to the kind of each of its bearing nodes.

    A joint is a dot, filled where it carries a sensor. A bar is a line and stands for two member
    edges, one each way. A bearing node is a square, and its one support edge an arrow to its
    support node: the direction along which the force of the bearing acts on that joint."""
    fig, axes = plt.subplots(len(bridges), 1, figsize=(10, 0.9 + 1.55 * len(bridges)), constrained_layout=True, squeeze=False)
    longest = max(float(np.ptp(bridge.nodes[:, 0])) for bridge in bridges.values())
    seen = []
    for ax, (name, bridge) in zip(axes[:, 0], bridges.items()):
        graph = graphs_[name]
        draw_truss(ax, bridge, colour=AXIS, lw=1.1)
        sensor = graph.sensor.numpy()
        ax.plot(bridge.nodes[~sensor, 0], bridge.nodes[~sensor, 1], color="white", marker="o", ms=4.5, mec=INK, mew=0.9, ls="none", zorder=4)
        ax.plot(bridge.nodes[sensor, 0], bridge.nodes[sensor, 1], color=BLUE, marker="o", ms=5.5, mec="white", mew=0.9, ls="none", zorder=5)
        for joint, direction, kind in zip(graph.support_node.tolist(), graph.core.direction.numpy(), kinds[name]):
            # The bearing node, where the edge comes from: below its support node, or beside it and clear of the next joint.
            at = bridge.nodes[joint] - (4.2 if direction[0] == 0.0 else 3.3) * direction
            ax.annotate("", xy=bridge.nodes[joint], xytext=at, zorder=3,
                        arrowprops=dict(arrowstyle="-|>", color=KIND_COLOUR[kind], lw=1.2, shrinkA=3.5, shrinkB=3.5, mutation_scale=9))
            ax.plot(*at, color=KIND_COLOUR[kind], marker="s", ms=6, mec="white", mew=1.0, ls="none", zorder=4)
            seen += [kind] if kind not in seen else []
        ax.set_title(f"{BRIDGE_TITLE[name]}.  Main graph: {graph.n_joints} joints, {graph.n_member_edges} member edges "
                     f"({bridge.n_members} bars, each in both directions).  Support graph: {graph.n_bearing_nodes} bearing nodes, "
                     "one support edge each", fontsize=8.5, fontweight="normal")
        ax.set_aspect("equal")
        left = float(bridge.nodes[:, 0].min())
        ax.set_xlim(left - 7.5, left + longest + 7.5)                  # every bridge to the same scale
        ax.set_ylim(-7.0, float(bridge.nodes[:, 1].max()) + 1.5)
        bare(ax)
        ax.set_xticks([])
        ax.spines["bottom"].set_visible(False)
    fig.legend(handles=[Line2D([], [], color="white", marker="o", ms=4.5, mec=INK, mew=0.9, ls="none", label="joint"),
                        Line2D([], [], color=BLUE, marker="o", ms=5.5, mec="white", ls="none", label="joint with a sensor"),
                        *(Line2D([], [], color=KIND_COLOUR[kind], marker="s", ms=6, mec="white", lw=1.2,
                                 label=f"bearing node and support edge: {KIND_LABEL[kind]}") for kind in KIND_COLOUR if kind in seen)],
               loc="outside lower center", ncol=3)
    return fig


def features_of_stages(features: dict, made: dict) -> tuple[dict, dict]:
    """What :func:`figure_features` draws of one bridge, as its ``counts`` and its ``stages``.
    ``features`` maps "as_built" (stage 1) and "design" (stage 2) to the features of a
    model in that stage (:class:`vsgnn.graphs.Features`), and ``made`` the same to the graphs
    they made of the bridge. A bar is listed once: the first half of the member edges are the
    bars from their first joint to their second, the second half the same bars on their way back."""
    graph = made["as_built"]
    counts = {"joint": graph.n_joints, "member": graph.n_member_edges, "bearing": graph.n_bearing_nodes,
              "support": graph.n_bearing_nodes, "globals": graph.n_graphs}
    bars = graph.n_member_edges // 2
    stages = {stage: {"mass": of_stage.column(made[stage], "joint", "mass").tolist(),
                      "EA": of_stage.column(made[stage], "member", "EA")[:bars].tolist(),
                      "EA/L": of_stage.column(made[stage], "member", "EA/L")[:bars].tolist()} for stage, of_stage in features.items()}
    return counts, stages


def figure_features(groups: dict, counts: dict, stages: dict, title: str):
    """What a model is given, and what the two stages change in it.

    Top: per kind of node and edge its inputs as :attr:`vsgnn.graphs.Features.groups` names
    them, with the number of columns of each; ``counts`` says how many joints, member edges,
    bearing nodes, support edges and graphs the bridge has. Bottom: the three inputs of joints and
    bars that differ between the stages (the Rayleigh pair of the bridge differs as well), normalised: ``stages`` maps "as_built" (stage 1) and "design" (stage 2)
    to ``mass`` per joint and ``EA`` and ``EA/L`` per bar. :func:`features_of_stages` reads
    both from the graphs of a bridge."""
    fig = plt.figure(figsize=(10, 6.6))
    listing = fig.add_axes([0.01, 0.43, 0.98, 0.49])
    listing.axis("off")
    listing.set_xlim(0, len(FEATURE_KINDS))
    lines = max(len(of_kind) for of_kind in groups.values()) + 2.4
    listing.set_ylim(0, lines)
    for column, (kind, called) in enumerate(FEATURE_KINDS.items()):
        of_kind = groups[kind]
        width = sum(len(group.columns) for group in of_kind)
        listing.text(column + 0.03, lines - 0.55, f"{called[0].upper()}{called[1:]}", fontsize=9.5, fontweight="bold", va="center")
        listing.text(column + 0.03, lines - 1.3, f"{counts[kind]} on this bridge, {width} inputs each" if width else "no inputs",
                     fontsize=7.5, color=MUTED, va="center")
        listing.plot([column + 0.03, column + 0.95], [lines - 1.75, lines - 1.75], color=AXIS, lw=0.8)
        for row, group in enumerate(of_kind):
            colour = BLUE if group.live else INK
            listing.text(column + 0.085, lines - 2.35 - row, str(len(group.columns)), fontsize=7.6, va="center", ha="right", color=colour)
            listing.text(column + 0.105, lines - 2.35 - row, group.what, fontsize=7.6, va="center", color=colour)
    listing.text(0.03, 0.15, "ink: stays the same over a run.   ", fontsize=7.6, color=INK, va="center")
    listing.text(1.02, 0.15, "blue: changes with every step (measured up to the step that is estimated; the model's own state up to "
                 "the step before).", fontsize=7.6, color=BLUE, va="center")

    shown = [("mass", "Mass of every joint", "joint"), ("EA", "EA of every bar", "bar"), ("EA/L", "EA over length of every bar", "bar")]
    for column, (key, heading, what) in enumerate(shown):
        ax = fig.add_axes([0.065 + 0.32 * column, 0.11, 0.27, 0.22])
        design, as_built = np.asarray(stages["design"][key]), np.asarray(stages["as_built"][key])
        number = np.arange(len(design))
        ax.plot(number, design, color=INK, marker="_", ms=5, mew=1.1, ls="none", zorder=3)
        ax.plot(number, as_built, color=BLUE, marker="o", ms=3.4, mec="white", mew=0.5, ls="none", zorder=4)
        ax.set_title(heading, fontsize=8.5, fontweight="normal")
        ax.set_xlabel(what, fontsize=8)
        if column == 0:
            ax.set_ylabel("input (normalised)", fontsize=8)
        ax.tick_params(labelsize=7.5)
    fig.legend(handles=[Line2D([], [], color=BLUE, marker="o", ms=4.5, mec="white", ls="none", label="stage 1, the baseline: as built"),
                        Line2D([], [], color=INK, marker="_", ms=7, mew=1.2, ls="none", label="stage 2: the design value")],
               loc="lower center", ncol=2, bbox_to_anchor=(0.5, 0.0))
    fig.text(0.012, 0.375, "The two stages differ in these three inputs and in the Rayleigh pair of the bridge:", fontsize=9, fontweight="bold")
    fig.suptitle(title, x=0.012, ha="left", fontsize=10, fontweight="bold")
    return fig


#: How the quantities of :func:`figure_normaliser_stages` are written: a factor on the SI value, and the unit.
STAGE_UNITS = {"node_mass": (1e-3, "t"), "member_EA": (1e-9, "GN"), "member_EA_over_L": (1e-6, "MN/m")}


def figure_normaliser_stages(design: dict, as_built: dict, names=tuple(STAGE_UNITS)):
    """The scales of node mass, EA and EA over length in both stages: ``design`` and ``as_built``
    are the ``normaliser`` blocks of two descriptions of a training set
    (:func:`vsgnn.verify.training_set`), fitted on design and on as-built masses and EA. Of
    ``design`` only these three scales are read. Per quantity: the shared scale of each stage in
    SI units, and where the values of each bridge lie on that scale (dot: their mean, bar: one
    standard deviation either side; hollow for stage 2)."""
    bridges = list(as_built["by_geometry"])
    fig, axes = plt.subplots(len(names), 2, figsize=(10, 0.95 + 1.28 * len(names)), gridspec_kw={"width_ratios": [1.25, 1]}, squeeze=False)
    fig.subplots_adjust(left=0.012, right=0.985, top=0.89, bottom=0.15, hspace=0.3, wspace=0.03)
    stages = [("stage 2, design", design, False), ("stage 1, as built", as_built, True)]
    for (table, spread), name in zip(axes, names):
        factor, unit = STAGE_UNITS[name]
        table.axis("off")
        table.set_xlim(0, 1)
        table.set_ylim(0, 3)
        table.text(0.0, 2.5, name.replace("_", " ").replace("EA over L", "EA over length"), fontsize=9, fontweight="bold", va="center")
        for x, align, heading in ((0.50, "right", "mean"), (0.66, "right", "standard\ndeviation"), (0.98, "right", "smallest to largest")):
            table.text(x, 2.5, heading, fontsize=7.5, color=MUTED, ha=align, va="center")
        for row, (label, block, solid) in enumerate(stages):
            scale = block["scales"][name]
            cells = [(0.0, "left", label), (0.50, "right", f"{factor * scale['mean']:.4g} {unit}"),
                     (0.66, "right", f"{factor * scale['std']:.4g} {unit}"),
                     (0.98, "right", f"{factor * scale['low']:.4g} to {factor * scale['high']:.4g} {unit}")]
            for x, align, text in cells:
                table.text(x, 1.55 - 0.85 * row, text, fontsize=8, ha=align, va="center", fontweight="bold" if solid and x == 0 else "normal")
            for k, bridge in enumerate(bridges):
                of_bridge = block["by_geometry"][bridge][name]
                y = (1.55 - 0.85 * row) + 0.2 * ((len(bridges) - 1) / 2 - k)
                spread.plot([of_bridge["normalised_mean"] - of_bridge["normalised_std"], of_bridge["normalised_mean"] + of_bridge["normalised_std"]],
                            [y, y], color=BRIDGE_COLOUR[bridge], lw=1.6, alpha=1.0 if solid else 0.55)
                spread.plot(of_bridge["normalised_mean"], y, color=BRIDGE_COLOUR[bridge] if solid else "white", marker="o", ms=5,
                            mec="white" if solid else BRIDGE_COLOUR[bridge], mew=1.0, ls="none", zorder=4)
        spread.axvline(0, color=AXIS, lw=0.8)
        for at in (-1, 1):
            spread.axvline(at, color=AXIS, lw=0.8, ls=(0, (2, 2)))
        spread.set_ylim(0, 3)
        spread.set_xlim(-3.2, 3.2)
        spread.set_yticks([])
        spread.grid(False)
        spread.spines["left"].set_visible(False)
        spread.tick_params(labelsize=7.5)
        if name != names[-1]:
            spread.set_xticklabels([])
    axes[0, 1].set_title("Each bridge on the shared scale of its stage", fontsize=8.5, fontweight="normal", color=MUTED)
    axes[-1, 1].set_xlabel("normalised units")
    fig.legend(handles=[*(Line2D([], [], color=BRIDGE_COLOUR[bridge], lw=1.6, marker="o", ms=5, mec="white", label=BRIDGE_TITLE[bridge])
                          for bridge in bridges),
                        Line2D([], [], color="white", marker="o", ms=5, mec=INK, ls="none", label="hollow: stage 2"),
                        Line2D([], [], color=INK, marker="o", ms=5, mec="white", ls="none", label="filled: stage 1")],
               loc="lower right", ncol=len(bridges) + 2, bbox_to_anchor=(0.985, 0.0))
    fig.suptitle(f"The three scales that are fitted again, in both stages ({as_built['units']:,} training windows; the normaliser of "
                 f"stage 1 is {as_built['hash']})", x=0.012, ha="left", fontsize=10, fontweight="bold")
    return fig


def figure_message_passing(rows: list[dict], limit: float, bridges=("1span", "2span", "3span")):
    """The checks of message passing, one line per model, builder and variant (``rows`` of
    :func:`vsgnn.verify.message_passing_check`): its number of weights, and on a logarithmic axis
    how far a bridge by itself is from the same bridge in a batch, and how far the outputs move
    when every node and edge is renumbered. ``limit`` is what both are held to. A builder that a
    model does not have (`gcn` on the hybrid) leaves its lines empty."""
    rungs = list(dict.fromkeys(row["rung"] for row in rows))
    lines = list(dict.fromkeys((row["builder"], row["variant"]) for row in rows))
    fig, axes = plt.subplots(1, len(rungs), figsize=(10, 1.6 + 0.26 * len(lines)), sharex=True, squeeze=False)
    fig.subplots_adjust(left=0.2, right=0.985, top=0.8, bottom=0.2, wspace=0.75)
    floor = 1e-18                                                   # a difference of exactly zero is drawn here
    title = {"black_box": "The black box", "full_physics": "The hybrid's network"}
    gives = {"increment": "an increment per joint", "support_force": "a scalar per support edge"}
    for ax, rung in zip(axes[0], rungs):
        of_rung = {(row["builder"], row["variant"]): row for row in rows if row["rung"] == rung}
        for line, (builder, variant) in enumerate(lines):
            y = len(lines) - 1 - line
            if line and builder != lines[line - 1][0]:
                ax.axhline(y + 0.5, color=GRID, lw=0.8)
            ax.text(-0.02, y, f"{builder}, {variant}", transform=ax.get_yaxis_transform(), ha="right", va="center", fontsize=8,
                    color=INK if (builder, variant) in of_rung else QUIET)
            if (builder, variant) not in of_rung:
                ax.text(floor, y, "  not a builder of this model", ha="left", va="center", fontsize=7.5, color=MUTED)
                continue
            row = of_rung[builder, variant]
            ax.plot(max(row["batch_difference"], floor), y + 0.14, color=BLUE, **{**DOT, "ms": 5, "mew": 0.8})
            ax.plot(max(row["relabelling_difference"], floor), y - 0.14, color=ORANGE, marker="D", ms=4, mec="white", mew=0.8, ls="none")
            ax.text(-0.29, y, f"{row['weights']:,}", transform=ax.get_yaxis_transform(), ha="right", va="center", fontsize=8, color=MUTED)
        ax.text(-0.29, len(lines) - 0.3, "weights", transform=ax.get_yaxis_transform(), ha="right", va="bottom", fontsize=7.5, color=MUTED)
        ax.axvline(limit, color=INK, lw=1.0, ls=(0, (4, 2)))
        ax.text(limit, len(lines) - 0.3, f"limit {limit:g} ", ha="right", va="bottom", fontsize=7.5, color=INK)
        shapes = next(iter(of_rung.values()))["shapes"]
        given = "increment" if shapes[bridges[0]]["increment"] is not None else "support_force"
        sizes = " / ".join("×".join(map(str, shapes[name][given])) for name in bridges)
        ax.set_title(f"{title[rung]}: {gives[given]}\n{sizes} on the three bridges; damping "
                     f"{'×'.join(map(str, shapes[bridges[0]]['damping']))} each", fontsize=8.5, fontweight="normal", linespacing=1.4)
        ax.set_xscale("log")
        ax.set_xlim(floor / 3, 1e-6)
        ax.set_ylim(-0.6, len(lines) + 0.3)
        ax.set_yticks([])
        ax.grid(axis="y", visible=False)
        ax.spines["left"].set_visible(False)
        ax.set_xlabel("largest difference of an output", fontsize=8)
        ax.tick_params(labelsize=7.5)
    fig.legend(handles=[Line2D([], [], color=BLUE, label="a bridge by itself against the same bridge in a batch of three", **{**DOT, "ms": 5, "mew": 0.8}),
                        Line2D([], [], color=ORANGE, marker="D", ms=4, mec="white", ls="none", label="every node and edge renumbered")],
               loc="lower center", ncol=2, bbox_to_anchor=(0.5, 0.0))
    fig.suptitle("The same weights on the three bridges, and the same outputs under any numbering (float64)", x=0.012, ha="left",
                 fontsize=10, fontweight="bold")
    return fig


# =========================================================================== #
#  A trained model
# =========================================================================== #
GROUP_TITLE = {"all": "all joints", "measured": "measured", "unmeasured": "unmeasured", "support": "support region"}

#: The smallest error the horizon figure draws [mm]: a thousandth of a millimetre.
HORIZON_FLOOR_MM = 1.0e-3
DIRECTION = ("horizontal", "vertical")
DASHED = (0, (4, 3))


def figure_learning_curves(runs: dict[str, dict]):
    """How training runs went, label -> the results of a run (`results.json` of
    :mod:`vsgnn.train`). Left the loss of single steps per epoch, on normalised values: the
    term over all nodes on the training windows (with the state noise the run trains with) and,
    dashed, on the validation events (without noise), and dotted the damping term of training.
    Right the validation rollout NMSE of the group the checkpoint is chosen on, with a dot on
    the epoch that is kept and a line at 1, which is what a bridge that does not move scores."""
    fig, (loss, rolled) = plt.subplots(1, 2, figsize=(10, 4.3), constrained_layout=True)
    on = next(iter(runs.values()))["best"]["on"]
    colours = dict(zip(runs, (BLUE, ORANGE, AQUA)))
    for label, results in runs.items():
        history, colour = results["history"], colours[label]
        epochs = [epoch["epoch"] for epoch in history]
        validated = [epoch for epoch in history if "selected" in epoch]
        loss.semilogy(epochs, [epoch["train"]["all"] for epoch in history], color=colour)
        with_loss = [epoch for epoch in validated if "validation_loss" in epoch]
        if with_loss:
            loss.semilogy([epoch["epoch"] for epoch in with_loss], [epoch["validation_loss"]["all"] for epoch in with_loss], color=colour, lw=1.4,
                          ls="--")
        loss.semilogy(epochs, [epoch["train"]["damping"] for epoch in history], color=colour, lw=1.2, ls=":")
        rolled.semilogy([epoch["epoch"] for epoch in validated], [epoch["validation"][on]["nmse"] for epoch in validated], color=colour)
        rolled.plot([results["best"]["epoch"]], [results["best"]["selected"]], color=colour, **DOT)
    rolled.axhline(1.0, color=INK, lw=0.8, ls=DASHED)
    loss.set_title("Loss of single steps, with the true history given")
    loss.set_ylabel("mean squared error of normalised values")
    rolled.set_title(f"Validation rollout over whole events, {on} joints")
    rolled.set_ylabel("NMSE of the displacements")
    for ax in (loss, rolled):
        ax.set_xlabel("epoch")
        ax.xaxis.get_major_locator().set_params(integer=True)
    fig.legend(handles=[*(Patch(color=colour, label=label) for label, colour in colours.items()),
                        Line2D([], [], color=MUTED, label="training windows, all nodes (with the state noise)"),
                        Line2D([], [], color=MUTED, lw=1.4, ls="--", label="validation events, all nodes (without noise)"),
                        Line2D([], [], color=MUTED, lw=1.2, ls=":", label="training windows, damping term"),
                        Line2D([], [], color=MUTED, label="the checkpoint that is kept", **DOT),
                        Line2D([], [], color=INK, lw=0.8, ls=DASHED, label="1: the frozen bridge")], loc="outside lower center", ncol=3)
    return fig


def _stairs(ax, horizon: dict, who: str, group: str, **look) -> None:
    """The RMSE of ``who`` over the stretches of a rollout (``by_horizon`` of an evaluation), as
    steps over each stretch; a stretch without a number is left out."""
    edges = [max(edge, 1) for edge in horizon["edges"]]                                 # the first stretch starts at step 1 on a log axis
    values = [np.nan if stretch["rmse_mm"] is None else stretch["rmse_mm"] for stretch in horizon[who][group]]
    ax.stairs(values, edges, baseline=None, **look)


def _horizon_axes(fig, axes, title: str) -> None:
    """The axes, the legend and the title of a figure with a panel of :func:`_stairs` per group of joints."""
    for ax, name in zip(axes, GROUP_TITLE.values()):
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_title(name, fontsize=9.5)
        ax.set_xlabel("steps since the start")
    # The first stretch is the warm-up, in which a rollout is given the truth: its zero does not set the axis.
    axes[0].set_ylim(bottom=HORIZON_FLOOR_MM)
    axes[0].set_ylabel("RMSE of the displacements [mm]")
    fig.legend(*axes[0].get_legend_handles_labels(), loc="outside lower center", ncol=4)
    fig.suptitle(title, x=0.012, ha="left", fontsize=10, fontweight="bold")


def figure_horizon(found: dict, title: str):
    """The error of a rollout against how long it has run, from the evaluation ``found`` of a
    run (``validation`` of `results.json`): a panel per group of joints with the RMSE in mm
    over each stretch of steps since the start, for the model rolled out, a bridge that does not move,
    persistence (the true state of the step before, one step ahead) and the model one step at a
    time with the true history."""
    drawn = (("frozen", "the frozen bridge", INK, 0.9, DASHED), ("persistence", "persistence, one step", QUIET, 1.6, "-"),
             ("one_step", "the model, one step at a time", BLUE, 1.0, ":"), ("model", "the model, rolled out", BLUE, 2.0, "-"))
    fig, axes = plt.subplots(1, len(GROUP_TITLE), figsize=(10, 3.4), constrained_layout=True, sharey=True)
    for ax, group in zip(axes, GROUP_TITLE):
        for who, label, colour, width, style in drawn:
            _stairs(ax, found["by_horizon"], who, group, color=colour, lw=width, ls=style, label=label)
    _horizon_axes(fig, axes, title)
    return fig


def figure_contact_error(runs: dict[str, dict]):
    """The error of a rollout during contact steps against the error elsewhere, label -> the
    evaluation of a run (``validation`` of `results.json`): per group of joints a bar for the
    RMSE in mm over the steps at which a bearing is lifted or a stop is closed, and one for all
    other steps; the mark on a bar is what a bridge that does not move scores over the same steps."""
    fig, axes = plt.subplots(1, len(runs), figsize=(10, 3.6), constrained_layout=True, sharey=True, squeeze=False)
    groups = list(GROUP_TITLE)
    at = np.arange(len(groups))
    for ax, (label, found) in zip(axes[0], runs.items()):
        for shift, when, colour in ((-0.2, "during", ORANGE), (0.2, "elsewhere", BLUE)):
            of = found["by_contact"][when]
            # A run without a single contact step has nothing to score there: no bar.
            ax.bar(at + shift, [np.nan if of["model"][group]["rmse_mm"] is None else of["model"][group]["rmse_mm"] for group in groups],
                   width=0.36, color=colour)
            ax.plot(at + shift, [np.nan if of["frozen"][group]["rmse_mm"] is None else of["frozen"][group]["rmse_mm"] for group in groups],
                    color=INK, marker="_", ms=16, mew=1.6, ls="none")
        ax.set_xticks(at)
        ax.set_xticklabels([GROUP_TITLE[group] for group in groups])
        ax.grid(axis="x", visible=False)
        ax.set_title(label)
    axes[0, 0].set_ylabel("RMSE of the displacements [mm]")
    fig.legend(handles=[Patch(color=ORANGE, label="the model, during contact steps"), Patch(color=BLUE, label="the model, at all other steps"),
                        Line2D([], [], color=INK, marker="_", ms=16, mew=1.6, ls="none", label="the frozen bridge over the same steps")],
               loc="outside lower center", ncol=3)
    return fig


def figure_histories(events: dict, joints: dict[str, dict[str, tuple[int, int]]], windows: dict[str, tuple[float, float]], title: str,
                     rows: dict[str, tuple[str, str]] | None = None, marked: dict[str, tuple[float, str]] | None = None):
    """Displacements in mm, predicted against true. ``events``: bridge -> an event of
    :func:`vsgnn.train.events`; ``joints``: bridge -> what a joint is -> (its number, 0 for the
    horizontal and 1 for the vertical direction); ``windows``: bridge -> the stretch of time
    that is drawn [s]. A row per bridge and a panel per joint: the truth as a wide light line,
    the rollout of the model on it, and at the foot a strip where the bridge is in contact.

    Where the rows are not bridges (two models over one event, say), ``rows`` says what each is
    called and the colour of its rollout, key -> (name, colour). Such rows are read against
    each other, so the panels of a column then share one scale.

    ``marked`` puts a dashed line at an instant in every panel of a row, key -> (the time [s],
    what the instant is); what the instants are stands in the legend."""
    named = rows or {name: (BRIDGE_TITLE[name], BRIDGE_COLOUR[name]) for name in events}
    columns = max(len(of_bridge) for of_bridge in joints.values())
    fig, axes = plt.subplots(len(events), columns, figsize=(10, 0.5 + 2.5 * len(events)), constrained_layout=True, squeeze=False)
    drawn = []                                          # (panel, event, the steps of it that are drawn)
    for row, (name, event) in enumerate(events.items()):
        inside = (event.time >= windows[name][0]) & (event.time <= windows[name][1])
        for ax, (what, (joint, direction)) in zip(axes[row], joints[name].items()):
            ax.plot(event.time[inside], event.true[inside, joint, direction], color=LIGHT_BLUE, lw=4.5, solid_capstyle="butt")
            ax.plot(event.time[inside], event.predicted[inside, joint, direction], color=named[name][1], lw=1.2)
            ax.set_ylabel(f"{DIRECTION[direction]} displacement [mm]")
            # The name of a row that is a model has a line of its own: it is longer than that of a bridge.
            ax.set_title(what if ax is not axes[row, 0] else f"{named[name][0]}{': ' if rows is None else chr(10)}{what}", fontsize=9)
            if marked is not None and name in marked:
                ax.axvline(marked[name][0], color=INK, lw=1.0, ls="--", zorder=1)
            drawn.append((ax, event, inside))
        for ax in axes[row, len(joints[name]):]:
            ax.set_visible(False)
    shared = [[ax for ax in column if ax.get_visible()] for column in axes.T] if rows is not None else []
    limits = {ax: ax.get_ylim() for ax, _, _ in drawn} | {ax: _limits_for_all(panels) for panels in shared for ax in panels}
    for ax, event, inside in drawn:
        low, high = limits[ax]
        contact_strip(ax, event.time[inside], event.in_contact[inside], row=low - 0.06 * (high - low), colour=INK, height=0.05 * (high - low))
    for panels in shared:
        for ax in panels:
            ax.set_ylim(*_limits_for_all(panels))
    for ax in axes[-1]:
        ax.set_xlabel("time [s]")
    rolled = "the model, rolled out (in the bridge's colour)" if rows is None else "the model of the row, rolled out (in its colour)"
    instants = list(dict.fromkeys(what for _, what in (marked or {}).values()))
    fig.legend(handles=[Line2D([], [], color=LIGHT_BLUE, lw=4.5, label="OpenSees"), Line2D([], [], color=MUTED, lw=1.2, label=rolled),
                        Patch(color=INK, label="a bearing is lifted or a stop is closed"),
                        *(Line2D([], [], color=INK, lw=1.0, ls="--", label=what) for what in instants)], loc="outside lower center", ncol=3)
    fig.suptitle(title, x=0.012, ha="left", fontsize=10, fontweight="bold")
    return fig


def _limits_for_all(panels) -> tuple[float, float]:
    """The y-limits that hold what every one of ``panels`` shows."""
    limits = [ax.get_ylim() for ax in panels]
    return min(low for low, _ in limits), max(high for _, high in limits)


def _inside(event, window: tuple[float, float] | None) -> np.ndarray:
    """The steps of ``event`` within ``window`` [s] (all of them without one), as a mask."""
    return np.ones(len(event.time), dtype=bool) if window is None else (event.time >= window[0]) & (event.time <= window[1])


def peak_step(event, window: tuple[float, float] | None = None) -> int:
    """The step at which a joint of ``event`` is displaced furthest, within ``window`` [s] if one is given."""
    inside = np.flatnonzero(_inside(event, window))
    return int(inside[np.abs(event.true[inside]).max(axis=(1, 2)).argmax()])


def strongest_stretch(event, seconds: float) -> tuple[float, float]:
    """The stretch of ``seconds`` of ``event`` around its largest displacement, moved where it
    would leave the event; the whole event when that is shorter."""
    first = float(np.clip(event.time[peak_step(event)] - seconds / 2, event.time[0], max(event.time[-1] - seconds, event.time[0])))
    return first, min(first + seconds, float(event.time[-1]))


def stretch_from_first_contact(event, seconds: float, before: float) -> tuple[float, float]:
    """The stretch of ``seconds`` of ``event`` that begins ``before`` seconds ahead of its first
    step in contact, moved where it would leave the event; the whole event when that is
    shorter. Where a rollout leaves the truth at its first contacts, this is what shows
    it. Refused for an event without contact."""
    if not event.in_contact.any():
        raise ValueError("the event has no step in contact, so no stretch from its first contact")
    first = float(np.clip(event.time[int(event.in_contact.argmax())] - before, event.time[0], max(event.time[-1] - seconds, event.time[0])))
    return first, min(first + seconds, float(event.time[-1]))


def joints_to_show(event, bridge, with_sensor: bool = True) -> dict[str, tuple[int, int]]:
    """Three joints of ``event`` for :func:`figure_histories`, what each is -> (its number, 1
    for the vertical direction): of the joints with a sensor and of those without one (and
    outside the support region) the one that moves most vertically, and the support node that
    lifts furthest off its bearing. With ``with_sensor`` off the first is left out: the two
    that a model has to reconstruct."""
    vertical = np.abs(event.true[:, :, 1]).max(axis=0)
    measured = int(event.sensors[vertical[event.sensors].argmax()])
    away = np.flatnonzero(event.groups["unmeasured"] & ~event.groups["support"])
    without = int(away[vertical[away].argmax()])
    on_supports = np.array([support.node for support in bridge.supports])
    lifting = int(on_supports[event.true[:, on_supports, 1].max(axis=0).argmax()])
    return {**({f"joint {measured}, with a sensor": (measured, 1)} if with_sensor else {}),
            f"joint {without}, without a sensor": (without, 1), f"joint {lifting}, on a bearing": (lifting, 1)}


def busiest_edges(found: dict) -> dict[str, int]:
    """Of the elastomers and of the stops of a run, the support edge whose contact starts and
    ends most often, for :func:`figure_contact_distance`: what it is -> its number. ``found``
    is what :func:`vsgnn.verify.contact_distance` gives."""
    changes = np.abs(np.diff(np.asarray(found["in_contact"]).astype(int), axis=0)).sum(axis=0)
    shown = {}
    for kind, article in (("elastomer", "an"), ("stop", "a")):
        of_kind = [edge for edge, one in enumerate(found["kinds"]) if str(one) == kind]
        if of_kind:
            edge = max(of_kind, key=lambda edge: changes[edge])
            shown[f"support edge {edge}, {article} {kind}"] = edge
    return shown


def drawing_scale(event, window: tuple[float, float] | None = None, drawn_m: float = 1.5) -> float:
    """The round factor (1, 2 or 5 times a power of ten) by which the displacements of ``event``
    within ``window`` [s] (the whole event without one) are drawn larger, so that the largest
    of them is at most ``drawn_m`` metres of the drawing."""
    inside = _inside(event, window)
    largest = 1e-3 * max(float(np.abs(event.true[inside]).max()), float(np.abs(event.predicted[inside]).max()))
    exact = drawn_m / largest
    power = 10.0 ** np.floor(np.log10(exact))
    return float(max(factor for factor in (1.0, 2.0, 5.0) if factor * power <= exact * (1 + 1e-9)) * power)


def _deflected(bridge, displaced_mm: np.ndarray, scale: float) -> np.ndarray:
    """The two ends of every bar, (n_members, 2, 2) [m], with the displacements [mm] drawn ``scale`` times larger."""
    return (bridge.nodes + scale * 1e-3 * displaced_mm)[np.asarray(bridge.members)]


class _Frame:
    """The marks of one picture of a deflected bridge, which :func:`figure_frame` draws once and
    :func:`animate_event` moves from step to step."""

    def __init__(self, ax, event, bridge, scale: float):
        self.ax, self.event, self.bridge, self.scale = ax, event, bridge, scale
        self.without = np.flatnonzero(event.groups["unmeasured"])
        self.of_truth = ax.add_collection(LineCollection([], colors=QUIET, linewidths=3.2, capstyle="round"))
        self.of_model = ax.add_collection(LineCollection([], colors=BLUE, linewidths=1.3, capstyle="round"))
        (self.unmeasured,) = ax.plot([], [], color=BLUE, marker="o", ms=3.5, mec="white", mew=0.6, ls="none", zorder=4)
        (self.measured,) = ax.plot([], [], color=ORANGE, zorder=5, **{**DOT, "ms": 6.5, "mew": 1.0})

    def at(self, step: int) -> None:
        """Put every mark where the bridge is at ``step``."""
        event, bridge, scale = self.event, self.bridge, self.scale
        self.of_truth.set_segments(_deflected(bridge, event.true[step], scale))
        self.of_model.set_segments(_deflected(bridge, event.predicted[step], scale))
        placed = bridge.nodes + scale * 1e-3 * event.predicted[step]
        self.unmeasured.set_data(placed[self.without, 0], placed[self.without, 1])
        self.measured.set_data(placed[event.sensors, 0], placed[event.sensors, 1])
        self.ax.set_title(f"t = {event.time[step]:.3f} s, displacements drawn {scale:g} times larger"
                          + (" (in contact)" if event.in_contact[step] else ""), fontsize=9.5)


def _frame(event, bridge, scale: float):
    fig, ax = plt.subplots(figsize=(10, 2.7), constrained_layout=True)
    span = np.ptp(bridge.nodes[:, 0])
    frame = _Frame(ax, event, bridge, scale)
    draw_supports(ax, bridge, drop=2.6)
    bare(ax, bridge)
    ax.set_xlim(bridge.nodes[:, 0].min() - 0.04 * span, bridge.nodes[:, 0].max() + 0.04 * span)
    ax.set_ylim(bridge.nodes[:, 1].min() - 3.6, bridge.nodes[:, 1].max() + 2.2)
    ax.set_aspect("equal")
    fig.legend(handles=[Line2D([], [], color=QUIET, lw=3.2, label="OpenSees"), Line2D([], [], color=BLUE, lw=1.3, label="the model, rolled out"),
                        Line2D([], [], color=ORANGE, label="a joint with a sensor", **{**DOT, "ms": 6.5, "mew": 1.0}),
                        Line2D([], [], color=BLUE, marker="o", ms=3.5, mec="white", mew=0.6, ls="none", label="a joint without one")],
               loc="outside lower center", ncol=4)
    return fig, frame


def figure_frame(event, bridge, step: int, scale: float):
    """The bridge of ``event`` (:func:`vsgnn.train.events`) at one step, its displacements drawn
    ``scale`` times larger, which the title says: quietly where OpenSees puts it, in colour
    where the model puts it, with the joints that carry a sensor and those that do not marked
    differently on the model's."""
    fig, frame = _frame(event, bridge, scale)
    frame.at(step)
    return fig


def animate_event(event, bridge, path, window: tuple[float, float] | None = None, every: int = 20, scale: float | None = None,
                  fps: int = 15) -> pathlib.Path:
    """The bridge of ``event`` moving, as a GIF at ``path``: the picture of :func:`figure_frame`
    at every ``every``-th step of the whole event, or of ``window`` [s], with one factor for
    all of it (the round one of :func:`drawing_scale` unless ``scale`` is given). Returns the path."""
    path = pathlib.Path(path)
    scale = drawing_scale(event, window) if scale is None else scale
    fig, frame = _frame(event, bridge, scale)
    steps = np.flatnonzero(_inside(event, window))[::every]
    animation.FuncAnimation(fig, frame.at, frames=[int(step) for step in steps]).save(path, writer=animation.PillowWriter(fps=fps), dpi=100)
    plt.close(fig)
    return path


def figure_contact_distance(found: dict, dt: float, edges: dict[str, int], window: tuple[float, float], title: str):
    """The distance to contact that a support edge is given, from
    :func:`vsgnn.verify.contact_distance` on a stored run: a row per bearing of ``edges`` (what
    it is -> its support edge), over the whole run and within ``window`` [s]. Positive: pressed
    in or closed by that much; negative: open by that much; a line at zero, where contact
    starts and ends. The strip at the foot is where the run file has the bearing in contact."""
    time = dt * found["step"]
    inside = (time >= window[0]) & (time <= window[1])
    fig, axes = plt.subplots(len(edges), 2, figsize=(10, 0.6 + 2.6 * len(edges)), constrained_layout=True, squeeze=False,
                             gridspec_kw={"width_ratios": [1.5, 1]})
    for row, (what, edge) in enumerate(edges.items()):
        for ax, part in zip(axes[row], (slice(None), inside)):
            ax.plot(time[part], 1e3 * found["distance"][part, edge], color=BLUE, lw=1.1)
            ax.axhline(0.0, color=INK, lw=0.8, ls=DASHED)
            low, high = ax.get_ylim()
            contact_strip(ax, time[part], found["in_contact"][part, edge], row=low - 0.06 * (high - low), colour=ORANGE, height=0.05 * (high - low))
            ax.set_ylabel("distance to contact [mm]")
        axes[row, 0].set_title(f"{what}: the whole run", fontsize=9)
        axes[row, 1].set_title(f"{window[0]:g} to {window[1]:g} s", fontsize=9, fontweight="normal")
        axes[row, 0].axvspan(*window, color=GRID, zorder=0)
    for ax in axes[-1]:
        ax.set_xlabel("time [s]")
    fig.legend(handles=[Line2D([], [], color=BLUE, lw=1.1, label="the input of the support edge, in mm"),
                        Line2D([], [], color=INK, lw=0.8, ls=DASHED, label="zero: where contact starts and ends"),
                        Patch(color=ORANGE, label="in contact in the run file")], loc="outside lower center", ncol=3)
    fig.suptitle(title, x=0.012, ha="left", fontsize=10, fontweight="bold")
    return fig


def figure_tuning(series: dict[str, dict[str, list[list[float]]]], title: str, on: str, colours: dict[str, str] | None = None):
    """What a search over training settings gave: a panel per parameter, parameter -> value ->
    for every run at that value the validation rollout NMSE of its epochs, of the group of
    joints ``on``. Every epoch is a quiet dot and the best epoch of a run a strong one; the
    line at 1 is a bridge that does not move. An epoch without a finite number is left out. ``colours``
    gives the strong dots of a panel a colour of their own, panel -> colour, where a panel is a
    model that has a colour of its own in other figures."""
    fig, axes = plt.subplots(1, len(series), figsize=(10, 3.6), constrained_layout=True, sharey=True, squeeze=False,
                             gridspec_kw={"width_ratios": [max(len(values), 2) for values in series.values()]})
    for ax, (parameter, values) in zip(axes[0], series.items()):
        every, best = [], []
        for at, runs in enumerate(values.values()):
            for epochs in runs:
                finite = [value for value in epochs if value is not None and np.isfinite(value)]
                every += [(at, value) for value in finite]
                best += [(at, min(finite))] if finite else []
        ax.plot(*zip(*every), color=QUIET, marker="o", ms=4, mec="white", mew=0.6, ls="none", zorder=2)
        ax.plot(*zip(*best), color=(colours or {}).get(parameter, BLUE), zorder=3, **DOT)
        ax.axhline(1.0, color=INK, lw=0.8, ls=DASHED)
        ax.set_yscale("log")
        ax.set_xticks(range(len(values)))
        ax.set_xticklabels(list(values))
        ax.set_xlim(-0.6, len(values) - 0.4)
        ax.grid(axis="x", visible=False)
        ax.set_title(parameter, fontsize=9.5)
    axes[0, 0].set_ylabel(f"validation rollout NMSE,\n{on} joints")
    fig.legend(handles=[Line2D([], [], color=BLUE if colours is None else MUTED, label="the best epoch of a run", **DOT),
                        Line2D([], [], color=QUIET, marker="o", ms=4, mec="white", ls="none", label="every other epoch of it"),
                        Line2D([], [], color=INK, lw=0.8, ls=DASHED, label="1: the frozen bridge")], loc="outside lower center", ncol=3)
    fig.suptitle(title, x=0.012, ha="left", fontsize=10, fontweight="bold")
    return fig


# =========================================================================== #
#  The hybrid's coupling against an oracle
# =========================================================================== #
SCALAR_TITLE = {"difference": "the difference force", "real": "the real force"}
SCALAR_COLOUR = {"difference": BLUE, "real": ORANGE}
COUPLING_TITLE = {"lag": "the law at the closing\nof the step before", "extrapolated": "that closing carried\none step on",
                  "iterated once": "one inner iteration", "iterated twice": "two inner iterations", "open loop": "the forces of the run,\nfed in"}

COUPLING_SHORT = {"lag": "step\nbefore", "extrapolated": "carried\non", "iterated once": "iterated\nonce", "iterated twice": "iterated\ntwice",
                  "open loop": "fed in",
                  # The loops of the check of the model path (:data:`vsgnn.verify.MODEL_PATH_LOOPS`) beside the oracle's "iterated twice".
                  "the coupling of the hybrid": "the oracle,\ncoupled as\nthe hybrid", "model path": "the laws\nthrough the\nmodel path"}

#: The smallest error the figures of the oracle draw [mm], and where a loop that was stopped is marked.
ORACLE_FLOOR_MM, ORACLE_CEILING_MM = 1.0e-3, 3.0e3


def oracle_rows(found: dict, precision: str = "float64", error: str = "none") -> dict[tuple[str, str], dict]:
    """The rows of one check of the oracle (:func:`vsgnn.verify.oracle_check`) in ``precision``
    with the error ``error``, by (scalar, coupling)."""
    return {(row["forces"], row["coupling"]): row for row in found["loops"] if row["precision"] == precision and row["error"] == error}


def _clipped(values, floor_mm: float = ORACLE_FLOOR_MM) -> np.ndarray:
    """Errors in mm as a log axis can show them: nothing below the floor, nothing above the ceiling."""
    return np.clip(np.asarray(values, dtype=float), floor_mm, ORACLE_CEILING_MM)


def figure_oracle_over_time(found: dict, couplings: list[str], title: str, reference_mm: float | None = None,
                            reference: str | None = None):
    """The error of the closed loop over time, per version of the bridge, from one check of the
    oracle that kept it (``over_time_mm``): a row of panels per meaning of the scalar and a
    column per coupling of ``couplings``. In a panel one line per version in float64, the
    design bridge wider than its variants, and over each the same loop in float32 as a thin
    dotted dark line, which stands apart wherever the two differ; behind them, in grey, how far
    the bridge itself is from its dead-load state. A loop that was stopped ends where it was
    stopped. ``reference_mm`` draws a level across every panel, named ``reference``."""
    time = np.asarray(found["over_time_s"])
    fig, axes = plt.subplots(len(SCALAR_TITLE), len(couplings), figsize=(10, 5.6), constrained_layout=True, sharex=True, sharey=True, squeeze=False)
    for row, forces in zip(axes, SCALAR_TITLE):
        for ax, coupling in zip(row, couplings):
            for moved in found["motion_over_time_mm"]:
                ax.plot(time, _clipped(moved), color=QUIET, lw=0.8, zorder=1)
            for precision in ("float64", "float32"):
                loop = oracle_rows(found, precision)[(forces, coupling)]
                for version, series in zip(found["versions"], loop["over_time_mm"]):
                    if precision == "float64":
                        ax.plot(time[:len(series)], _clipped(series), color=SCALAR_COLOUR[forces], lw=2.2 if version == "design" else 1.2, zorder=2)
                    else:
                        ax.plot(time[:len(series)], _clipped(series), color=INK, lw=0.7, ls=":", zorder=3)
            if reference_mm is not None:
                ax.axhline(reference_mm, color=INK, lw=0.8, ls=DASHED, zorder=1)
            ax.set_yscale("log")
            ax.set_ylim(ORACLE_FLOOR_MM, ORACLE_CEILING_MM)
            if forces == "difference":
                ax.set_title(COUPLING_TITLE[coupling], fontsize=9)
        row[0].set_ylabel(f"{SCALAR_TITLE[forces]}\nerror of the joints [mm]")
    for ax in axes[-1]:
        ax.set_xlabel("time [s]")
    handles = [*(Line2D([], [], color=colour, lw=1.2, label=f"{SCALAR_TITLE[forces]}: one version, float64") for forces, colour in SCALAR_COLOUR.items()),
               Line2D([], [], color=MUTED, lw=2.2, label="the design bridge (wider)"),
               Line2D([], [], color=INK, lw=0.7, ls=":", label="the same loop in float32"),
               Line2D([], [], color=QUIET, lw=0.8, label="how far the bridge is from dead load")]
    if reference_mm is not None:
        handles.append(Line2D([], [], color=INK, lw=0.8, ls=DASHED, label=reference))
    fig.legend(handles=handles, loc="outside lower center", ncol=3)
    fig.suptitle(title, x=0.012, ha="left", fontsize=10, fontweight="bold")
    return fig


def _dots(ax, at: float, values, stopped, colour, floor_mm: float = ORACLE_FLOOR_MM) -> None:
    """One dot per version at ``at``, a tick at their median, and a cross at the ceiling for a loop that was stopped."""
    values = np.asarray(values, dtype=float)
    gone = np.array([when is not None for when in stopped])
    spread = np.linspace(-0.09, 0.09, len(values))
    ax.plot(at + spread[~gone], _clipped(values[~gone], floor_mm), color=colour, marker="o", ms=4.5, mec="white", mew=0.8, ls="none", zorder=3)
    if gone.any():
        ax.plot(at + spread[gone], np.full(int(gone.sum()), ORACLE_CEILING_MM), color=colour, marker="x", ms=5, mew=1.4, ls="none", zorder=3,
                clip_on=False)
    if not gone.all():
        ax.plot([at - 0.16, at + 0.16], [float(np.median(_clipped(values[~gone], floor_mm)))] * 2, color=colour, lw=2.0, zorder=2)


def _oracle_panel(ax, places: list[dict[str, dict]], labels: list[str], group: str, floor_mm: float = ORACLE_FLOOR_MM, **ticks) -> None:
    """One panel of the figures of the oracle: at every place, for each meaning of the scalar,
    the RMSE of the joints of ``group`` of the row of a loop (:func:`_dots`); ``labels`` name
    the places, and nothing is drawn below ``floor_mm``."""
    for at, of_scalar in enumerate(places):
        for shift, forces in zip((-0.2, 0.2), SCALAR_TITLE):
            _dots(ax, at + shift, of_scalar[forces]["rmse_mm"][group], of_scalar[forces]["ran_away_at_s"], SCALAR_COLOUR[forces], floor_mm)
    ax.set_yscale("log")
    ax.set_ylim(floor_mm, ORACLE_CEILING_MM)
    ax.set_xticks(range(len(places)))
    ax.set_xticklabels(labels, **ticks)
    ax.set_xlim(-0.55, len(places) - 0.45)
    ax.grid(axis="x", visible=False)


def _oracle_legend(fig, group: str, first_ax, title: str, reference: str | None = None, ncol: int = 4) -> None:
    first_ax.set_ylabel(f"RMSE, {GROUP_TITLE[group]} [mm]")
    handles = [*(Line2D([], [], color=colour, marker="o", ms=4.5, mec="white", ls="none", label=f"{SCALAR_TITLE[forces]}: one version")
                 for forces, colour in SCALAR_COLOUR.items()),
               Line2D([], [], color=MUTED, lw=2.0, label="the median of the versions"),
               Line2D([], [], color=MUTED, marker="x", ms=5, mew=1.4, ls="none", label="a loop that was stopped")]
    if reference is not None:
        handles.append(Line2D([], [], color=INK, lw=0.8, ls=":", label=reference))
    fig.legend(handles=handles, loc="outside lower center", ncol=ncol)
    fig.suptitle(title, x=0.012, ha="left", fontsize=10, fontweight="bold")


def figure_oracle_couplings(checks: dict[str, dict], couplings: list[str], group: str, title: str, references: dict[str, dict] | None = None,
                            floor_mm: float = ORACLE_FLOOR_MM):
    """What each coupling costs with the law exact, name of a panel -> one check of the oracle
    (a bridge, or a record): per coupling and meaning of the scalar the RMSE of the joints of
    ``group`` of every version (a dot), with a tick at their median; a cross at the top is a
    loop that was stopped. ``references`` gives levels to draw per panel, label -> mm. An error
    below ``floor_mm`` is drawn on the floor of the axis. The check of the model path
    (:func:`vsgnn.verify.model_path_check`) is laid out like a check of the oracle and is drawn
    the same way."""
    fig, axes = plt.subplots(1, len(checks), figsize=(10, 3.9), constrained_layout=True, sharey=True, squeeze=False)
    for ax, (name, found) in zip(axes[0], checks.items()):
        rows = oracle_rows(found)
        _oracle_panel(ax, [{forces: rows[(forces, coupling)] for forces in SCALAR_TITLE} for coupling in couplings],
                      [COUPLING_SHORT[coupling] for coupling in couplings], group, floor_mm, fontsize=7 if len(checks) <= 3 else 6)
        for (label, level), style in zip((references or {}).get(name, {}).items(), (":", DASHED)):
            ax.axhline(level, color=INK, lw=0.8, ls=style, zorder=1)
            ax.annotate(label, (len(couplings) - 0.45, level), ha="right", va="bottom", fontsize=7.5, color=MUTED)
        ax.set_title(name, fontsize=9.5)
    _oracle_legend(fig, group, axes[0, 0], title)
    return fig


def figure_oracle_errors(found: dict, couplings: list[str], errors: list[str], group: str, title: str, reference_mm: float | None = None,
                         reference: str | None = None):
    """What an error on the scalar costs, from one check of the oracle: a panel per coupling of
    ``couplings`` (the loop that is not closed among them), and in it per error of ``errors``
    and meaning of the scalar the RMSE of the joints of ``group`` of every version, as in
    :func:`figure_oracle_couplings`."""
    fig, axes = plt.subplots(1, len(couplings), figsize=(10, 4.3), constrained_layout=True, sharey=True, squeeze=False)
    labels = [error.replace(" too ", "\ntoo ").replace(" on one", "\non one").replace("rounded to", "rounded\nto") for error in errors]
    for ax, coupling in zip(axes[0], couplings):
        of_error = [oracle_rows(found, error=error) for error in errors]
        _oracle_panel(ax, [{forces: rows[(forces, coupling)] for forces in SCALAR_TITLE} for rows in of_error], labels, group, fontsize=6.5, rotation=90)
        if reference_mm is not None:
            ax.axhline(reference_mm, color=INK, lw=0.8, ls=":", zorder=1)
        ax.set_title(COUPLING_TITLE[coupling], fontsize=8.5)
    _oracle_legend(fig, group, axes[0, 0], title, reference if reference_mm is not None else None, ncol=3)
    return fig


def _hop_panel(ax, time: np.ndarray, truth_mm: np.ndarray, window: tuple[float, float], lines: dict[str, tuple[np.ndarray, str, object]]) -> None:
    """One panel of a hop: OpenSees wide and light over the stretch ``window`` [s], and on it
    every history of ``lines``, label -> (history [mm], colour, line style). A history that is
    far off does not set the axis: it shows a third of the hop above and below it."""
    shown = (time >= window[0]) & (time <= window[1])
    ax.plot(time[shown], truth_mm[shown], color=QUIET, lw=4.0, solid_capstyle="round", label="OpenSees")
    for label, (history, colour, style) in lines.items():
        ax.plot(time[shown], np.clip(history[shown], -1e3, 1e3), color=colour, lw=1.3, ls=style, label=label)
    low, high = float(truth_mm[shown].min()), float(truth_mm[shown].max())
    ax.set_ylim(low - 0.35 * (high - low), high + 0.35 * (high - low))
    ax.set_xlabel("time [s]")


def figure_hop(time: np.ndarray, truth_mm: np.ndarray, loops: dict[str, dict[str, np.ndarray]], window: tuple[float, float], title: str):
    """One joint through a hop: its vertical displacement in mm as OpenSees has it (wide, light)
    and as the closed loop gives it, scalar -> coupling -> history, a panel per meaning of the
    scalar, over the stretch ``window`` [s]."""
    colours = (ORANGE, AQUA, BLUE)
    fig, axes = plt.subplots(1, len(loops), figsize=(10, 3.6), constrained_layout=True, sharey=True, squeeze=False)
    for ax, (forces, of_coupling) in zip(axes[0], loops.items()):
        _hop_panel(ax, time, truth_mm, window, {COUPLING_TITLE[coupling].replace("\n", " "): (history, colour, "-")
                                                for (coupling, history), colour in zip(of_coupling.items(), colours)})
        ax.set_title(f"The scalar is {SCALAR_TITLE[forces]}", fontsize=9.5)
    axes[0, 0].set_ylabel("vertical displacement [mm]")
    fig.legend(*axes[0, 0].get_legend_handles_labels(), loc="outside lower center", ncol=4)
    fig.suptitle(title, x=0.012, ha="left", fontsize=10, fontweight="bold")
    return fig


def figure_cost(measured: dict[str, dict], projections: dict[str, dict[str, float]], budget_h: float, title: str):
    """What a run costs and what a package would: label -> what :func:`vsgnn.train.timing`
    measured (left: the time of a training batch; middle: of one validation, its rollout and
    its single steps), and label -> what :func:`vsgnn.train.projected` gives for a run, its
    training and its validation drawn in hours (right, stacked), against the budget of
    ``budget_h`` hours."""
    fig, (batch, validation, package) = plt.subplots(1, 3, figsize=(10, 3.8), constrained_layout=True,
                                                     gridspec_kw={"width_ratios": [len(measured), len(measured), max(len(projections), 1)]})
    at = np.arange(len(measured))
    per_batch = [1e3 * one["seconds_per_batch"] for one in measured.values()]
    batch.bar(at, per_batch, width=0.55, color=BLUE)
    for x, value, one in zip(at, per_batch, measured.values()):
        batch.annotate(f"{value:.0f} ms\n{one['samples_per_second']:,.0f}/s", (x, value), ha="center", va="bottom", fontsize=7, color=MUTED)
    batch.set_title(f"One training batch of {next(iter(measured.values()))['batch_size']} samples,\nand samples a second", fontsize=9.5)
    batch.set_ylabel("milliseconds")
    rolled = [one["validation"]["rollout_seconds"] for one in measured.values()]
    single = [one["validation"]["one_step_seconds"] for one in measured.values()]
    validation.bar(at, rolled, width=0.55, color=BLUE, label="the rollout over the validation events")
    validation.bar(at, single, width=0.55, bottom=rolled, color=LIGHT_BLUE, label="the loss of single steps on them")
    for x, low, high in zip(at, rolled, single):
        validation.annotate(f"{low + high:.0f} s", (x, low + high), ha="center", va="bottom", fontsize=7.5, color=MUTED)
    validation.set_title("One validation\n", fontsize=9.5)
    validation.set_ylabel("seconds")
    validation.legend(loc="upper left", fontsize=7)
    for ax in (batch, validation):
        ax.set_xticks(at)
        ax.set_xticklabels(list(measured), fontsize=7)
        ax.grid(axis="x", visible=False)
        ax.margins(y=0.25)
    for ax in (batch, validation, package):
        ax.set_axisbelow(True)
    batch.set_xlim(-0.75, len(measured) - 0.45)                    # room for the label of the first bar beside the axis
    where = np.arange(len(projections))
    training = [one["training_seconds"] / 3600.0 for one in projections.values()]
    validating = [one["validation_seconds"] / 3600.0 for one in projections.values()]
    package.bar(where, training, width=0.55, color=BLUE, label="training")
    package.bar(where, validating, width=0.55, bottom=training, color=LIGHT_BLUE, label="validation")
    for x, low, high in zip(where, training, validating):
        package.annotate(f"{low + high:.1f} h", (x, low + high), ha="center", va="bottom", fontsize=7.5, color=MUTED)
    package.axhline(budget_h, color=INK, lw=0.8, ls=DASHED)
    package.annotate(f"{budget_h:g} h", (len(projections) - 0.5, budget_h), ha="right", va="bottom", fontsize=7.5, color=MUTED)
    package.set_xticks(where)
    package.set_xticklabels(list(projections), fontsize=7)
    package.grid(axis="x", visible=False)
    package.set_title("A run, projected\n", fontsize=9.5)
    package.set_ylabel("hours of wall time")
    package.legend(loc="upper left", fontsize=7)
    package.margins(y=0.2)
    fig.suptitle(title, x=0.012, ha="left", fontsize=10, fontweight="bold")
    return fig


# =========================================================================== #
#  Trained models side by side
# =========================================================================== #
class Look(NamedTuple):
    """How one model of a comparison is drawn in every figure of it."""

    colour: str
    line: object = "-"                  # the style of its line
    filled: bool = True                 # whether its marker is filled


def look_of(forces: str | None, noise: bool = True) -> Look:
    """The look of one of the first trainings of the hybrid. The colour says what its scalar is,
    as in the figures of the oracle; the black box (``forces`` None) has the third colour. A
    run trained with the state noise has a solid line and a filled marker, a run trained
    without it a dashed line and a hollow marker."""
    return Look(AQUA if forces is None else SCALAR_COLOUR[forces], "-" if noise else DASHED, noise)


#: What the black box is called in the figures of a package.
BLACK_BOX = "the black box"


def run_of_a_package(recorded: dict, baseline_rate: float) -> tuple[str, Look]:
    """What a run of a package is called in the figures of that package, and how it is drawn, from
    the config it recorded: the black box in the third colour, dashed and hollow where its rate
    falls over the epochs; a hybrid at a constant learning rate in the first, solid and
    filled at the rate of the baseline (``baseline_rate``), dashed and hollow at a lower one; a
    hybrid whose rate falls over the epochs in the second."""
    optimiser = recorded["training"]["optimiser"]
    if recorded["model"]["rung"] != "full_physics":
        if optimiser["schedule"] == "exponential":                                      # The black box with the hybrid's falling rate
            return f"{BLACK_BOX}, rate falling from {optimiser['lr']:g} to {optimiser['lr_final']:g}", Look(AQUA, DASHED, False)
        return BLACK_BOX, Look(AQUA)
    if optimiser["schedule"] == "exponential":
        return f"the hybrid, rate falling from {optimiser['lr']:g} to {optimiser['lr_final']:g}", Look(ORANGE)
    lower = optimiser["lr"] < baseline_rate
    return f"the hybrid, rate {optimiser['lr']:g}", Look(BLUE, DASHED if lower else "-", not lower)


def runs_of_a_package(recorded: dict[str, dict], baseline_rate: float) -> dict[str, tuple[str, Look]]:
    """The runs of a package by the name each has in its figures: name -> (run, look), from run
    -> the config it recorded (:func:`run_of_a_package`). Two runs that would share a name, as
    two repetitions of one config do, are refused: a figure could not tell them apart, and one
    would take the place of the other."""
    found: dict[str, tuple[str, Look]] = {}
    for run, of_run in recorded.items():
        name, look = run_of_a_package(of_run, baseline_rate)
        if name in found:
            raise ValueError(f"the runs {found[name][0]} and {run} would both be drawn as {name!r}: every run that is drawn needs a name of its own")
        found[name] = (run, look)
    return found


def _mark(look: Look, marker: str = "o", size: float = 6.5) -> dict:
    """The marker of a model: in its colour, filled or hollow."""
    return dict(marker=marker, ms=size, mfc=look.colour if look.filled else "white", mec=look.colour, mew=1.4, ls="none")


def _models_legend(looks: dict[str, Look], drawn) -> list:
    """One entry per model of ``drawn``: its line with its marker on it."""
    return [Line2D([], [], color=looks[label].colour, lw=1.8, **{**_mark(looks[label], size=5.5), "ls": looks[label].line}, label=label) for label in drawn]


def _wrapped(label: str, width: int = 13) -> str:
    """A label for a tick of a category axis: on as many lines as it needs to stay ``width`` characters narrow."""
    return "\n".join(textwrap.wrap(label, width=width))


def nearest_model(evaluations: dict[str, dict], group: str) -> str:
    """Of several models, label -> the evaluation of a run (``validation`` of `results.json`)
    over the same events, the one whose rollout is nearest to the truth on the joints of
    ``group``: the one a figure shows as "the best"."""
    return min(evaluations, key=lambda label: evaluations[label]["rollout"]["model"][group]["rmse_mm"])


def figure_learning_side_by_side(runs: dict[str, dict], looks: dict[str, Look], title: str):
    """How several training runs went, label -> the results of a run (`results.json` of
    :mod:`vsgnn.train`), each in its look of ``looks``. Per epoch, on normalised values: left
    the loss of single steps over all nodes on the training windows; in the middle the same on
    the validation events, without noise for every run; right the validation rollout NMSE of
    the group the checkpoint is chosen on, with a dot on the epoch that is kept and a line at
    1, which is what a bridge that does not move scores.

    Only the rollouts on the right are like for like between models. On the left a run
    trains with its own state noise or with none, and under the noise the black box is scored
    against the increment that brings it back to the truth, the hybrid against the true one.
    And one step at a time the hybrid is given the true closing of the step it estimates,
    which the black box is not: left and in the middle a caption has to say so."""
    fig, (trained, held, rolled) = plt.subplots(1, 3, figsize=(10, 3.9), constrained_layout=True)
    on = next(iter(runs.values()))["best"]["on"]
    for label, results in runs.items():
        history, look = results["history"], looks[label]
        line = dict(color=look.colour, ls=look.line)
        trained.semilogy([epoch["epoch"] for epoch in history], [epoch["train"]["all"] for epoch in history], **line)
        with_loss = [epoch for epoch in history if "selected" in epoch and "validation_loss" in epoch]
        held.semilogy([epoch["epoch"] for epoch in with_loss], [epoch["validation_loss"]["all"] for epoch in with_loss], **line)
    _rollouts_by_epoch(rolled, runs, looks, on)
    trained.set_title("Single steps, training windows", fontsize=9.5)
    held.set_title("Single steps, validation events", fontsize=9.5)
    rolled.set_title(f"Rollouts, {on} joints", fontsize=9.5)
    for ax in (trained, held):
        ax.set_ylabel("mean squared error, normalised, all nodes")
    rolled.set_ylabel("NMSE of the displacements")
    for ax in (trained, held, rolled):
        ax.set_xlabel("epoch")
        ax.xaxis.get_major_locator().set_params(integer=True)
    fig.legend(handles=[*_models_legend(looks, runs), Line2D([], [], color=MUTED, marker="o", ms=5.5, ls="none", label="the checkpoint that is kept"),
                        Line2D([], [], color=INK, lw=0.8, ls=":", label="1: the frozen bridge")], loc="outside lower center", ncol=min(len(runs) + 2, 4))
    fig.suptitle(title, x=0.012, ha="left", fontsize=10, fontweight="bold")
    return fig


def _rollouts_by_epoch(ax, runs: dict[str, dict], looks: dict[str, Look], on: str, every_epoch: float | None = None, kept: float = 6.5) -> None:
    """On ``ax``, the validation rollout NMSE of the group ``on`` of every run of ``runs`` over
    its epochs, each in its look, with a mark of the size ``kept`` on the epoch whose checkpoint
    is kept and a line at 1, a bridge that does not move. With ``every_epoch`` every epoch has a mark of
    that size on its line."""
    for label, results in runs.items():
        validated, look = [epoch for epoch in results["history"] if "selected" in epoch], looks[label]
        on_the_line = {"color": look.colour, "ls": look.line} if every_epoch is None else {"color": look.colour, "lw": 1.6, **_mark(look, size=every_epoch), "ls": look.line}
        ax.semilogy([epoch["epoch"] for epoch in validated], [epoch["validation"][on]["nmse"] for epoch in validated], **on_the_line)
        ax.plot([results["best"]["epoch"]], [results["best"]["selected"]], zorder=3, **_mark(look, size=kept))
    ax.axhline(1.0, color=INK, lw=0.8, ls=":")


def figure_rollout_by_epoch(runs: dict[str, dict], looks: dict[str, Look], title: str, held_from: int | None = None):
    """The validation rollout of several training runs epoch by epoch, on one plot, label -> the
    results of a run (`results.json` of :mod:`vsgnn.train`): the NMSE of the group the
    checkpoint is chosen on, a line per run in its look with a small mark on every epoch, a
    larger mark on the epoch that is kept, and a line at 1, which is what a bridge that does not move
    scores. A run is drawn over the epochs it has. The figure shows how far a rollout swings from one
    epoch to the next, which the kept epoch alone does not. With ``held_from``, the first
    epoch at a held learning rate, a dashed line stands before that epoch."""
    fig, ax = plt.subplots(figsize=(10, 4.2), constrained_layout=True)
    on = next(iter(runs.values()))["best"]["on"]
    _rollouts_by_epoch(ax, runs, looks, on, every_epoch=3.5, kept=8.0)
    if held_from is not None:
        ax.axvline(held_from - 0.5, color=MUTED, lw=1.0, ls="--", zorder=1)
    ax.set_xlabel("epoch")
    ax.set_ylabel(f"NMSE of the displacements, {GROUP_TITLE[on]} joints" if on != "support" else f"NMSE of the displacements, {GROUP_TITLE[on]}")
    ax.set_xticks(range(1, max(len(results["history"]) for results in runs.values()) + 1))
    ax.yaxis.set_major_formatter(FuncFormatter(lambda value, _: f"{value:g}"))
    fig.legend(handles=[*_models_legend(looks, runs), Line2D([], [], color=MUTED, marker="o", ms=7.0, ls="none", label="the checkpoint that is kept"),
                        Line2D([], [], color=INK, lw=0.8, ls=":", label="1: the frozen bridge")]
               + [Line2D([], [], color=MUTED, lw=1.0, ls="--", label=f"from epoch {held_from} on: the learning rate held")] * (held_from is not None),
               loc="outside lower center", ncol=min(len(runs) + 2, 4))
    fig.suptitle(title, x=0.012, ha="left", fontsize=10, fontweight="bold")
    return fig


def _hours(seconds: float) -> str:
    """A wall time in words: hours and minutes."""
    minutes = int(round(seconds / 60.0))
    return f"{minutes // 60} h {minutes % 60:02d} min" if minutes >= 60 else f"{minutes} min"


def figure_cost_of_runs(costs: dict[str, dict], looks: dict[str, Look], title: str):
    """What several training runs cost, side by side, label -> the cost a run recorded (``cost``
    of its `results.json`): left its wall time in hours, right the training samples it
    took a second. A bar per run in its look (in outline for a hollow one), each with its
    number on it."""
    fig, (wall, speed) = plt.subplots(1, 2, figsize=(10, 3.9), constrained_layout=True)
    at = np.arange(len(costs))
    panels = ((wall, [cost["wall_seconds"] / 3600.0 for cost in costs.values()], [_hours(cost["wall_seconds"]) for cost in costs.values()],
               "wall time of the run [hours]"),
              (speed, [cost["samples_per_second"] for cost in costs.values()], [f"{cost['samples_per_second']:,.0f}/s" for cost in costs.values()],
               "training samples a second"))
    for ax, values, said, label in panels:
        ax.bar(at, values, width=0.55, color=[looks[name].colour if looks[name].filled else "white" for name in costs],
               edgecolor=[looks[name].colour for name in costs], linewidth=1.4)
        for x, value, text in zip(at, values, said):
            ax.annotate(text, (x, value), xytext=(0, 3), textcoords="offset points", ha="center", va="bottom", fontsize=8, color=MUTED)
        ax.set_xticks(at)
        ax.set_xticklabels([_wrapped(name, 16) for name in costs], fontsize=8)
        ax.set_ylabel(label)
        ax.set_ylim(0.0, 1.18 * max(values))
        ax.grid(axis="x", visible=False)
        ax.set_axisbelow(True)
    fig.suptitle(title, x=0.012, ha="left", fontsize=10, fontweight="bold")
    return fig


def figure_horizons(runs: dict[str, dict], looks: dict[str, Look], title: str):
    """The error of the rollouts of several models against how long they have run, label -> the
    evaluation of a run (``validation`` of `results.json`), all over the same events: a panel
    per group of joints with the RMSE in mm over each stretch of steps since the start, every
    model in its look, and beside them a bridge that does not move and persistence (the true state of the
    step before, one step ahead), which are the same for every model."""
    shared = next(iter(runs.values()))["by_horizon"]
    fig, axes = plt.subplots(1, len(GROUP_TITLE), figsize=(10, 3.6), constrained_layout=True, sharey=True)
    for ax, group in zip(axes, GROUP_TITLE):
        _stairs(ax, shared, "frozen", group, color=INK, lw=0.9, ls=":", label="the frozen bridge")
        _stairs(ax, shared, "persistence", group, color=QUIET, lw=1.6, label="persistence, one step")
        for label, found in runs.items():
            _stairs(ax, found["by_horizon"], "model", group, color=looks[label].colour, lw=1.7, ls=looks[label].line, label=label)
    _horizon_axes(fig, axes, title)
    return fig


def _millimetres(ax) -> None:
    """A log axis of errors in mm with its decades as plain numbers (0.1, 1, 10), and with 2
    and 5 between them where it spans less than two decades."""
    def between(value: float, _) -> str:
        low, high = ax.get_ylim()
        return f"{value:g}" if high / low < 100.0 and f"{value:e}"[0] in "25" else ""

    ax.set_yscale("log")
    ax.yaxis.set_major_formatter(FuncFormatter(lambda value, _: f"{value:g}"))
    ax.yaxis.set_minor_formatter(FuncFormatter(between))


def _outward(ax) -> None:
    """The ends of an axis of :func:`_millimetres` moved outward to the next of 1, 2 and 5 times
    a power of ten, once everything is drawn: an axis of less than a decade then ends on two
    numbers that it names, wherever its values lie."""
    low, high = ax.get_ylim()
    steps = np.array([1.0, 2.0, 5.0, 10.0])
    below, above = 10.0 ** np.floor(np.log10(low)), 10.0 ** np.floor(np.log10(high))
    ax.set_ylim(below * steps[steps <= low / below * (1.0 + 1e-9)].max(), above * steps[steps >= high / above * (1.0 - 1e-9)].min())


def _beside(n: int, width: float = 0.6) -> np.ndarray:
    """Where ``n`` marks stand side by side around a place on a category axis."""
    return np.linspace(-width / 2, width / 2, n) if n > 1 else np.zeros(1)


def figure_scores(runs: dict[str, dict], looks: dict[str, Look], title: str):
    """The validation rollout of several models at a glance, label -> the evaluation of a run
    over the same events: per group of joints the RMSE in mm of every model as a marker in its
    look, side by side on a log axis, and over them what a bridge that does not move scores on those
    joints, as a dark tick."""
    fig, ax = plt.subplots(figsize=(10, 3.9), constrained_layout=True)
    groups = list(GROUP_TITLE)
    at = np.arange(len(groups))
    for shift, (label, found) in zip(_beside(len(runs)), runs.items()):
        ax.plot(at + shift, [found["rollout"]["model"][group]["rmse_mm"] for group in groups], zorder=3, **_mark(looks[label], size=7.5))
    frozen = next(iter(runs.values()))["rollout"]["frozen"]
    ax.plot(at, [frozen[group]["rmse_mm"] for group in groups], color=INK, marker="_", ms=70, mew=1.4, ls="none", zorder=2)
    _millimetres(ax)
    ax.set_xticks(at)
    ax.set_xticklabels([GROUP_TITLE[group] for group in groups])
    ax.set_xlim(-0.6, len(groups) - 0.4)
    ax.grid(axis="x", visible=False)
    ax.set_ylabel("RMSE of the displacements [mm]")
    _outward(ax)
    fig.legend(handles=[*_models_legend(looks, runs), Line2D([], [], color=INK, marker="_", ms=16, mew=1.4, ls="none", label="the frozen bridge")],
               loc="outside lower center", ncol=min(len(runs) + 1, 4))
    fig.suptitle(title, x=0.012, ha="left", fontsize=10, fontweight="bold")
    return fig


#: The look of a bridge that does not move where it stands beside models.
FROZEN = Look(INK)


def figure_contact_by_model(runs: dict[str, dict], looks: dict[str, Look], title: str, groups: Sequence[str] = ("unmeasured", "support"),
                            hollow: str | None = "trained without the state noise"):
    """The error of the rollouts of several models during contact steps against their error
    elsewhere, label -> the evaluation of a run over the same events: a panel per group of
    joints of ``groups``, and in it per model the RMSE in mm over the steps at which a bearing
    is lifted or a stop is closed (a square) and over all other steps (a circle), joined by a
    line, on a log axis, in the model's look. The last place is a bridge that does not move over the same
    steps. ``hollow`` says in the legend what a hollow mark stands for; None where no model of
    the figure has one."""
    fig, axes = plt.subplots(1, len(groups), figsize=(10, 3.9), constrained_layout=True, sharey=True, squeeze=False)
    shared = next(iter(runs.values()))["by_contact"]
    places = [*((label, found["by_contact"], "model", looks[label]) for label, found in runs.items()), ("the frozen bridge", shared, "frozen", FROZEN)]
    for ax, group in zip(axes[0], groups):
        for at, (label, found, who, look) in enumerate(places):
            during, elsewhere = (found[when][who][group]["rmse_mm"] for when in ("during", "elsewhere"))
            if during is not None:                                                      # a run without a single contact step has nothing to score there
                ax.plot([at, at], [during, elsewhere], color=look.colour, lw=1.2, ls=look.line, zorder=2)
                ax.plot([at], [during], zorder=3, **_mark(look, "s"))
            ax.plot([at], [elsewhere], zorder=3, **_mark(look, "o"))
        _millimetres(ax)
        ax.set_xticks(range(len(places)))
        ax.set_xticklabels([_wrapped(label, 11) for label, *_ in places], fontsize=7.5)
        ax.set_xlim(-0.6, len(places) - 0.4)
        ax.grid(axis="x", visible=False)
        ax.set_title(GROUP_TITLE[group], fontsize=9.5)
    axes[0, 0].set_ylabel("RMSE of the displacements [mm]")
    _outward(axes[0, 0])                                                                # the panels share the axis
    fig.legend(handles=[Line2D([], [], color=MUTED, marker="s", ms=6.5, ls="none", label="during contact steps: a bearing is lifted or a stop is closed"),
                        Line2D([], [], color=MUTED, marker="o", ms=6.5, ls="none", label="at all other steps")]
               + [Line2D([], [], color=MUTED, marker="o", ms=6.5, mfc="white", ls="none", label=f"hollow: {hollow}")] * (hollow is not None),
               loc="outside lower center", ncol=3)
    fig.suptitle(title, x=0.012, ha="left", fontsize=10, fontweight="bold")
    return fig


#: The colours of the kinds of noise of :func:`figure_split_oracle`, in the order they come.
NOISE_COLOURS = (BLUE, ORANGE, AQUA)


def figure_split_oracle(found: dict, title: str):
    """The oracle test of the split hybrid (:func:`vsgnn.split.oracle`): how far the interior
    is off against how far the displacement given to its boundary zone was off, both as RMSE in
    mm on log axes. A line per kind of noise (white, or smoothed over a time) with a mark per
    size, and a dashed line where the interior is as far off as the boundary. The legend also
    says what the interior is off by with the true boundary motion, beside how far it moves."""
    kinds = list(dict.fromkeys(row["smoothing_s"] for row in found["noise"]))
    if len(kinds) > len(NOISE_COLOURS):
        raise ValueError(f"the figure has a colour for {len(NOISE_COLOURS)} kinds of noise; got {len(kinds)} kinds")
    fig, ax = plt.subplots(figsize=(10, 4.4), constrained_layout=True)
    for colour, kind in zip(NOISE_COLOURS, kinds):
        rows = [row for row in found["noise"] if row["smoothing_s"] == kind]
        ax.plot([row["boundary_rmse_mm"] for row in rows], [row["interior_rmse_mm"] for row in rows], color=colour, lw=1.8, marker="o", ms=6.5,
                mec="white", mew=1.2, label="white noise" if kind is None else f"smoothed over {kind:g} s", zorder=3)
    values = [row[name] for row in found["noise"] for name in ("boundary_rmse_mm", "interior_rmse_mm")]
    ends = [min(values) / 1.5, max(values) * 1.5]
    ax.plot(ends, ends, color=INK, lw=1.0, ls="--", zorder=2, label="the interior as far off as the boundary")
    ax.set_xscale("log")
    ax.set_yscale("log")
    for axis in (ax.xaxis, ax.yaxis):
        axis.set_major_formatter(FuncFormatter(lambda value, _: f"{value:g}"))
    ax.set_xlabel("RMSE of the displacement given to the boundary zone [mm]")
    ax.set_ylabel("RMSE of the displacement of the interior [mm]")
    ax.set_axisbelow(True)
    exact = found["exact"]
    fig.legend(handles=[*ax.lines, Line2D([], [], ls="none", label=f"with the true boundary motion: {exact['interior_rmse_mm']:.6f} mm "
                                                                  f"(the interior moves {_in_mm(exact['interior_rms_mm'])} mm RMS)")],
               loc="outside lower center", ncol=2)
    fig.suptitle(title, x=0.012, ha="left", fontsize=10, fontweight="bold")
    return fig


#: The markers of :func:`figure_leaning`: the first is the model as it is, the others what was taken away, in order.
LEANING_MARKERS = ("o", "^", "s", "D", "v", "P", "X", "*")


def figure_leaning(leaning: dict[str, dict], looks: dict[str, Look], group: str, title: str, references: dict[str, float] | None = None):
    """What every model leans on, label -> what :func:`vsgnn.train.leaning` gave: per
    model, side by side, the RMSE in mm of the joints of ``group`` of its rollout as it is and
    with each thing taken away from what its network is given, each with a marker of its own
    in the order they come, on a log axis, in the model's look. A model that is not given a
    thing has no marker for it; where rollouts were stopped their number stands above the
    marker. ``references`` are levels to read the marks against, label -> mm, each a dark
    line of its own style: a bridge that does not move, the hybrid's core without a network."""
    # The things taken away, in the order of the model that has most of them, whichever model comes first; one that only another model has comes after.
    names = list(dict.fromkeys(name for found in sorted(leaning.values(), key=len, reverse=True) for name in found))
    marker = dict(zip(names, LEANING_MARKERS, strict=False))
    if len(marker) < len(names):
        raise ValueError(f"{len(names)} rollouts per model and {len(LEANING_MARKERS)} markers to tell them apart")
    place = dict(zip(names, _beside(len(names), 0.64)))
    fig, ax = plt.subplots(figsize=(10, 4.1), constrained_layout=True)
    for at, (label, found) in enumerate(leaning.items()):
        look = looks[label]
        ax.plot([at + place[name] for name in found], [of["rollout"][group]["rmse_mm"] for of in found.values()], color=look.colour, lw=0.9, ls=look.line,
                zorder=2)
        for name, of in found.items():
            ax.plot([at + place[name]], [of["rollout"][group]["rmse_mm"]], zorder=3, **_mark(look, marker[name], size=7.5))
            if of["ran_away"]:
                ax.annotate(f"{of['ran_away']} stopped", (at + place[name], of["rollout"][group]["rmse_mm"]), xytext=(0, 8), textcoords="offset points",
                            ha="center", va="bottom", rotation=90, fontsize=7, color=MUTED)
    styles = dict(zip(references or {}, (":", DASHED, "-.")))
    for label, level in (references or {}).items():
        ax.axhline(level, color=INK, lw=0.8, ls=styles[label], zorder=1)
    _millimetres(ax)
    ax.set_xticks(range(len(leaning)))
    ax.set_xticklabels([_wrapped(label) for label in leaning])
    ax.set_xlim(-0.6, len(leaning) - 0.4)
    ax.margins(y=0.18)
    ax.grid(axis="x", visible=False)
    ax.set_ylabel(f"RMSE of the rollout, {GROUP_TITLE[group]} [mm]")
    _outward(ax)
    handles = [*(Line2D([], [], color=MUTED, marker=marker[name], ms=7.5, ls="none", label=name) for name in names),
               *(Line2D([], [], color=INK, lw=0.8, ls=style, label=label) for label, style in styles.items())]
    fig.legend(handles=handles, loc="outside lower center", ncol=4)
    fig.suptitle(title, x=0.012, ha="left", fontsize=10, fontweight="bold")
    return fig


def figure_hop_of_models(time: np.ndarray, truth_mm: np.ndarray, panels: dict[str, dict[str, np.ndarray]], looks: dict[str, Look],
                         window: tuple[float, float], title: str):
    """One joint through a hop as the rollouts of trained models have it: its vertical
    displacement in mm as OpenSees has it (wide, light) and as every model has it, panel ->
    label -> history, each model in its look, over the stretch ``window`` [s]."""
    fig, axes = plt.subplots(1, len(panels), figsize=(10, 3.8), constrained_layout=True, sharey=True, squeeze=False)
    for ax, (name, of_model) in zip(axes[0], panels.items()):
        _hop_panel(ax, time, truth_mm, window, {label: (history, looks[label].colour, looks[label].line) for label, history in of_model.items()})
        ax.set_title(name, fontsize=9.5)
    axes[0, 0].set_ylabel("vertical displacement [mm]")
    shown = [label for label in looks if any(label in of_model for of_model in panels.values())]
    fig.legend(handles=[Line2D([], [], color=QUIET, lw=4.0, label="OpenSees"),
                        *(Line2D([], [], color=looks[label].colour, lw=1.4, ls=looks[label].line, label=label) for label in shown)],
               loc="outside lower center", ncol=min(len(shown) + 1, 6))
    fig.suptitle(title, x=0.012, ha="left", fontsize=10, fontweight="bold")
    return fig


# =========================================================================== #
#  Package 2: series of runs against a baseline
# =========================================================================== #
def _in_mm(value: float) -> str:
    """An error in mm as the number on a bar: to three figures."""
    return f"{value:.2f}" if value < 10.0 else f"{value:.1f}" if value < 100.0 else f"{value:,.0f}"


def figure_series(runs: dict[str, dict], looks: dict[str, Look], title: str):
    """One series of runs against its baseline, label -> the evaluation of a run over the same
    events, the baseline first: per group of joints the RMSE in mm of the rollout of every run
    as a bar from zero in its look (in outline for a hollow one), the runs of a group side by
    side in the order given, each with its number on it."""
    fig, ax = plt.subplots(figsize=(10, 3.9), constrained_layout=True)
    groups = list(GROUP_TITLE)
    at, width = np.arange(len(groups)), 0.8 / len(runs)
    highest = 0.0
    for k, (label, found) in enumerate(runs.items()):
        look, where = looks[label], at + (k - (len(runs) - 1) / 2.0) * width
        values = [found["rollout"]["model"][group]["rmse_mm"] for group in groups]
        ax.bar(where, values, width=0.88 * width, color=look.colour if look.filled else "white", edgecolor=look.colour, linewidth=1.4)
        for x, value in zip(where, values):
            ax.annotate(_in_mm(value), (x, value), xytext=(0, 3), textcoords="offset points", ha="center", va="bottom", fontsize=7.5, color=MUTED)
        highest = max(highest, *values)
    ax.set_xticks(at)
    ax.set_xticklabels([GROUP_TITLE[group] for group in groups])
    ax.set_ylim(0.0, 1.15 * highest)
    ax.set_ylabel("RMSE of the displacements [mm]")
    ax.grid(axis="x", visible=False)
    ax.set_axisbelow(True)
    fig.legend(handles=[Patch(facecolor=looks[label].colour if looks[label].filled else "white", edgecolor=looks[label].colour, linewidth=1.4, label=label)
                        for label in runs], loc="outside lower center", ncol=min(len(runs), 4))
    fig.suptitle(title, x=0.012, ha="left", fontsize=10, fontweight="bold")
    return fig


#: The two sensor sets on which the runs that compare sensor layouts are scored (package 2), by the value of `sensors.draw`
#: (:data:`vsgnn.sensors.DRAWS`), as a figure names them.
SENSOR_SET_TITLE = {"fixed": "the fixed layout", "per_run": "layouts drawn per run"}


def figure_sensor_series(scores: dict[str, dict[int, dict[str, dict]]], colours: dict[str, str], title: str,
                         groups: Sequence[str] = ("all", "unmeasured")):
    """The runs that compare sensor layouts (package 2) on both sensor sets: how a model was trained -> sensor
    count -> the sensor set it is scored on, as a value of `sensors.draw`
    (:data:`SENSOR_SET_TITLE`) -> the evaluation of its run. A panel per group of joints with
    the RMSE in mm on a log axis against the sensor count, the counts as places side by side:
    by default all joints, which are the same joints under both sensor sets, and the
    unmeasured ones, which are not. A training has its colour of ``colours`` and two
    lines: scored on the fixed layout, solid with filled marks, and scored on layouts drawn per
    run, dashed with hollow marks."""
    counts = sorted({count for of_training in scores.values() for count in of_training})
    fig, axes = plt.subplots(1, len(groups), figsize=(10, 3.9), constrained_layout=True, sharey=True)
    axes = np.atleast_1d(axes)
    for ax, group in zip(axes, groups):
        for training, of_training in scores.items():
            there = sorted(of_training)
            for on, name in SENSOR_SET_TITLE.items():
                look = Look(colours[training], "-" if on == "fixed" else DASHED, on == "fixed")
                ax.plot([counts.index(count) for count in there], [of_training[count][on]["rollout"]["model"][group]["rmse_mm"] for count in there],
                        color=look.colour, lw=1.6, **{**_mark(look, size=7.0), "ls": look.line}, label=f"{training}, scored on {name}")
        _millimetres(ax)
        ax.set_xticks(range(len(counts)))
        ax.set_xticklabels([str(count) for count in counts])
        ax.set_xlim(-0.5, len(counts) - 0.5)
        ax.set_xlabel("sensors on the bridge")
        ax.set_title(GROUP_TITLE[group], fontsize=9.5)
        ax.grid(axis="x", visible=False)
    axes[0].set_ylabel("RMSE of the displacements [mm]")
    _outward(axes[0])
    fig.legend(handles=list(axes[0].lines), loc="outside lower center", ncol=2)
    fig.suptitle(title, x=0.012, ha="left", fontsize=10, fontweight="bold")
    return fig


def figure_damping_pair(time: np.ndarray, pairs: dict[str, np.ndarray], actual, given, title: str, looks: dict[str, Look] | None = None,
                        what: str = "the pair of the core over the true value"):
    """The Rayleigh pair the core of a stage-2 hybrid had over one event, label -> the
    pair of every step of a rollout, (steps, 2), row k being step k + 1 of ``time`` (steps + 1,)
    [s]. Two panels, alpha and beta, each over its true value on the bridge (``actual``): a line
    per rollout, a line at 1, the true pair, and a line at the design pair (``given``), which is
    what the model is given.

    Where the lines are of several models (the pair both models of stage 2 estimate),
    ``looks`` gives each its colour and line, and ``what`` says on the axis what they are."""
    in_turn = dict(zip(pairs, (Look(BLUE), Look(ORANGE, DASHED), Look(AQUA, ":"))))
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6), constrained_layout=True)
    for ax, column, name in zip(axes, (0, 1), ("α, the share of the mass", "β, the share of the stiffness of the bars")):
        for label, of_steps in pairs.items():
            of_steps, look = np.asarray(of_steps, dtype=float), (looks or in_turn)[label]
            ax.plot(time[1:len(of_steps) + 1], of_steps[:, column] / actual[column], color=look.colour, lw=1.8, ls=look.line, label=label)
        ax.axhline(1.0, color=INK, lw=0.9, label="the true pair")
        ax.axhline(given[column] / actual[column], color=MUTED, lw=1.0, ls=":", label="the design pair, which the model is given")
        ax.set_title(name, fontsize=9.5)
        ax.set_xlabel("time since the start of the event [s]")
        ax.set_ylabel(what)
    fig.legend(handles=list(axes[0].lines), loc="outside lower center", ncol=4)
    fig.suptitle(title, x=0.012, ha="left", fontsize=10, fontweight="bold")
    return fig


def figure_schedule(spans: Sequence, title: str, projected_h: dict[str, float] | None = None):
    """How a list of runs played out (:func:`vsgnn.batch.schedule`): a bar per stint of a run
    from its start to its end, in hours since the list was started, in the order of the starts
    from the top, each with its wall time. A run that failed has the second colour; a stint
    whose end the log does not have (the run still goes, or it was interrupted) is drawn in
    outline, up to the next start of its run where it was started again and else up to the
    last time the list names. ``projected_h`` (run -> hours since
    the start) puts a tick where a projection had the run end, on the last stint of the run."""
    fig, ax = plt.subplots(figsize=(10, 0.9 + 0.3 * len(spans)), constrained_layout=True)
    latest = max([span.ended for span in spans if span.ended is not None] + [span.began for span in spans])
    for row, span in enumerate(spans):
        started_again = [later.began for later in spans[row + 1:] if later.run == span.run]
        ended = span.ended if span.ended is not None else started_again[0] if started_again else latest
        colour = ORANGE if span.status else BLUE
        ax.barh(row, (ended - span.began) / 3600.0, left=span.began / 3600.0, height=0.62, color="white" if span.ended is None else colour,
                edgecolor=colour, linewidth=1.2)
        said = "no end in the log" if span.ended is None else _hours(span.ended - span.began) + (", failed" if span.status else "")
        ax.annotate(said, (ended / 3600.0, row), xytext=(5, 0), textcoords="offset points", va="center", fontsize=7.5, color=MUTED)
    last_of_its_run = {span.run: row for row, span in enumerate(spans)}
    rows = [row for row, span in enumerate(spans) if projected_h and span.run in projected_h and last_of_its_run[span.run] == row]
    if rows:
        ax.plot([projected_h[spans[row].run] for row in rows], rows, color=INK, marker="|", ms=13, mew=1.5, ls="none", zorder=3)
    ax.set_yticks(range(len(spans)))
    ax.set_yticklabels([span.run for span in spans], fontsize=8)
    ax.invert_yaxis()
    ax.set_xlim(0.0, 1.12 * max(latest / 3600.0, *(projected_h[spans[row].run] for row in rows)) if rows else 1.12 * latest / 3600.0)
    ax.set_xlabel("hours since the list was started")
    ax.grid(axis="y", visible=False)
    ax.set_axisbelow(True)
    fig.legend(handles=[Patch(facecolor=BLUE, label="a run, from its start to its end")]
               + [Line2D([], [], color=INK, marker="|", ms=11, mew=1.5, ls="none", label="the end the projection gave")] * bool(rows),
               loc="outside lower center", ncol=2)
    fig.suptitle(title, x=0.012, ha="left", fontsize=10, fontweight="bold")
    return fig


# =========================================================================== #
#  Package 3: the main comparison, and the unseen bridge
# =========================================================================== #
def figure_comparison(scores: dict[str, dict[str, dict]], looks: dict[str, Look], title: str):
    """The main comparison: a set of events -> a model -> the evaluations of its
    repetitions over those events, summed up (:func:`vsgnn.table.summed_up`). A panel per set
    of events; in it per group of joints one bar per model in its look, as high as the mean
    RMSE of the rollout of its repetitions in mm, with the number of the mean over it, a mark
    per repetition on it and a line from the lowest to the highest of them. All panels share
    one axis. The figure draws what was summed up, and sums nothing up itself."""
    fig, axes = plt.subplots(1, len(scores), figsize=(10, 4.2), constrained_layout=True, sharey=True)
    axes = np.atleast_1d(axes)
    groups = list(GROUP_TITLE)
    at, highest = np.arange(len(groups)), 0.0
    for ax, (events, of_models) in zip(axes, scores.items()):
        width = 0.8 / len(of_models)
        for k, (label, summed_up) in enumerate(of_models.items()):
            look, where = looks[label], at + (k - (len(of_models) - 1) / 2.0) * width
            found = [summed_up["rollout"][group] for group in groups]
            ax.bar(where, [one["mean"] for one in found], width=0.88 * width, color=look.colour if look.filled else "white", edgecolor=look.colour,
                   linewidth=1.4, alpha=0.55)
            for x, one in zip(where, found):
                beside = x + _beside(len(one["values"]), 0.5 * width)
                ax.plot(beside, one["values"], marker="o", ms=4.5, mfc="white", mec=INK, mew=1.1, ls="none", zorder=4)
                ax.plot([x, x], [one["low"], one["high"]], color=INK, lw=1.2, zorder=3)
                ax.annotate(_in_mm(one["mean"]), (x, one["high"]), xytext=(0, 4), textcoords="offset points", ha="center", va="bottom", fontsize=7.5, color=MUTED)
                highest = max(highest, one["high"], one["mean"])
        ax.set_xticks(at)
        ax.set_xticklabels([GROUP_TITLE[group] for group in groups], fontsize=8)
        ax.set_title(events, fontsize=9.5)
        ax.grid(axis="x", visible=False)
        ax.set_axisbelow(True)
    axes[0].set_ylim(0.0, 1.18 * highest)
    axes[0].set_ylabel("RMSE of the displacements [mm]")
    drawn = list(dict.fromkeys(label for of_models in scores.values() for label in of_models))
    fig.legend(handles=[*(Patch(facecolor=looks[label].colour if looks[label].filled else "white", edgecolor=looks[label].colour, linewidth=1.4, alpha=0.55, label=label)
                          for label in drawn),
                        Line2D([], [], marker="o", ms=4.5, mfc="white", mec=INK, mew=1.1, ls="none", label="one repetition"),
                        Line2D([], [], color=INK, lw=1.2, label="from the lowest to the highest")], loc="outside lower center", ncol=4)
    fig.suptitle(title, x=0.012, ha="left", fontsize=10, fontweight="bold")
    return fig


def figure_rollouts_on_a_log_axis(runs: dict[str, dict], looks: dict[str, Look], group: str, title: str):
    """The rollouts of several models that lie orders of magnitude apart (the unseen
    bridge), label -> the evaluation of a model over the same events: a row per model in the
    order given, a mark in its look at its RMSE in mm on the joints of ``group`` on a log axis,
    with the number beside it, and a dashed line where a bridge that does not move stands.
    That line is one for all of them: evaluations in which a bridge that does not move scores differently are not over
    the same events, and are refused (the same to nine figures: the last bits of a sum may
    differ between two passes over the same events)."""
    of_runs = [found["rollout"]["frozen"][group]["rmse_mm"] for found in runs.values()]
    frozen = of_runs[0]
    if max(of_runs) - min(of_runs) > 1e-9 * frozen:
        raise ValueError(f"the evaluations are not over the same events: the frozen bridge has {sorted(set(of_runs))} mm in them")
    fig, ax = plt.subplots(figsize=(10, 0.9 + 0.42 * len(runs)), constrained_layout=True)
    values = [found["rollout"]["model"][group]["rmse_mm"] for found in runs.values()]
    for row, (label, value) in enumerate(zip(runs, values)):
        ax.plot([value], [row], **_mark(looks[label], size=8.0), zorder=3)
        ax.annotate(f"{_in_mm(value)} mm", (value, row), xytext=(9, 0), textcoords="offset points", ha="left", va="center", fontsize=8, color=MUTED,
                    bbox=dict(facecolor="white", edgecolor="none", pad=1.2), zorder=2)        # readable where the dashed line passes behind it
    ax.axvline(frozen, color=INK, lw=1.0, ls="--", zorder=1, label=f"a bridge that does not move: {_in_mm(frozen)} mm")
    ax.set_xscale("log")
    ax.set_xlim(min(*values, frozen) / 2.5, max(*values, frozen) * 4.0)
    ax.set_yticks(range(len(runs)))
    ax.set_yticklabels(list(runs))
    ax.set_ylim(len(runs) - 0.4, -0.6)
    ax.set_xlabel(f"RMSE of the displacements of the rollout over whole events, {GROUP_TITLE[group]} joints [mm]"
                  if group in ("measured", "unmeasured") else f"RMSE of the displacements of the rollout over whole events, {GROUP_TITLE[group]} [mm]")
    ax.grid(axis="y", visible=False)
    ax.set_axisbelow(True)
    fig.legend(handles=[Line2D([], [], color=INK, lw=1.0, ls="--", label=f"a bridge that does not move: {_in_mm(frozen)} mm")], loc="outside lower center")
    fig.suptitle(title, x=0.012, ha="left", fontsize=10, fontweight="bold")
    return fig


# =========================================================================== #
#  Package 4s: trained runs scored on further versions, records and bridges
# =========================================================================== #
def _version(of) -> str:
    """What a figure calls a version of a bridge: the design bridge, or a variant by its seed."""
    return "design" if of == "design" else f"variant {of}"


def figure_versions(found: dict[str, dict], looks: dict[str, Look], title: str):
    """Several runs over the versions of a bridge they held back, label -> what
    :func:`vsgnn.stage2.by_event` gave of a run: per event of its held-back set a bar per run in
    its look, as high as the RMSE in mm of its rollout on the unmeasured joints, with the
    number on it, on a log axis; and over the bars of an event what a bridge that does not
    move scores there, as a dark tick. The runs have to be over the same events."""
    events = {label: [event for event in of["events"] if event["role"] == "held_back"] for label, of in found.items()}
    first = next(iter(events.values()))
    if any([event["run"] for event in of] != [event["run"] for event in first] for of in events.values()):
        raise ValueError("the runs are not scored over the same events")
    fig, ax = plt.subplots(figsize=(10, 3.9), constrained_layout=True)
    at, width = np.arange(len(first)), 0.8 / len(found)
    for k, (label, of) in enumerate(events.items()):
        look, where = looks[label], at + (k - (len(found) - 1) / 2.0) * width
        values = [event["evaluation"]["rollout"]["model"]["unmeasured"]["rmse_mm"] for event in of]
        ax.bar(where, values, width=0.88 * width, color=look.colour if look.filled else "white", edgecolor=look.colour, linewidth=1.4)
        for x, value in zip(where, values):
            ax.annotate(_in_mm(value), (x, value), xytext=(0, 3), textcoords="offset points", ha="center", va="bottom", fontsize=7.5, color=MUTED)
    frozen = [event["evaluation"]["rollout"]["frozen"]["unmeasured"]["rmse_mm"] for event in first]
    ax.plot(at, frozen, color=INK, marker="_", ms=0.8 * 420 / len(first), mew=1.4, ls="none", zorder=4)
    _millimetres(ax)
    ax.set_xticks(at)
    ax.set_xticklabels([f"{BRIDGE_TITLE[event['bridge']]}, {_version(event['version'])}" for event in first], fontsize=8)
    ax.grid(axis="x", visible=False)
    ax.set_axisbelow(True)
    ax.set_ylabel(f"RMSE of the displacements [mm]\n{GROUP_TITLE['unmeasured']}")
    fig.legend(handles=[*(Patch(facecolor=looks[label].colour if looks[label].filled else "white", edgecolor=looks[label].colour, linewidth=1.4, label=label)
                          for label in found),
                        Line2D([], [], color=INK, marker="_", ms=16, mew=1.4, ls="none", label="a bridge that does not move")],
               loc="outside lower center", ncol=len(found) + 1)
    fig.suptitle(title, x=0.012, ha="left", fontsize=10, fontweight="bold")
    return fig


def figure_boundary_zone(found: dict[str, dict], looks: dict[str, Look], title: str):
    """The split hybrid with a run's own boundary zone against the run itself, label ->
    what :func:`vsgnn.split.with_the_boundary_of` gave of a run, its events pooled: per run
    three marks side by side, each with its number, on an axis in mm from zero: how far its own
    boundary zone is off (a triangle), how far its own interior is off (a circle), and how far
    the interior is off that the core makes of that boundary zone (a square), in the run's look."""
    fig, ax = plt.subplots(figsize=(10, 3.9), constrained_layout=True)
    highest = 0.0
    for at, (label, of) in enumerate(found.items()):
        look, zones = looks[label], of["pooled"]["zones"]
        marks = ((-0.24, "^", zones["boundary"]["model"]["rmse_mm"]), (0.0, "o", zones["interior"]["model"]["rmse_mm"]),
                 (0.24, "s", zones["interior"]["split"]["rmse_mm"]))
        for shift, marker, value in marks:
            ax.plot([at + shift], [value], zorder=3, **_mark(look, marker))
            ax.annotate(_in_mm(value), (at + shift, value), xytext=(0, 6), textcoords="offset points", ha="center", va="bottom", fontsize=7.5, color=MUTED)
            highest = max(highest, value)
    ax.set_ylim(0.0, 1.2 * highest)
    ax.set_xticks(range(len(found)))
    ax.set_xticklabels([_wrapped(label, 13) for label in found], fontsize=7.5)
    ax.set_xlim(-0.6, len(found) - 0.4)
    ax.grid(axis="x", visible=False)
    ax.set_ylabel("RMSE of the displacements [mm]")
    fig.legend(handles=[Line2D([], [], color=MUTED, marker="^", ms=6.5, ls="none", label="the boundary zone of the run (the same in both)"),
                        Line2D([], [], color=MUTED, marker="o", ms=6.5, ls="none", label="the interior of the run itself"),
                        Line2D([], [], color=MUTED, marker="s", ms=6.5, ls="none", label="the interior the core makes of that boundary zone")],
               loc="outside lower center", ncol=2)
    fig.suptitle(title, x=0.012, ha="left", fontsize=10, fontweight="bold")
    return fig


def figure_transfer(runs: dict[str, dict[str, dict]], looks: dict[str, Look], title: str):
    """Runs on a bridge they know and on one they do not, label -> place -> the evaluation
    of a run over the events of that place, the first place the one it knows: per run, on a log
    axis in mm, the RMSE of its rollout on the unmeasured joints at the first place (a hollow
    mark) and at the second (a filled one), joined by a line, in its look, each with its number
    beside it; and across the figure what a bridge that does not move scores at
    each place (dashed at the first, solid at the second), which has to be one number per place."""
    places = list(next(iter(runs.values())))
    if len(places) != 2 or any(list(of) != places for of in runs.values()):
        raise ValueError(f"every run is scored at the same two places, the one it knows first; got {[list(of) for of in runs.values()]}")
    fig, ax = plt.subplots(figsize=(10, 3.9), constrained_layout=True)
    for place, line in zip(places, ("--", "-")):
        frozen = [of[place]["rollout"]["frozen"]["unmeasured"]["rmse_mm"] for of in runs.values()]
        if max(frozen) - min(frozen) > 1e-6 * frozen[0]:
            raise ValueError(f"the runs are not scored over the same events {place}: a bridge that does not move has {sorted(set(frozen))} mm")
        ax.axhline(frozen[0], color=INK, lw=1.0, ls=line, zorder=1, label=f"a bridge that does not move, {place}: {_in_mm(frozen[0])} mm")
    for at, (label, of) in enumerate(runs.items()):
        look = looks[label]
        known, new = (of[place]["rollout"]["model"]["unmeasured"]["rmse_mm"] for place in places)
        ax.plot([at, at], [known, new], color=look.colour, lw=1.2, zorder=2)
        ax.plot([at], [known], zorder=3, **_mark(look._replace(filled=False), "o"))
        ax.plot([at], [new], zorder=3, **_mark(look._replace(filled=True), "o"))
        ax.annotate(_in_mm(new), (at, new), xytext=(8, 0), textcoords="offset points", ha="left", va="center", fontsize=7.5, color=MUTED)
        ax.annotate(_in_mm(known), (at, known), xytext=(8, 0), textcoords="offset points", ha="left", va="center", fontsize=7.5, color=MUTED)
    _millimetres(ax)
    ax.set_xticks(range(len(runs)))
    ax.set_xticklabels([_wrapped(label, 13) for label in runs], fontsize=7.5)
    ax.set_xlim(-0.6, len(runs) - 0.4)
    ax.grid(axis="x", visible=False)
    ax.set_ylabel(f"RMSE of the displacements [mm]\n{GROUP_TITLE['unmeasured']}")
    handles, _ = ax.get_legend_handles_labels()
    fig.legend(handles=[Line2D([], [], color=MUTED, marker="o", ms=6.5, mfc="white", ls="none", label=places[0]),
                        Line2D([], [], color=MUTED, marker="o", ms=6.5, ls="none", label=places[1]), *handles], loc="outside lower center", ncol=2)
    fig.suptitle(title, x=0.012, ha="left", fontsize=10, fontweight="bold")
    return fig


# =========================================================================== #
#  Why the hybrid is worse away from contact
# =========================================================================== #
def _three_figures(value: float) -> str:
    """An error as the number beside a mark, to three figures, also where it is far below a millimetre."""
    if value < 1e-3:
        return f"{value:.2e}"
    return f"{value:,.0f}" if value >= 99.95 else f"{value:#.3g}"


def figure_phases(found: dict[str, dict[str, dict]], looks: dict[str, Look], title: str, group: str = "unmeasured"):
    """The error of runs over the phases of an event, label -> name of a set of events -> what
    :func:`vsgnn.phases.error_by_phase` gave: one panel per set of events, one below the other,
    and per run three marks side by side on a log axis in mm, each with its number, in the run's
    look: its RMSE on the joints of ``group`` before the first contact of an event (a hollow
    circle), at the steps without contact after it (a filled circle) and during contact (a
    square). The last column is a bridge that does not move, which has to score the same for
    every run of a set of events."""
    sets = list(next(iter(found.values())))
    if any(list(of) != sets for of in found.values()):
        raise ValueError(f"every run is scored over the same sets of events, in one order; got {[list(of) for of in found.values()]}")
    # One panel below the other: a column per run and one for a bridge that does not move need the width.
    fig, axes = plt.subplots(len(sets), 1, figsize=(10, 3.0 * len(sets) + 0.7), sharey=True, constrained_layout=True, squeeze=False)
    still = "a bridge that does not move"
    for ax, name in zip(axes[:, 0], sets):
        frozen = [[of[name]["pooled"][phase]["frozen"][group]["rmse_mm"] for phase in ("before", "after", "during")] for of in found.values()]
        if any((mine is None) != (first is None) or (mine is not None and abs(mine - first) > 1e-6 * first) for one in frozen for mine, first in zip(one, frozen[0])):
            raise ValueError(f"the runs are not scored over the same events of {name}: a bridge that does not move differs between them")
        columns = [(label, looks[label], [of[name]["pooled"][phase]["model"][group]["rmse_mm"] for phase in ("before", "after", "during")])
                   for label, of in found.items()] + [(still, Look(INK), frozen[0])]
        for at, (_, look, (before, after, during)) in enumerate(columns):
            for shift, marker, filled, value in ((-0.24, "o", False, before), (0.0, "o", True, after), (0.24, "s", True, during)):
                if value is None:                   # a set of events without a step of this phase has no score there
                    continue
                ax.plot([at + shift], [value], zorder=3, **_mark(look._replace(filled=filled), marker))
                ax.annotate(_three_figures(value), (at + shift, value), xytext=(0, 6), textcoords="offset points", ha="center", va="bottom", fontsize=6.5,
                            color=MUTED, rotation=90)
        ax.set_yscale("log")
        ax.set_xticks(range(len(columns)))
        ax.set_xticklabels([_wrapped(label, 13) for label, _, _ in columns], fontsize=7.5)
        ax.set_xlim(-0.6, len(columns) - 0.4)
        ax.grid(axis="x", visible=False)
        ax.margins(y=0.25)
        ax.set_title(name, loc="left", fontsize=9, fontweight="bold")
    for ax in axes[:, 0]:
        ax.set_ylabel(f"RMSE of the displacements [mm]\n{group}")
    fig.legend(handles=[Line2D([], [], color=MUTED, marker="o", mfc="white", ms=6.5, ls="none", label="before the first contact"),
                        Line2D([], [], color=MUTED, marker="o", ms=6.5, ls="none", label="without contact, after the first"),
                        Line2D([], [], color=MUTED, marker="s", ms=6.5, ls="none", label="during contact")],
               loc="outside lower center", ncol=3)
    fig.suptitle(title, x=0.012, ha="left", fontsize=10, fontweight="bold")
    return fig


def figure_force_of_event(found: dict, title: str, stretch: tuple[float, float], look: Look):
    """The force of a hybrid's network where no bearing is in contact, from what
    :func:`vsgnn.phases.force_of_event` gave for one event: a panel per support edge with the
    stored scalar (a wide light line) and the scalar the network gave (a thin line in the run's
    ``look``) in kN over the seconds of ``stretch``. Both are drawn at the steps without contact
    only, so that the axis is that of those steps; the steps with contact are shaded."""
    time = found["dt"] * np.arange(len(found["in_contact"]))
    in_contact = np.asarray(found["in_contact"], dtype=bool)
    given, stored = (np.array(found[key], dtype=float) for key in ("given_kn", "stored_kn"))
    shown = (time >= stretch[0]) & (time <= stretch[1])
    edges = found["edges"]
    rows = (len(edges) + 1) // 2
    fig, axes = plt.subplots(rows, 2, figsize=(10, 2.1 * rows + 0.9), sharex=True, constrained_layout=True, squeeze=False)
    # The stretches of contact, each from its first step to the step after its last.
    changes = np.flatnonzero(np.diff(np.concatenate([[False], in_contact, [False]]).astype(int)))
    for ax, edge in zip(axes.flat, edges):
        for values, style in ((stored, dict(color=LIGHT_BLUE, lw=3.2)), (given, dict(color=look.colour, lw=0.9))):
            of_edge = np.where(in_contact | ~shown, np.nan, values[:, edge["edge"]])
            ax.plot(time, of_edge, zorder=3, **style)
        for first, after in zip(changes[::2], changes[1::2]):
            if found["dt"] * first <= stretch[1] and found["dt"] * after >= stretch[0]:
                ax.axvspan(found["dt"] * first, found["dt"] * after, color=GRID, lw=0, zorder=1)
        ax.set_xlim(*stretch)
        ax.set_title(f"joint {edge['node']}, {edge['direction']}", loc="left", fontsize=9, fontweight="bold")
        ax.set_ylabel("force [kN]")
    for ax in axes[-1]:
        ax.set_xlabel("time [s]")
    for ax in axes.flat[len(edges):]:
        ax.set_visible(False)
    fig.legend(handles=[Line2D([], [], color=LIGHT_BLUE, lw=3.2, label="the stored difference force"),
                        Line2D([], [], color=look.colour, lw=0.9, label="what the network gave"),
                        Patch(color=GRID, label="steps with contact, left out of both lines")],
               loc="outside lower center", ncol=3)
    fig.suptitle(title, x=0.012, ha="left", fontsize=10, fontweight="bold")
    return fig


#: Where the stored scalar stands in for the network's (:data:`vsgnn.phases.WHERE`), with the mark and the words of each.
SWAPS = {"nowhere": ("o", True, "the hybrid itself"), "elsewhere": ("v", True, "the stored force at the steps without contact"),
         "during": ("^", True, "the stored force at the steps with contact"), "throughout": ("D", False, "the stored force at every step")}


def figure_swaps(found: dict[str, dict[str, dict]], looks: dict[str, Look], title: str, group: str = "unmeasured"):
    """The stored scalar in the place of the network's by phase, label -> where it
    stands in -> what :func:`vsgnn.phases.swapped` gave: three panels, the RMSE on the joints of
    ``group`` over the whole rollout, during contact and elsewhere; per run four marks side by
    side on a log axis in mm, each with its number, in the run's look: the hybrid itself, the
    stored scalar at the steps without contact, at the steps with contact, and at every step."""
    if any(list(of) != list(SWAPS) for of in found.values()):
        raise ValueError(f"every run is rolled out with the stored force {', '.join(SWAPS)}, in that order; got {[list(of) for of in found.values()]}")
    panels = {"rollout": "the whole rollout", "during": "during contact", "elsewhere": "elsewhere"}
    fig, axes = plt.subplots(1, len(panels), figsize=(10, 4.1), sharey=True, constrained_layout=True)
    for ax, (over, said) in zip(axes, panels.items()):
        for at, (label, of) in enumerate(found.items()):
            for shift, (where, (marker, filled, _)) in zip((-0.3, -0.1, 0.1, 0.3), SWAPS.items()):
                value = of[where]["pooled"][over]["model"][group]["rmse_mm"]
                ax.plot([at + shift], [value], zorder=3, **_mark(looks[label]._replace(filled=filled), marker))
                ax.annotate(_three_figures(value), (at + shift, value), xytext=(0, 6), textcoords="offset points", ha="center", va="bottom", fontsize=6.5,
                            color=MUTED, rotation=90)
        ax.set_yscale("log")
        ax.set_xticks(range(len(found)))
        ax.set_xticklabels([_wrapped(label, 13) for label in found], fontsize=7.5)
        ax.set_xlim(-0.6, len(found) - 0.4)
        ax.grid(axis="x", visible=False)
        ax.margins(y=0.25)
        ax.set_title(said, loc="left", fontsize=9, fontweight="bold")
    axes[0].set_ylabel(f"RMSE of the displacements [mm]\n{group}")
    fig.legend(handles=[Line2D([], [], color=MUTED, marker=marker, mfc=MUTED if filled else "white", ms=6.5, ls="none", label=said)
                        for marker, filled, said in SWAPS.values()], loc="outside lower center", ncol=2)
    fig.suptitle(title, x=0.012, ha="left", fontsize=10, fontweight="bold")
    return fig

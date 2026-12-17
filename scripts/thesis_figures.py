"""Draw the result figures of the thesis text in one style (the files r_*.png).

    python scripts/thesis_figures.py <folder for the figures> results/figures/package-1/numbers.json

The numbers are typed in below from the result summaries under results/ (the same values as in
the tables of the thesis); the epochs of package 1 are read from its numbers file. No trained
model is needed.
"""
import json, os, sys
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

OUT = sys.argv[1]
os.makedirs(OUT, exist_ok=True)
PACKAGE_1 = sys.argv[2]

BB, HY, C3, C4 = "#257de0", "#f47230", "#00b894", "#f2a600"
GREY, INK, INK2 = "#8c8c8c", "#191919", "#666666"
W = 5.4  # inches, about the text width

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 8, "axes.titlesize": 8.5,
    "axes.labelsize": 8, "xtick.labelsize": 7.5, "ytick.labelsize": 7.5,
    "legend.fontsize": 7.5, "axes.edgecolor": "#bdbdbd", "axes.linewidth": 0.6,
    "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2,
    "axes.grid": True, "grid.color": "#e6e6e6", "grid.linewidth": 0.5,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.titleweight": "bold", "axes.titlelocation": "left",
    "legend.frameon": False, "savefig.dpi": 300, "lines.linewidth": 1.6, "axes.axisbelow": True,
})

def save(fig, name):
    fig.savefig(f"{OUT}/{name}.png", bbox_inches="tight", facecolor="white")
    plt.close(fig)

def frozen(ax, y, label="frozen bridge", x=0.99):
    ax.axhline(y, color=GREY, lw=1, ls="--", zorder=1)
    ax.text(x, y, f" {label} ({y:g} mm)", transform=ax.get_yaxis_transform(), ha="right",
            va="bottom", color=INK2, fontsize=7)

def dots(ax, x, vals, color, marker="o", filled=True, size=26, jitter=0.07):
    n = len(vals)
    xs = [x + (i - (n - 1) / 2) * jitter for i in range(n)]
    ax.scatter(xs, vals, s=size, marker=marker, zorder=3,
               facecolor=color if filled else "white", edgecolor=color if not filled else "white",
               linewidth=1.2 if not filled else 0.8)
    m = sum(vals) / n
    ax.plot([x - 0.18, x + 0.18], [m, m], color=color, lw=2.2, zorder=4, solid_capstyle="round")

# ---------------------------------------------------------------- 1 package-1 epochs
d = json.load(open(PACKAGE_1))
runs = [("the black box", "black box, rate 1e-3", BB, "-"),
        ("the hybrid, rate falling from 0.001 to 0.0001", "hybrid, rate 1e-3 to 1e-4", HY, "-"),
        ("the hybrid, rate 0.001", "hybrid, rate 1e-3", C3, "-"),
        ("the hybrid, rate 0.0003", "hybrid, rate 3e-4", C4, "-")]
fig, ax = plt.subplots(figsize=(W, 2.6))
for key, lab, col, ls in runs:
    r = d["runs"][key]
    y = [e["unmeasured"]["rmse_mm"] for e in r["validation"]]
    x = list(range(1, len(y) + 1))
    ax.plot(x, y, color=col, ls=ls, marker="o", ms=3, label=lab)
    b = r["best"]["epoch"]
    ax.scatter([b], [y[b - 1]], s=60, facecolor="white", edgecolor=col, linewidth=1.6, zorder=5)
ax.set_yscale("log"); ax.set_xlabel("epoch"); ax.set_ylabel("validation rollout RMSE [mm]")
ax.set_xticks(range(1, 13))
ax.legend(loc="upper right", ncol=2)
save(fig, "r_p1_epochs")

# ---------------------------------------------------------------- 2 main comparison per run
main = {  # (6 epochs, 12 epochs) per repetition
    "Loma Prieta": {"bb": ([0.523, 0.512, 0.619], [0.436, 0.419, 0.394]),
                    "hy": ([1.04, 0.300, 0.634], [0.668, 0.300, 0.634])},
    "San Fernando": {"bb": ([0.964, 1.01, 0.995], [0.788, 0.893, 0.756]),
                     "hy": ([1.29, 0.725, 0.662], [1.04, 0.725, 0.662])},
}
fig, axs = plt.subplots(1, 2, figsize=(W, 2.5), sharey=True)
for ax, (rec, v) in zip(axs, main.items()):
    dots(ax, 0, v["bb"][0], BB, filled=False); dots(ax, 1, v["bb"][1], BB)
    dots(ax, 2.4, v["hy"][0], HY, filled=False); dots(ax, 3.4, v["hy"][1], HY)
    ax.set_xticks([0, 1, 2.4, 3.4]); ax.set_xticklabels(["6", "12", "6", "12"])
    ax.text(0.5, -0.2, "black box", transform=ax.get_xaxis_transform(), ha="center", color=BB, fontsize=7.5)
    ax.text(2.9, -0.2, "hybrid", transform=ax.get_xaxis_transform(), ha="center", color=HY, fontsize=7.5)
    ax.set_title(rec + (" (chose checkpoints)" if rec == "Loma Prieta" else " (test record)"))
    ax.set_xlim(-0.6, 4.0); ax.set_ylim(0, 1.4)
axs[0].set_ylabel("RMSE, unmeasured joints [mm]")
save(fig, "r_main_comparison")

# ---------------------------------------------------------------- 3 package-3b epochs
ep = {"black box, rep. 0": [3.24, 0.915, 0.761, 0.967, 0.523, 0.932, 0.506, 0.498, 0.916, 0.458, 0.849, 0.436],
      "black box, rep. 1": [1.36, 0.770, 0.920, 1.41, 0.512, 0.632, 0.487, 0.419, 0.456, 0.447, 0.534, 0.428],
      "black box, rep. 2": [1.40, 3.37, 0.994, 0.847, 0.765, 0.619, 0.475, 0.446, 0.778, 0.723, 0.394, 0.467],
      "hybrid, rep. 0": [3.90, 3.95, 1.45, 3.04, 1.64, 1.04, 1.67, 3.95, 2.97, 1.22, 1.17, 0.668],
      "hybrid, rep. 1": [4.06, 4.28, 2.09, 1.24, 1.14, 0.300, 4.97, 0.382, 0.405, 1.47, 4.22, 0.453],
      "hybrid, rep. 2": [3.82, 4.59, 1.70, 2.04, 0.634, 0.696, 1.45, 3.11, 1.70, 1.33, 2.66, 0.923]}
kept = {"black box, rep. 0": 12, "black box, rep. 1": 8, "black box, rep. 2": 11,
        "hybrid, rep. 0": 12, "hybrid, rep. 1": 6, "hybrid, rep. 2": 5}
styles = ["-", "--", ":"]
fig, ax = plt.subplots(figsize=(W, 2.7))
x = list(range(1, 13))
for i, (k, y) in enumerate(ep.items()):
    col = BB if k.startswith("black") else HY
    ax.plot(x, y, color=col, ls=styles[i % 3], marker="o", ms=2.5, lw=1.3)
    b = kept[k]; ax.scatter([b], [y[b - 1]], s=55, facecolor="white", edgecolor=col, linewidth=1.6, zorder=5)
ax.axvspan(6.5, 12.5, color="#f4f4f4", zorder=0)
ax.text(9.5, 6.0, "learning rate held at 1e-4", ha="center", color=INK2, fontsize=7)
ax.text(3.5, 6.0, "falling from 1e-3 to 1e-4", ha="center", color=INK2, fontsize=7)
ax.set_yscale("log"); ax.set_ylim(0.25, 9); ax.set_xlim(0.5, 12.5); ax.set_xticks(x)
ax.set_xlabel("epoch"); ax.set_ylabel("validation rollout RMSE [mm]")
h = [Line2D([], [], color=BB, label="black box"), Line2D([], [], color=HY, label="hybrid")] + \
    [Line2D([], [], color=INK2, ls=s, label=f"rep. {i}") for i, s in enumerate(styles)] + \
    [Line2D([], [], marker="o", ls="", mfc="white", mec=INK2, ms=6, label="kept epoch")]
ax.legend(handles=h, loc="upper center", ncol=6, bbox_to_anchor=(0.5, -0.2))
from matplotlib.ticker import FixedLocator, ScalarFormatter, NullFormatter
ax.yaxis.set_major_locator(FixedLocator([0.3, 0.5, 1, 2, 4, 8])); ax.yaxis.set_major_formatter(ScalarFormatter()); ax.yaxis.set_minor_formatter(NullFormatter())
save(fig, "r_epochs_3b")

# ---------------------------------------------------------------- 4 contact split (means and ranges)
cs = {"Loma Prieta": {"during contact": {"bb": (1.38, 1.27, 1.52), "hy": (1.05, 0.59, 1.33)},
                      "elsewhere": {"bb": (0.22, 0.20, 0.24), "hy": (0.48, 0.27, 0.59)}},
      "San Fernando": {"during contact": {"bb": (2.05, 1.91, 2.24), "hy": (1.39, 1.14, 1.59)},
                       "elsewhere": {"bb": (0.31, 0.27, 0.36), "hy": (0.67, 0.53, 0.93)}}}
fig, axs = plt.subplots(1, 2, figsize=(W, 2.4), sharey=True)
for ax, (rec, v) in zip(axs, cs.items()):
    for j, ph in enumerate(["during contact", "elsewhere"]):
        for dx, key, col in [(-0.15, "bb", BB), (0.15, "hy", HY)]:
            m, lo, hi = v[ph][key]
            ax.plot([j + dx, j + dx], [lo, hi], color=col, lw=1.4, zorder=2)
            ax.scatter([j + dx], [m], s=36, color=col, zorder=3, edgecolor="white", linewidth=0.8)
    ax.set_xticks([0, 1]); ax.set_xticklabels(["during contact", "elsewhere"]); ax.set_xlim(-0.6, 1.6)
    ax.set_title(rec); ax.set_ylim(0, 2.5)
axs[0].set_ylabel("RMSE, unmeasured joints [mm]")
axs[1].legend(handles=[Line2D([], [], marker="o", color=BB, label="black box"),
                       Line2D([], [], marker="o", color=HY, label="hybrid")], loc="upper right")
save(fig, "r_contact_split")

# ---------------------------------------------------------------- 5 phases
ph = {"Loma Prieta": {"bb": ([0.126, 0.140, 0.137], [0.205, 0.245, 0.233], None),
                      "hy": ([0.0415, 0.0562, 0.0247], [0.614, 0.277, 0.589], [0.123, 0.0967, 0.112])},
      "San Fernando": {"bb": ([0.138, 0.153, 0.151], [0.302, 0.402, 0.326], None),
                       "hy": ([0.0287, 0.0362, 0.0219], [1.05, 0.594, 0.624], [0.104, 0.0633, 0.105])}}
fig, axs = plt.subplots(1, 2, figsize=(W * 1.15, 2.8), sharey=True)
for ax, (rec, v) in zip(axs, ph.items()):
    for key, col, off in [("bb", BB, -0.12), ("hy", HY, 0.12)]:
        before, after, swap = v[key]
        ax.scatter([0 + off] * 3, before, s=24, color=col, edgecolor="white", linewidth=0.6, zorder=3)
        ax.scatter([1 + off] * 3, after, s=24, color=col, edgecolor="white", linewidth=0.6, zorder=3)
        if swap:
            ax.scatter([2 + off] * 3, swap, s=26, marker="^", facecolor="white", edgecolor=col, linewidth=1.2, zorder=3)
    ax.set_yscale("log"); ax.set_ylim(0.015, 2)
    ax.set_xticks([0, 1, 2]); ax.set_xticklabels(["before\nfirst contact", "after\nfirst contact", "after, stored\nforce in contact"], fontsize=6.8)
    ax.set_xlim(-0.5, 2.5); ax.set_title(rec)
axs[0].set_ylabel("RMSE, unmeasured joints [mm]")
axs[1].legend(handles=[Line2D([], [], marker="o", ls="", color=BB, label="black box"),
                       Line2D([], [], marker="o", ls="", color=HY, label="hybrid"),
                       Line2D([], [], marker="^", ls="", mfc="white", mec=HY, label="hybrid with the stored\nforce during contact")],
              loc="upper center", fontsize=7, ncol=3, bbox_to_anchor=(-0.1, -0.22))
save(fig, "r_phases")

# ---------------------------------------------------------------- 6 message passing
fig, axs = plt.subplots(1, 2, figsize=(W, 2.3), gridspec_kw={"width_ratios": [1, 1]})
ax = axs[0]
labs, vals = ["A\nlocal only", "C\nover supports", "S\nover sensors"], [3.64, 0.91, 0.69]
ax.bar(range(3), vals, color=BB, width=0.55); ax.grid(axis="x", visible=False)
for i, v in enumerate(vals): ax.text(i, v + 0.05, f"{v:.2f}", ha="center", fontsize=7.5, color=INK)
ax.set_xticks(range(3)); ax.set_xticklabels(labs); ax.set_ylabel("RMSE, unmeasured joints [mm]")
ax.set_title("Pooling (3 layers)"); ax.set_ylim(0, 4.2)
ax = axs[1]
labs, vals = ["3", "6", "8"], [0.69, 0.64, 0.75]
ax.bar(range(3), vals, color=BB, width=0.55); ax.grid(axis="x", visible=False)
for i, v in enumerate(vals): ax.text(i, v + 0.02, f"{v:.2f}", ha="center", fontsize=7.5, color=INK)
ax.set_xticks(range(3)); ax.set_xticklabels(labs); ax.set_xlabel("message-passing layers")
ax.set_title("Depth (pool S)"); ax.set_ylim(0, 1.0)
fig.tight_layout()
save(fig, "r_message_passing")

# ---------------------------------------------------------------- 7 sensors
fig, ax = plt.subplots(figsize=(W * 0.85, 2.6))
n = [4, 8, 16]
ax.plot(n, [2.59, 1.58, 1.10], color=HY, marker="o", label="layout per run, scored on new layouts")
ax.plot(n, [3.07, 1.48, 1.12], color=BB, marker="o", label="layout per run, scored on the fixed layout")
ax.scatter([8], [4.23], s=55, marker="D", facecolor="white", edgecolor=HY, linewidth=1.4, zorder=4,
           label="one fixed layout, scored on new layouts")
ax.scatter([8], [0.69], s=55, marker="D", facecolor="white", edgecolor=BB, linewidth=1.4, zorder=4,
           label="one fixed layout, scored on that layout")
ax.set_xscale("log", base=2); ax.set_xticks(n); ax.set_xticklabels(["4", "8", "16"])
ax.set_xlabel("number of accelerometers"); ax.set_ylabel("RMSE, unmeasured joints [mm]"); ax.set_ylim(0, 4.6)
ax.legend(loc="upper center", fontsize=6.8, ncol=2, bbox_to_anchor=(0.5, -0.2))
save(fig, "r_sensors")

# ---------------------------------------------------------------- 8 Hector Mine
fig, ax = plt.subplots(figsize=(W * 0.75, 2.5))
cats = ["all steps", "during contact", "elsewhere"]
held = [2.47, 6.83, 0.670]; base = [2.27, 6.09, 0.839]; frz = [19.8, 39.4, 15.2]
for i in range(3):
    ax.scatter([i - 0.12], [held[i]], s=40, facecolor="white", edgecolor=BB, linewidth=1.4, zorder=3)
    ax.scatter([i + 0.12], [base[i]], s=40, color=BB, zorder=3)
    ax.scatter([i], [frz[i]], s=40, marker="_", color=GREY, linewidth=2, zorder=3)
ax.set_yscale("log"); ax.set_xticks(range(3)); ax.set_xticklabels(cats); ax.set_xlim(-0.5, 2.5)
ax.set_ylabel("RMSE, unmeasured joints [mm]")
ax.legend(handles=[Line2D([], [], marker="o", ls="", mfc="white", mec=BB, label="trained without its synthetics"),
                   Line2D([], [], marker="o", ls="", color=BB, label="trained with its synthetics"),
                   Line2D([], [], marker="_", ls="", color=GREY, mew=2, ms=10, label="frozen bridge")],
          loc="lower left", fontsize=7)
save(fig, "r_hector")

# ---------------------------------------------------------------- 9 transfer
rows = [  # label, black box values, hybrid values, core, frozen
    ("3-span → 2-span", [167], [1984], 19.0, 22.7),
    ("  same, damping inputs in range", [17.7], [91.7], 19.0, 22.7),
    ("2- and 3-span → 1-span", [14.7], [21.7], 28.0, 29.7),
    ("2- and 3-span → symmetric, pier-deep", [408], [4.42], 15.9, 18.5),
    ("2-span → symmetric, pier-deep", [12.9, 10.7, 11.6], [1065, 1167, 1993], 15.9, 18.5),
    ("2- and 3-span → symmetric, lens", [10.9], [10.4], 15.1, 17.5),
    ("2-span → symmetric, lens", [13.5, 15.6, 296], [934, 1287, 1352], 15.1, 17.5),
]
fig, ax = plt.subplots(figsize=(W, 3.0))
for i, (lab, bbv, hyv, core, frz) in enumerate(rows):
    y = len(rows) - 1 - i
    ax.scatter(bbv, [y + 0.12] * len(bbv), s=26, color=BB, zorder=3, edgecolor="white", linewidth=0.5)
    ax.scatter(hyv, [y - 0.12] * len(hyv), s=26, color=HY, zorder=3, edgecolor="white", linewidth=0.5)
    ax.scatter([core], [y], s=30, marker="s", facecolor="white", edgecolor=C3, linewidth=1.2, zorder=3)
    ax.scatter([frz], [y], s=60, marker="|", color=INK, linewidth=1.6, zorder=4)
ax.set_yticks(range(len(rows))); ax.set_yticklabels([r[0] for r in rows][::-1])
ax.set_xscale("log"); ax.set_xlabel("RMSE on the test bridge, unmeasured joints [mm]")
ax.grid(axis="y", visible=False)
ax.legend(handles=[Line2D([], [], marker="o", ls="", color=BB, label="black box"),
                   Line2D([], [], marker="o", ls="", color=HY, label="hybrid"),
                   Line2D([], [], marker="s", ls="", mfc="white", mec=C3, label="hybrid's core alone"),
                   Line2D([], [], marker="|", ls="", color=INK, ms=9, mew=1.6, label="frozen bridge")],
          loc="lower center", fontsize=7, ncol=4, bbox_to_anchor=(0.35, 1.0))
save(fig, "r_transfer")

# ---------------------------------------------------------------- 10 stage 2 versions
ver = ["design", "V0", "V1", "V2", "V3", "V4", "V5", "V6", "V7", "V8", "V9"]
bbs = [0.459, 0.509, 0.435, 0.606, 0.608, 0.869, 0.842, 0.847, 0.613, 1.02, 0.688]
hys = [3.13, 4.62, 2.03, 5.48, 5.63, 81.2, 6.50, 3.71, 9.44, 73.4, 82.2]
frz = [18.6, 17.7, 16.5, 18.1, 19.6, 17.4, 17.9, 17.6, 18.9, 17.1, 18.1]
fig, ax = plt.subplots(figsize=(W, 2.5))
x = range(len(ver))
ax.axvspan(4.5, 10.5, color="#f4f4f4", zorder=0)
ax.text(2, 120, "trained on", ha="center", color=INK2, fontsize=7.5); ax.text(7.5, 120, "not trained on", ha="center", color=INK2, fontsize=7.5)
ax.scatter(x, bbs, s=30, color=BB, zorder=3, label="black box")
ax.scatter(x, hys, s=30, color=HY, zorder=3, label="hybrid")
ax.scatter(x, frz, s=60, marker="_", color=INK, linewidth=1.6, zorder=3, label="frozen bridge")
ax.set_yscale("log"); ax.set_ylim(0.3, 300); ax.set_xticks(list(x)); ax.set_xticklabels(ver); ax.set_xlim(-0.5, 10.5)
ax.set_ylabel("RMSE, unmeasured joints [mm]"); ax.set_xlabel("version of the reference bridge")
ax.legend(loc="upper center", ncol=3, fontsize=7, bbox_to_anchor=(0.5, -0.25))
save(fig, "r_stage2")
print("done")

"""Module 11. Figures 2 and 3 of the article, from the CSV files in results/."""
import csv

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

import config as c

plt.rcParams.update({
    "font.size": 9, "axes.spines.top": False, "axes.spines.right": False,
    "axes.edgecolor": "#999999", "axes.grid": True, "grid.color": "#e8e8e8",
    "grid.linewidth": 0.6, "axes.axisbelow": True, "text.color": "#16303b",
    "axes.labelcolor": "#16303b", "xtick.color": "#555555", "ytick.color": "#555555",
    "legend.frameon": False, "pdf.fonttype": 42, "axes.titlesize": 9.5,
    "axes.titleweight": "bold", "axes.titlelocation": "left",
})
# E and F give the same curve within the confidence intervals, so F stands for both.
STYLE = {
    "A": ("#257de0", "o", "-", "A: local"),
    "D": ("#e0641c", "s", "-", "D: shared, FIFO"),
    "F": ("#6a4ce2", "v", "-", "E, F: shared, priority"),
    "H": ("#333333", "P", "--", "H: hybrid"),
}


def draw(ax, file, x, runs, scale=1):
    """One throughput curve per run, with 95% confidence intervals."""
    with open(c.RESULTS / file, newline="") as f:
        rows = list(csv.DictReader(f))
    for run in runs:
        color, marker, line, name = STYLE[run]
        mine = [r for r in rows if r["run"] == run]
        ax.errorbar([scale * float(r[x]) for r in mine], [float(r["throughput_mbps"]) for r in mine],
                    [float(r["throughput_mbps_ci95"]) for r in mine], color=color, marker=marker,
                    linestyle=line, label=name, linewidth=1.7, markersize=8 if run == "D" else 5.5,
                    markeredgecolor="white", markeredgewidth=0.7)
    ax.set_ylim(0, 540)


def save(figure, name, axis, columns, room):
    lines, names = axis.get_legend_handles_labels()
    figure.legend([line[0] for line in lines], names, loc="lower center", ncol=columns)
    figure.tight_layout(rect=(0, room, 1, 1), w_pad=2)
    figure.savefig(c.RESULTS / f"{name}.pdf")
    figure.savefig(c.RESULTS / f"{name}.png", dpi=150)
    plt.close(figure)


def figure_2():
    figure, axes = plt.subplots(2, 2, figsize=(7.0, 4.2))
    files = [("One request at a time", "sweep_round_trip.csv", "sweep_share.csv"),
             ("Batched", "summary/batched_round_trip.csv", "summary/batched_share.csv")]
    for row, (mode, trips, shares) in enumerate(files):
        left, right = axes[row]
        draw(left, trips, "round_trip", "ADF")
        left.set(title=f"({'ac'[row]}) {mode}: slower network", xlabel="Network round trip (ms)",
                 ylabel="Throughput (Mbit/s)", xlim=(0, 6.2))
        draw(right, shares, "share", "ADF", 100)
        right.set(title=f"({'bd'[row]}) {mode}: more uneven load",
                  xlabel="Users in the busiest cell (% of all users)", xlim=(20, 103))
    for ax in axes[1]:
        ax.set_ylim(400, 520)                   # to show small differences
    save(figure, "figure_2", axes[0, 0], 3, 0.055)


def figure_3():
    figure, (first, second, third) = plt.subplots(1, 3, figsize=(7.0, 2.5), sharey=True)
    draw(first, "sweep_workers.csv", "workers", "DF")
    with open(c.RESULTS / "table5.csv", newline="") as f:
        local = next(float(r["throughput_mbps"]) for r in csv.DictReader(f) if r["run"] == "A")
    first.axhline(local, color=STYLE["A"][0], linewidth=1.7)
    first.text(4.1, 335, "A: four workers", ha="right", va="top", fontsize=8.5)
    first.set(title="(a) Smaller shared pool", xlabel="Shared workers",
              ylabel="Throughput (Mbit/s)", xticks=c.WORKERS_SWEEP, xlim=(0.8, 4.2))
    draw(second, "summary/hybrid.csv", "round_trip", "ADFH")
    second.set(title="(b) Hybrid design", xlabel="Network round trip (ms)", xlim=(0, 6.2))
    draw(third, "summary/spread.csv", "spread", "AD")
    third.set(title="(c) Requests spread out", xlabel="Arrival time span (ms)", xlim=(-0.7, 20.7))
    save(figure, "figure_3", second, 4, 0.09)


if __name__ == "__main__":
    figure_2()
    figure_3()
    print("FIGURES COMPLETE")

"""Module 10. The tables and curves of the article, from the raw rows of each random seed.

batching.py and robustness.py write one row per seed. This module averages the seeds and
writes table5.csv, and the curves of Figures 2 and 3 and Table 6 in results/summary/.
Run it after simulate.py, batching.py and robustness.py.
"""
import csv

import numpy as np

import config as c
from scheduler import cars_per_cell
from simulate import T_95

OUT = c.RESULTS / "summary"
OUT.mkdir(exist_ok=True)


def rows_of(name, **wanted):
    """Rows of a CSV file whose columns have the wanted values."""
    with open(c.RESULTS / name, newline="") as f:
        for row in csv.DictReader(f):
            if all(same(row[k], v) for k, v in wanted.items()):
                yield row


def same(text, value):
    return text == value if isinstance(value, str) else float(text) == value


def curves(rows, x, metric="throughput_mbps"):
    """Mean and 95% interval over the seeds: {(run, x): (mean, interval)}."""
    groups = {}
    for row in rows:
        groups.setdefault((row["run"], float(row[x])), []).append(float(row[metric]))
    return {key: (np.mean(v), T_95 * np.std(v, ddof=1) / np.sqrt(len(v)))
            for key, v in groups.items()}


def save(name, x, points):
    with open(OUT / name, "w", newline="") as f:
        out = csv.writer(f)
        out.writerow([x, "run", "throughput_mbps", "throughput_mbps_ci95"])
        for (run, value), (mean, interval) in points.items():
            out.writerow([value, run, round(mean, 4), round(interval, 4)])


def limit(points, run, sign=1):
    """Round trip at which a shared run stops being better than Run A (straight lines
    between the points). sign is 1 if more is better and -1 if less is better."""
    trips = np.array(sorted(x for r, x in points if r == run))
    gain = np.array([sign * (points[run, x][0] - points["A", x][0]) for x in trips])
    if gain[0] <= 0:
        return 0.0
    last = np.flatnonzero(gain <= 0)[0]
    left, right = gain[last - 1], gain[last]
    return trips[last - 1] + (trips[last] - trips[last - 1]) * left / (left - right)


def predicted_limits():
    """Condition (5) for the default load, one at a time (s) and batched (b)."""
    users = np.array(cars_per_cell(c.CARS, c.BUSY_SHARE))
    imbalance = users.var() / users.mean()
    s = np.loadtxt(c.RESULTS / "service_ms.csv", skiprows=1).mean()
    size, time = np.loadtxt(c.RESULTS / "batch_ms.csv", delimiter=",", skiprows=1).T
    b = np.polyfit(size[size >= 12], time[size >= 12], 1)[0]
    return s / 2 * imbalance, b * imbalance


def table_5():
    """Rows of the default load. The batched columns come from batching.csv."""
    batched = {m: curves(rows_of("batching.csv", mode="batched", busy_share=c.BUSY_SHARE,
                                 round_trip_ms=1.0), "round_trip_ms", m)
               for m in ("throughput_mbps", "beam_loss_db")}
    rows = [{k: v for k, v in r.items() if k != "cars"} for r in rows_of("sweep_cars.csv", cars=c.CARS)]
    for row in rows:
        for metric, points in batched.items():
            row["batched_" + metric] = round(points[row["run"], 1.0][0], 4)
    with open(c.RESULTS / "table5.csv", "w", newline="") as f:
        out = csv.DictWriter(f, rows[0])
        out.writeheader()
        out.writerows(rows)


def main():
    table_5()
    default = dict(busy_share=c.BUSY_SHARE)
    one, batch = dict(mode="one by one"), dict(mode="batched")
    save("batched_round_trip.csv", "round_trip",
         curves(rows_of("batching.csv", **batch, **default), "round_trip_ms"))
    save("batched_share.csv", "share",
         curves(rows_of("batching.csv", **batch, round_trip_ms=1.0), "busy_share"))
    save("hybrid.csv", "round_trip", curves(rows_of("robustness/fairness.csv"), "round_trip_ms"))
    save("spread.csv", "spread", curves(rows_of("robustness/spread.csv", round_trip_ms=1.0), "spread"))

    # Table 6
    by_queue, by_batch = predicted_limits()
    cases = [("Default, one request at a time", by_queue, "batching.csv", {**one, **default}, "throughput_mbps"),
             ("Default, batched", by_batch, "batching.csv", {**batch, **default}, "throughput_mbps"),
             ("Wide beam used while waiting", None, "robustness/fairness.csv", {}, "fallback_mbps")]
    cases += [(f"SNR of {snr} dB", None, "robustness/snr.csv", dict(snr_db=snr), "throughput_mbps")
              for snr in (15, 25)]
    cases += [(f"Newly trained network {n}", None, "robustness/networks.csv", dict(network=n), "throughput_mbps")
              for n in range(1, 6)]
    with open(OUT / "table6.csv", "w", newline="") as f:
        out = csv.writer(f)
        out.writerow(["case", "condition_5_ms", "limit_average_delay_ms", "limit_throughput_D_ms",
                      "limit_throughput_F_ms", "gain_D_over_A_percent_at_1ms"])
        for name, predicted, file, wanted, metric in cases:
            rate = curves(rows_of(file, **wanted), "round_trip_ms", metric)
            delay = ""
            if predicted:
                delay = round(limit(curves(rows_of(file, **wanted), "round_trip_ms", "mean_delay_ms"), "D", -1), 2)
            gain = 100 * (rate["D", 1.0][0] / rate["A", 1.0][0] - 1)
            out.writerow([name, round(predicted, 2) if predicted else "", delay,
                          round(limit(rate, "D"), 2), round(limit(rate, "F"), 2), round(gain, 1)])
    print("SUMMARY COMPLETE")


if __name__ == "__main__":
    main()

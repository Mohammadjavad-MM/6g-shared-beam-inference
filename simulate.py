"""Module 6. Runs A to F over every sweep in the article (Section 4).

Needs in results/:  model test data (network.py),
                    service_ms.csv, wake_up_ms.csv and network_ms.csv (ec2_measure.py).
Writes one CSV file per figure. Every value is a mean over 10 seeds with its 95% interval.
"""
import csv
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np

import config as c
from channel import coherence_time
from metrics import TestCars
from scheduler import RUNS, answer_times, cars_per_cell

T_95 = 2.262                    # Student t value for 10 seeds (9 degrees of freedom)


def measured(name):
    """Times recorded on EC2, in seconds."""
    return np.loadtxt(c.RESULTS / name, skiprows=1) / 1000


class Simulator:
    def __init__(self):
        self.cars = TestCars()
        self.coherence = coherence_time(self.cars.x, self.cars.d, self.cars.v)
        self.service = measured("service_ms.csv")
        self.wake_up = float(measured("wake_up_ms.csv"))
        self.network = measured("network_ms.csv")

    def point(self, seed, runs="ABCDEF", cars=c.CARS, share=c.BUSY_SHARE,
              round_trips=(c.ROUND_TRIP,), workers=c.WORKERS):
        """One simulation point per run and round trip. Every run sees the same draws."""
        rng = np.random.default_rng(1000 + seed)
        shape = (c.FRAMES, cars)
        cells = np.repeat(np.arange(c.CELLS), cars_per_cell(cars, share))
        car = rng.integers(0, len(self.cars.x), shape)
        deadline = rng.permuted(np.tile(np.resize(c.DEADLINES, cars), (c.FRAMES, 1)), axis=1)
        service = rng.choice(self.service, shape)
        ec2_trip = rng.choice(self.network, shape)
        tie = rng.random(shape)

        for run in runs:
            remote = RUNS[run][0]
            waited = answer_times(run, service, deadline, self.coherence[car], tie, cells,
                                  workers, self.wake_up)
            for trip in round_trips:
                # Fiber fills the gap between the measured EC2 trip and the wanted trip
                fiber = trip - np.median(self.network)
                if fiber < 0:
                    raise ValueError("round trip is below the one measured on EC2")
                delay = waited + (fiber + ec2_trip if remote else 0)
                yield run, trip, self.cars.score(car, delay, deadline, cells)


SWEEPS = {
    "cars": [dict(cars=k) for k in c.CARS_SWEEP],
    "share": [dict(share=a) for a in c.SHARE_SWEEP],
    "round_trip": [dict(round_trips=tuple(c.ROUND_TRIP_SWEEP))],
    "workers": [dict(workers=w, runs="BDEF") for w in c.WORKERS_SWEEP],
}


def one_job(job):
    """All rows of one sweep value and one seed."""
    sweep, options, seed = job
    rows = []
    for run, trip, scores in simulator.point(seed, **options):
        value = trip * 1000 if sweep == "round_trip" else next(iter(options.values()))
        rows.append((value, run, scores))
    return sweep, rows


def start_worker():
    global simulator
    simulator = Simulator()


def main(processes):
    jobs = [(name, options, seed) for name, points in SWEEPS.items()
            for options in points for seed in c.SEEDS]
    collected = {name: {} for name in SWEEPS}
    with ProcessPoolExecutor(processes, initializer=start_worker) as pool:
        for number, (name, rows) in enumerate(pool.map(one_job, jobs), 1):
            for value, run, scores in rows:
                collected[name].setdefault((value, run), []).append(scores)
            if number % 20 == 0:
                print(f"{number} of {len(jobs)} jobs done", flush=True)

    for name, points in collected.items():
        with open(c.RESULTS / f"sweep_{name}.csv", "w", newline="") as f:
            out = csv.writer(f)
            metrics = list(next(iter(points.values()))[0])
            out.writerow([name, "run"] + [m + end for m in metrics for end in ("", "_ci95")])
            for (value, run), seeds in points.items():
                line = [round(value, 4), run]
                for m in metrics:
                    values = np.array([s[m] for s in seeds])
                    line += [round(values.mean(), 4),
                             round(T_95 * values.std(ddof=1) / np.sqrt(len(values)), 4)]
                out.writerow(line)
    print("SIMULATION COMPLETE")


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 2)

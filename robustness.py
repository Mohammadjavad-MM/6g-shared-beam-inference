"""Module 9. Is the conclusion still true when the assumptions change? (Figure 3, Table 6)

Uses the other modules without changing them. Needs the files of the main experiment
in results/ and writes one CSV file per question in results/robustness/.
Every row is one random seed, so differences between runs can be compared seed by seed.

Run:  python robustness.py train 1      (also 2, 3, 4 and 5: five new networks)
      python robustness.py simulate 2   (2 = number of processes)
"""
import csv
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from unittest.mock import patch

import numpy as np

import config as c
import dataset
import metrics
from channel import coherence_time
from scheduler import RUNS, answer_times, cars_per_cell

OUT = c.RESULTS / "robustness"
OUT.mkdir(exist_ok=True)
TRIPS = [0.00025] + [0.0005 * i for i in range(1, 21)]      # 0.25 to 10 ms
SHORT_TRIPS = [0.0005 * i for i in range(1, 13)]            # 0.5 to 6 ms, as in the article
NETWORKS = [1, 2, 3, 4, 5]


def measured(name):
    return np.loadtxt(c.RESULTS / name, skiprows=1) / 1000


# ---------------------------------------------------------------- five new networks

def other_drives(number):
    """New roads, speeds and reflections for training and testing."""
    return dataset.make_drives(2027 + number)


def train_again(number):
    """The training of network.py with new trajectories and new initial weights."""
    import torch
    import network
    folder = OUT / f"network{number}"
    folder.mkdir(exist_ok=True)
    set_seed = torch.manual_seed
    with patch.object(network, "make_drives", lambda: other_drives(number)), \
         patch.object(torch, "manual_seed", lambda _: set_seed(42 + number)), \
         patch.object(c, "RESULTS", folder):
        network.train(c.SNR_DB)


@lru_cache(maxsize=2)
def users(snr_db, number):
    """Test users with the beams chosen by the network. Number 0 is the main network."""
    if number == 0:
        return metrics.TestCars(snr_db)
    with patch.object(metrics, "make_drives", lambda: other_drives(number)), \
         patch.object(c, "RESULTS", OUT / f"network{number}"):
        return metrics.TestCars(snr_db)


# ---------------------------------------------------------------- two more schedulers

def serve_spread(service, arrival, workers, wake_up):
    """FIFO queue when requests do not arrive together. Returns the delay of each request."""
    frames, requests = service.shape
    row = np.arange(frames)
    free_at = np.full((frames, workers), wake_up)
    delay = np.zeros_like(service)
    order = arrival.argsort(axis=1)
    for position in range(requests):
        request = order[:, position]
        worker = free_at.argmin(axis=1)
        start = np.maximum(free_at[row, worker], arrival[row, request])
        done = start + service[row, request]
        free_at[row, worker] = done
        delay[row, request] = done - arrival[row, request]
    return delay


def serve_hybrid(service, tie, cells, trip, wake_up):
    """Run H: a worker at every base station, and busy cells send their overflow to others.

    Quiet cells are served first, so they keep their own worker. Every other request goes
    where it is expected to finish first. A worker in another cell costs one round trip.
    """
    frames, requests = service.shape
    row = np.arange(frames)
    expected = service.mean()
    free_at = np.full((frames, c.CELLS), wake_up)
    delay = np.zeros_like(service)
    for cell in np.argsort(np.bincount(cells, minlength=c.CELLS), kind="stable"):
        members = np.flatnonzero(cells == cell)
        away = np.arange(c.CELLS) != cell
        order = tie[:, members].argsort(axis=1)
        for position in range(len(members)):
            request = members[order[:, position]]
            start = np.maximum(free_at, away * trip[:, None] / 2)
            worker = (start + expected + away * trip[:, None] / 2).argmin(axis=1)
            done = start[row, worker] + service[row, request]
            free_at[row, worker] = done
            delay[row, request] = done + away[worker] * trip / 2
    return delay


# ---------------------------------------------------------------- one simulation point

def point(seed, runs, trips=(c.ROUND_TRIP,), cars=c.CARS, share=c.BUSY_SHARE, workers=c.WORKERS,
          speed=1.0, spread=0.0, deadlines=c.DEADLINES, snr_db=c.SNR_DB, network=0):
    """The point of simulate.py, with the same random draws and more options."""
    test = users(snr_db, network)
    network_ms, wake_up = measured("network_ms.csv"), float(measured("wake_up_ms.csv"))
    rng = np.random.default_rng(1000 + seed)
    shape = (c.FRAMES, cars)
    cells = np.repeat(np.arange(c.CELLS), cars_per_cell(cars, share))
    car = rng.integers(0, len(test.x), shape)
    deadline = rng.permuted(np.tile(np.resize(deadlines, cars), (c.FRAMES, 1)), axis=1)
    service = rng.choice(measured("service_ms.csv"), shape) * speed
    ec2_trip = rng.choice(network_ms, shape)
    tie = rng.random(shape)
    arrival = rng.random(shape) * spread
    coherence = coherence_time(test.x, test.d, test.v)[car]

    for run in runs:
        if run == "H":
            waited = None
        elif spread:                                        # only used with A and D (FIFO)
            waited = np.zeros(shape)
            for queue in ([cells >= 0] if RUNS[run][1] else [cells == m for m in range(c.CELLS)]):
                waited[:, queue] = serve_spread(service[:, queue], arrival[:, queue],
                                                workers if RUNS[run][1] else 1, wake_up)
        else:
            waited = answer_times(run, service, deadline, coherence, tie, cells, workers, wake_up)
        for trip in trips:
            fiber = trip - np.median(network_ms)
            if run == "H":
                delay = serve_hybrid(service, tie, cells, fiber + ec2_trip[:, 0], wake_up)
            else:
                delay = waited + (fiber + ec2_trip if RUNS[run][0] else 0)
            scores = test.score(car, delay, deadline, cells)
            rate = np.where(delay <= deadline, metrics.read(test.rate, car, delay), 0)
            rate *= c.BANDWIDTH / c.FRAME / 1e6
            scores["quiet_cells_mbps"] = rate[:, cells != 0].mean() if (cells != 0).any() else np.nan
            scores["worst_5_percent_mbps"] = np.percentile(rate, 5)
            scores["median_user_mbps"] = np.median(rate)
            yield {"run": run, "round_trip_ms": round(1000 * trip, 3)}, scores


# ---------------------------------------------------------------- the questions

QUESTIONS = {
    # Does condition (5) predict the limit for other loads and other processors?
    "boundary": [dict(runs="ADF", trips=TRIPS, cars=k, share=a, speed=s)
                 for s in (0.5, 1.0, 2.0) for k in (24, 32, 48, 64)
                 for a in (0.4, 0.5, 0.6, 0.7, 0.8, 0.9)],
    # Does it depend on the SNR or on one lucky training?
    "snr": [dict(runs="ADEF", trips=SHORT_TRIPS, snr_db=s) for s in (15, 20, 25)],
    "networks": [dict(runs="ADEF", trips=SHORT_TRIPS, network=n) for n in NETWORKS],
    # Do E and F differ when all packets have the same deadline?
    "equal_deadlines": [dict(runs="DEF", workers=w, deadlines=[d])
                        for d in (0.005, 0.010, 0.020) for w in (1, 2, 4)],
    # What if the requests do not arrive at the same time?
    "spread": [dict(runs="AD", trips=SHORT_TRIPS, spread=s)
               for s in (0, 0.001, 0.002, 0.005, 0.010, 0.020)],
    # Who wins and who loses, and can a hybrid protect the quiet cells?
    "fairness": [dict(runs="ABCDEFH", trips=SHORT_TRIPS)],
    "hybrid_load": [dict(runs="ADFH", share=a) for a in c.SHARE_SWEEP],
}


def one_job(job):
    question, options, seed = job
    fixed = {k: options.get(k, v) for k, v in dict(
        cars=c.CARS, share=c.BUSY_SHARE, workers=c.WORKERS, speed=1.0, spread=0.0,
        deadlines=c.DEADLINES, snr_db=c.SNR_DB, network=0).items()}
    fixed["deadlines"] = "/".join(f"{1000 * d:g}" for d in fixed["deadlines"])
    fixed["spread"] *= 1000
    return question, [{**fixed, "seed": seed, **where, **{k: round(float(v), 4) for k, v in s.items()}}
                      for where, s in point(seed, **options)]


def simulate(processes):
    jobs = [(q, options, seed) for q, points in QUESTIONS.items() for options in points for seed in c.SEEDS]
    tables = {q: [] for q in QUESTIONS}
    begin = time.time()
    with ProcessPoolExecutor(processes) as pool:
        for number, (question, rows) in enumerate(pool.map(one_job, jobs), 1):
            tables[question] += rows
            if number % 40 == 0 or number == len(jobs):
                print(f"{number} of {len(jobs)} jobs, {time.time() - begin:.0f} s", flush=True)
    for question, rows in tables.items():
        with open(OUT / f"{question}.csv", "w", newline="") as f:
            out = csv.DictWriter(f, rows[0])
            out.writeheader()
            out.writerows(rows)
    print("ROBUSTNESS COMPLETE")


if __name__ == "__main__":
    if sys.argv[1] == "train":
        train_again(int(sys.argv[2]))
    else:
        simulate(int(sys.argv[2]) if len(sys.argv) > 2 else 2)

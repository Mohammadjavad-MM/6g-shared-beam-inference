"""Module 8. What changes if a worker answers all its waiting requests at once?

simulate.py serves requests one by one. A processor core can also put n requests into one
batch and run the network once. A batch takes longer than one request but much less than n
requests. This module repeats runs A to F with batch times measured on EC2 (ec2_batch.py). The results are in Figures 2(c), 2(d) and Tables 5 and 6.

How batches are formed: all requests arrive at the start of the frame. A dedicated worker
takes its whole cell as one batch. A shared pool deals the requests out to the four workers
like cards, in the order of the queue policy, so the batches are equally large. Everything
in a batch is answered at the same time. The policy (FIFO, EDF, beam-aware) therefore only
decides which batch a request is in, never how early the batch is finished.

Writes results/batching.csv with one row per seed.
"""
import csv

import numpy as np

import config as c
from scheduler import RUNS, answer_times, cars_per_cell, priority
from simulate import Simulator

ROUND_TRIPS = [0.00025 * i for i in range(1, 17)]      # 0.25 to 4 ms


def batch_table():
    """Measured batch times in seconds, for every measured batch size."""
    rows = np.loadtxt(c.RESULTS / "batch_ms.csv", delimiter=",", skiprows=1)
    return {int(n): rows[rows[:, 0] == n, 1] / 1000 for n in np.unique(rows[:, 0])}


def batched_times(run, cells, urgency, tie, table, rng):
    """Delay of every request without the network round trip."""
    frames, users = tie.shape
    if RUNS[run][1]:
        order = np.lexsort((tie, urgency), axis=1)
        worker = np.empty_like(order)
        np.put_along_axis(worker, order, np.arange(users)[None, :] % c.WORKERS, axis=1)
    else:
        worker = np.tile(cells, (frames, 1))
    delay = np.zeros((frames, users))
    for w in range(c.WORKERS):
        mine = worker == w
        size = int(mine[0].sum())               # the same in every frame
        if size:
            delay += mine * rng.choice(table[size], (frames, 1))
    return delay


def points(simulator, table, seed, share, round_trips):
    """Scores of all runs, one by one and batched, for the same users as in simulate.py."""
    rng = np.random.default_rng(1000 + seed)
    shape = (c.FRAMES, c.CARS)
    cells = np.repeat(np.arange(c.CELLS), cars_per_cell(c.CARS, share))
    car = rng.integers(0, len(simulator.cars.x), shape)
    deadline = rng.permuted(np.tile(np.resize(c.DEADLINES, c.CARS), (c.FRAMES, 1)), axis=1)
    service = rng.choice(simulator.service, shape)
    ec2_trip = rng.choice(simulator.network, shape)
    tie = rng.random(shape)
    coherence = simulator.coherence[car]
    for run, (remote, _, policy) in RUNS.items():
        urgency = priority(policy, deadline, coherence)
        for mode in ("one by one", "batched"):
            if mode == "batched":
                waited = batched_times(run, cells, urgency, tie, table, rng)
            else:
                waited = answer_times(run, service, deadline, coherence, tie, cells,
                                      wake_up=simulator.wake_up)
            for trip in round_trips:
                fiber = trip - np.median(simulator.network)
                delay = waited + (fiber + ec2_trip if remote else 0)
                yield mode, run, trip, simulator.cars.score(car, delay, deadline, cells)


def main():
    simulator = Simulator()
    table = batch_table()
    rows = []
    for seed in c.SEEDS:
        for share in c.SHARE_SWEEP:
            default = share == c.BUSY_SHARE
            trips = ROUND_TRIPS if default else [c.ROUND_TRIP]
            for mode, run, trip, scores in points(simulator, table, seed, share, trips):
                rows.append(dict(mode=mode, run=run, busy_share=share,
                                 round_trip_ms=round(1000 * trip, 3), seed=seed,
                                 **{k: round(float(v), 4) for k, v in scores.items()}))
        print("seed", seed, "done", flush=True)
    with open(c.RESULTS / "batching.csv", "w", newline="") as f:
        out = csv.DictWriter(f, rows[0])
        out.writeheader()
        out.writerows(rows)
    print("BATCHING COMPLETE")


if __name__ == "__main__":
    main()

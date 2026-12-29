"""Runs on EC2 instance 1: how long does one worker need for n requests in one batch?

Needs `python ec2_server.py batch` and `python ec2_server.py echo` on instance 2.
Run:  python ec2_batch.py <private address of instance 2>

Writes results/batch_ms.csv with every measured time. The time is the delay seen here
minus the median network round trip, so it contains reading the requests, waking up,
running the network once and sending the beams.
"""
import csv
import sys
from time import perf_counter

import numpy as np

import config as c
from ec2_measure import connect, measure_network, pause
from ec2_server import receive

SIZES = [*range(1, 49), 64]     # every batch size that can occur with 48 users
REPEATS = 200


def main(host):
    inputs = np.load(c.RESULTS / f"test_{c.SNR_DB}dB.npz")["inputs"]
    requests = [pilots.tobytes() for pilots in inputs]
    network = np.median(measure_network(host, requests, 1000))
    rng = np.random.default_rng(8)
    order = rng.permuted(np.repeat(SIZES, REPEATS))         # mixed, so slow drifts cancel out
    rows = []
    with connect(host, "batch") as connection:
        for i, n in enumerate([*order[:200], *order]):      # the first 200 only warm up
            message = bytes([n]) + b"".join(requests[j] for j in rng.integers(0, len(requests), n))
            pause()
            start = perf_counter()
            connection.sendall(message)
            receive(connection, n)
            if i >= 200:
                rows.append([n, round(1000 * (perf_counter() - start - network), 6)])
    with open(c.RESULTS / "batch_ms.csv", "w", newline="") as f:
        out = csv.writer(f)
        out.writerow(["batch", "milliseconds"])
        out.writerows(sorted(rows))
    print("network median", round(1000 * network, 4), "ms")
    print("BATCH COMPLETE")


if __name__ == "__main__":
    main(sys.argv[1])

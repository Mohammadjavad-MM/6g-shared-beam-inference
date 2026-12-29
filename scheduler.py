"""Module 4. Queues and workers: when does each beam arrive? (Sections 2 and 4)

At the start of a frame every car sends one request. This module works out how long
each request waits and is processed. The network round trip is added in simulate.py.

All arrays have the shape (frames, cars). The frames are independent of each other.
"""
import numpy as np

import config as c

# run: (remote workers?, shared pool?, queue policy)      Table 2 of the article
RUNS = {
    "A": (False, False, "fifo"),
    "B": (False, True, "fifo"),
    "C": (True, False, "fifo"),
    "D": (True, True, "fifo"),
    "E": (True, True, "beam-aware"),
    "F": (True, True, "deadline"),
}


def cars_per_cell(cars, busy_share):
    """Cell 1 gets its share. The other cells split the rest as equally as possible."""
    busy = round(busy_share * cars)
    others = c.CELLS - 1
    rest = cars - busy
    return [busy] + [rest // others + (i < rest % others) for i in range(others)]


def priority(policy, deadline, coherence):
    """Queue policies of Table 2. The smallest value is served first."""
    if policy == "deadline":
        return deadline
    if policy == "beam-aware":
        return np.minimum(deadline, coherence)
    return np.zeros_like(deadline)              # fifo: all requests arrive together


def serve_queue(service, order, workers, wake_up=0.0):
    """One queue. The next free worker always takes the next request in the order.

    wake_up is the extra time a worker needs for its first request after a pause.
    """
    frames, requests = service.shape
    row = np.arange(frames)
    free_at = np.full((frames, workers), wake_up)   # when each worker becomes free
    finished = np.zeros_like(service)
    for position in range(requests):
        request = order[:, position]
        worker = free_at.argmin(axis=1)
        done = free_at[row, worker] + service[row, request]
        free_at[row, worker] = done
        finished[row, request] = done
    return finished


def answer_times(run, service, deadline, coherence, tie, cells,
                 workers=c.WORKERS, wake_up=0.0):
    """Waiting time plus service time of every request."""
    _, shared, policy = RUNS[run]
    urgency = priority(policy, deadline, coherence)
    # one group of columns per queue
    queues = [np.arange(len(cells))] if shared else [np.flatnonzero(cells == m) for m in range(c.CELLS)]
    finished = np.zeros_like(service)
    for cars in queues:
        if len(cars) == 0:
            continue
        order = np.lexsort((tie[:, cars], urgency[:, cars]), axis=1)    # ties at random
        finished[:, cars] = serve_queue(service[:, cars], order, workers if shared else 1, wake_up)
    return finished

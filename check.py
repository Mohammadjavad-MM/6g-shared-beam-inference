"""Quick checks that the code matches the article. Run before the EC2 experiment.

Run:  python check.py        (a few seconds, needs no results)
"""
import numpy as np

import config as c
from channel import HALF_POWER, NARROW, coherence_time, gains, steering
from dataset import make_drives
from metrics import GRID, read, remaining_integral
from scheduler import answer_times, cars_per_cell

# Beam 16 points straight ahead, and loses half its power at u_h
assert gains(np.array([0.0]), np.array([5.0]), np.array([0.0])).argmax() == 16
assert np.isclose(abs(NARROW[16].conj() @ steering(HALF_POWER)) ** 2, 0.5)

# Coherence times at 5 m distance, for 5, 15 and 30 m/s
times = 1000 * coherence_time(np.zeros(3), np.full(3, 5.0), np.array([5.0, 15.0, 30.0]))
assert np.allclose(times, [27.7, 9.2, 4.6], atol=0.05)

# No drive is in two splits, and each has the stated size
x, d, v, r, splits = make_drives()
assert [len(s) for s in splits] == [210, 45, 45] and len(set(np.concatenate(splits))) == 300

# Integrals: the integral of 1 from t to the end of the frame is T_f - t
table = remaining_integral(np.ones((1, len(GRID))))
assert np.isclose(read(table, np.array([0]), np.array([0.0033]))[0], c.FRAME - 0.0033)

# Average delays match the formulas of Section 3 when inference always takes s
s, cars = 0.0004, 48
cells = np.repeat(np.arange(4), cars_per_cell(cars, 0.70))
sizes = np.bincount(cells)
service = np.full((3, cars), s)
tie = np.random.default_rng(1).random(service.shape)
deadline = np.full(service.shape, 0.02)
dedicated = answer_times("A", service, deadline, deadline, tie, cells).mean()
pooled = answer_times("B", service, deadline, deadline, tie, cells).mean()
assert np.isclose(dedicated, s / 2 * ((sizes ** 2).sum() / cars + 1))
assert np.isclose(pooled, s / 2 * (cars / 4 + 1))

# Deadline order: with one worker, the request due first is answered first
two = answer_times("F", np.full((1, 2), s), np.array([[0.02, 0.005]]), np.ones((1, 2)),
                   np.zeros((1, 2)), np.array([0, 0]), workers=1)
assert two[0, 1] < two[0, 0]
# Beam-aware order: the car whose beam expires first goes first
two = answer_times("E", np.full((1, 2), s), np.array([[0.005, 0.02]]), np.array([[1.0, 0.002]]),
                   np.zeros((1, 2)), np.array([0, 0]), workers=1)
assert two[0, 1] < two[0, 0]
print("ALL CHECKS PASSED")

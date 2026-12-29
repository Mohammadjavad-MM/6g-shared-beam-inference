"""Module 5. From beam delay to throughput, beam loss and missed deadlines (Section 3)."""
import numpy as np

import config as c
from channel import NARROW, WIDE, gains
from dataset import make_drives, seed_name

GRID = np.linspace(0, c.FRAME, 41)              # one frame in steps of 0.5 ms


def remaining_integral(values):
    """Integral from each grid time to the end of the frame (trapezoid rule)."""
    pieces = (values[:, 1:] + values[:, :-1]) / 2 * GRID[1]
    total = np.zeros_like(values)
    total[:, :-1] = pieces[:, ::-1].cumsum(axis=1)[:, ::-1]
    return total


def read(table, car, delay):
    """Value of a remaining_integral table for each car, between grid times."""
    place = np.clip(delay / GRID[1], 0, len(GRID) - 1 - 1e-9)
    left = place.astype(int)
    weight = place - left
    return table[car, left] * (1 - weight) + table[car, left + 1] * weight


class TestCars:
    """All positions of the test drives, with the rate and energy they can still receive."""

    def __init__(self, snr_db=c.SNR_DB, training_seed=42):
        x, d, v, r, (_, _, test) = make_drives()
        self.x, self.d, self.v, self.r = (a[test].ravel() for a in (x, d, v, r))
        saved = np.load(c.RESULTS / f"test_{snr_db}dB{seed_name(training_seed)}.npz")
        rows = np.arange(len(self.x))
        chosen, ideal, wide = (np.zeros((len(rows), len(GRID))) for _ in range(3))
        for i, t in enumerate(GRID):
            position = self.x + self.v * t
            narrow = gains(position, self.d, self.r, NARROW)
            chosen[:, i] = narrow[rows, saved["beam"]]
            ideal[:, i] = narrow.max(axis=1)
            wide[:, i] = gains(position, self.d, self.r, WIDE)[rows, saved["wide"]]
        snr = 10 ** (snr_db / 10)
        self.rate = remaining_integral(np.log2(1 + snr * chosen))
        self.wide_rate = remaining_integral(np.log2(1 + snr * wide))
        self.energy = remaining_integral(chosen)
        self.ideal_energy = remaining_integral(ideal)[:, 0]

    def score(self, car, delay, deadline, cells):
        """All metrics of one simulation point. Inputs have the shape (frames, cars)."""
        on_time = delay <= deadline
        to_mbps = c.BANDWIDTH / c.FRAME / 1e6
        data = np.where(on_time, read(self.rate, car, delay), 0)                    # equation (3)
        energy = np.where(on_time, read(self.energy, car, delay), 0)
        # Fallback: the strongest wide beam carries data until the narrow beam arrives
        whole_frame = self.wide_rate[car, 0]
        fallback = np.where(on_time, whole_frame - read(self.wide_rate, car, delay)
                            + read(self.rate, car, delay), whole_frame)
        return {
            "throughput_mbps": data.mean() * to_mbps,
            "busiest_cell_mbps": data[:, cells == 0].mean() * to_mbps,
            "beam_loss_db": -10 * np.log10(energy.sum() / self.ideal_energy[car].sum()),
            "missed_percent": 100 * (1 - on_time.mean()),
            "mean_delay_ms": 1000 * delay.mean(),
            "fallback_mbps": fallback.mean() * to_mbps,
        }

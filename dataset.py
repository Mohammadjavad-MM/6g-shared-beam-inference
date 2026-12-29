"""Module 2. Drives, noisy pilots and the correct beam (Sections 2 and 4)."""
import numpy as np
import config as c
from channel import NARROW, WIDE, channel, gains


def seed_name(training_seed):
    """File name ending. The main network (seed 42) has none."""
    return "" if training_seed == 42 else f"_seed{training_seed}"


def make_drives(seed=2027):
    """300 drives with 200 positions each. Returns x, d, v, r and the three splits.

    x, d, v and r all have the shape (drives, positions).
    """
    rng = np.random.default_rng(seed)
    d = rng.uniform(*c.DISTANCE, c.DRIVES)
    v = np.tile(c.SPEEDS, c.DRIVES // len(c.SPEEDS))
    rng.shuffle(v)
    has_reflection = rng.permutation(c.DRIVES) < c.DRIVES // 2
    phase = np.exp(2j * np.pi * rng.random(c.DRIVES))
    r = np.where(has_reflection, c.REFLECTION * phase, 0)

    x = np.tile(c.ROAD_START + c.STEP * np.arange(c.POSITIONS), (c.DRIVES, 1))
    d, v, r = (np.tile(a[:, None], c.POSITIONS) for a in (d, v, r))

    order = rng.permutation(c.DRIVES)          # whole drives, so no drive is in two sets
    return x, d, v, r, (order[:210], order[210:255], order[255:])


def measure(x, d, r, snr_db, rng, beams):
    """Received pilot power on each beam, with noise."""
    signal = 10 ** (snr_db / 20) * (channel(x, d, r).conj() @ beams.T)
    noise = rng.standard_normal(signal.shape) + 1j * rng.standard_normal(signal.shape)
    return np.abs(signal + noise / np.sqrt(2)) ** 2


def pilot_history(x, d, v, r, snr_db, rng):
    """The last 8 wide-beam measurements, oldest first. Shape (..., 8 times, 8 beams)."""
    ages = c.PILOT_PERIOD * np.arange(c.HISTORY - 1, -1, -1)
    return np.stack([measure(x - v * age, d, r, snr_db, rng, WIDE) for age in ages], axis=-2)


def network_input(powers):
    """Powers in dB divided by 10, as 32-bit numbers (8 x 8 x 4 = 256 bytes)."""
    return np.log10(np.maximum(powers, 1e-8)).astype("float32")


def average_rate(x, d, v, r, snr_db, points=9):
    """Mean rate (bit/s/Hz) of all 32 beams over the next frame. Its maximum is the training label."""
    snr = 10 ** (snr_db / 10)
    times = np.linspace(0, c.FRAME, points)
    return sum(np.log2(1 + snr * gains(x + v * t, d, r)) for t in times) / points

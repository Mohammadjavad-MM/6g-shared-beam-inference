"""Module 1. Road, antenna and beams (Section 2).

A car is described by four numbers:
    x  position along the road      d  distance from base station to road
    v  speed                        r  reflected path (complex, 0 if none)
All functions accept arrays of cars.
"""
import numpy as np
import config as c

ELEMENTS = np.arange(c.ANTENNAS)
HALF_POWER = 0.02769583         # u_h: a beam loses half its power after this change of u


def direction(x, d):
    """u = x / sqrt(x^2 + d^2). It is 0 when the car is right in front."""
    return x / np.hypot(x, d)


def steering(u):
    """Array response a(u): the signal phase at each antenna."""
    u = np.asarray(u)[..., None]
    return np.exp(1j * np.pi * u * ELEMENTS) / np.sqrt(c.ANTENNAS)


def channel(x, d, r):
    """Direct path plus reflected path, scaled to unit power."""
    u = direction(x, d)
    h = steering(u) + r[..., None] * steering(-u)
    return h / np.linalg.norm(h, axis=-1, keepdims=True)


# 32 narrow data beams
NARROW = steering(np.arange(c.NARROW_BEAMS) / 16 - 1)

# 8 wide pilot beams. Each uses only the 8 center antennas.
WIDE = np.zeros((c.WIDE_BEAMS, c.ANTENNAS), complex)
for p in range(c.WIDE_BEAMS):
    center = (2 * p + 1) / 8 - 1
    WIDE[p, 12:20] = np.exp(1j * np.pi * center * np.arange(8)) / np.sqrt(8)


def gains(x, d, r, beams=NARROW):
    """Equation (1): gain of every beam for every car, between 0 and 1."""
    return np.abs(channel(x, d, r).conj() @ beams.T) ** 2


def coherence_time(x, d, v):
    """Beam coherence time T_B: time until a beam aimed at the car loses half its power."""
    u = direction(x, d) + HALF_POWER
    reachable = u < 1
    u = np.where(reachable, u, 0)
    position = d * u / np.sqrt(1 - u ** 2)
    return np.where(reachable, (position - x) / v, np.inf)

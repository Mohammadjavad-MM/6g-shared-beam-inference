"""Every number the simulation uses, in one place (Table 3 of the article).

Units: seconds, meters, hertz.
"""
from pathlib import Path

# Folders (created next to the code)
HERE = Path(__file__).resolve().parent
RESULTS = HERE / "results"
RESULTS.mkdir(exist_ok=True)

# Radio
ANTENNAS = 32                   # N
NARROW_BEAMS = 32               # beams that carry data
WIDE_BEAMS = 8                  # beams that carry pilots
BANDWIDTH = 100e6               # B
SNR_LEVELS_DB = [5, 15, 20, 25]
SNR_DB = 20                     # default

# Road
SPEEDS = [5.0, 15.0, 30.0]      # m/s, equally often
DISTANCE = (5.0, 15.0)          # d, drawn uniformly
ROAD_START = -15.0              # first position x
STEP = 0.15                     # distance between two positions
POSITIONS = 200                 # positions per drive
DRIVES = 300                    # 210 training, 45 validation, 45 test
REFLECTION = 0.5                # amplitude of the second path, in half of the drives

# Time
FRAME = 0.020                   # T_f
PILOT_PERIOD = 0.005            # time between two pilot measurements
HISTORY = 8                     # pilot measurements given to the network
DEADLINES = [0.005, 0.010, 0.020]

# Network load and workers
CELLS = 4                       # M
CARS = 48                       # K, default
BUSY_SHARE = 0.70               # share of all cars in cell 1, default
WORKERS = 4                     # W, default
ROUND_TRIP = 0.001              # delta, default

# Sweeps shown in the figures
CARS_SWEEP = [8, 16, 24, 32, 40, 48, 56, 64]
SHARE_SWEEP = [0.25, 0.30, 0.40, 0.50, 0.60, 0.70, 0.80, 0.90, 1.00]
ROUND_TRIP_SWEEP = [0.0005 * i for i in range(1, 13)]      # 0.5 to 6 ms
WORKERS_SWEEP = [1, 2, 3, 4]

# Repetition
FRAMES = 2000                   # frames per point and seed
SEEDS = range(10)

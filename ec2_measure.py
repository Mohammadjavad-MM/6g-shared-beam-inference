"""Runs on EC2 instance 1: the measurements of Section 4,
"Measurement and simulation on EC2".

Run:  python ec2_measure.py <private address of instance 2>

1. inference alone    10,000 predictions in a loop on this machine (for reference)
2. network            10,000 round trips to instance 2 (256 bytes out, 1 byte back)
3. service time       1,000 bursts of 11 requests to one worker on instance 2.
                      The time between two answers is the time a request occupies the worker:
                      reading it, running the network and sending the beam.
                      The first answer also shows the extra wake-up time after a pause.
4. simulator check    new bursts of other sizes, against the simulated delay

Between bursts there is a pause of one frame, as in the simulated system.
"""
import csv
import json
import socket
import sys
from time import perf_counter

import numpy as np
import torch

import config as c
from ec2_server import PORTS, receive
from network import load
from scheduler import serve_queue

SAMPLES = 10_000
WARM_UP = 500
SERVICE_BURST = 11              # 1 first answer + 10 following answers
CHECK_BURSTS = [1, 2, 4, 8, 16, 32]
CHECK_REPEATS = 300


def save(name, seconds):
    np.savetxt(c.RESULTS / name, np.array(seconds) * 1000, header="milliseconds",
               comments="", fmt="%.6f")


def summary(seconds):
    ms = np.array(seconds) * 1000
    return {"count": len(ms), "mean_ms": round(ms.mean(), 4), "median_ms": round(np.median(ms), 4),
            "p99_ms": round(np.percentile(ms, 99), 4), "max_ms": round(ms.max(), 4)}


def connect(host, mode):
    connection = socket.create_connection((host, PORTS[mode]))
    connection.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
    return connection


def pause():
    """Wait one frame without letting the processor sleep."""
    end = perf_counter() + c.FRAME
    while perf_counter() < end:
        pass


def send_burst(connection, requests, rng, size):
    """Send requests at the same time. Returns the delay of every answer."""
    burst = b"".join(requests[i] for i in rng.integers(0, len(requests), size))
    delays = np.zeros(size)
    pause()
    start = perf_counter()
    connection.sendall(burst)
    for j in range(size):
        receive(connection, 1)
        delays[j] = perf_counter() - start
    return delays


def measure_inference(requests):
    """Only the neural network: bytes in, beam index out."""
    model = load(c.SNR_DB)
    times = []
    with torch.inference_mode():
        for i in range(WARM_UP + SAMPLES):
            request = requests[i % len(requests)]
            start = perf_counter()
            pilots = torch.from_numpy(np.frombuffer(request, "float32").copy()).reshape(1, 8, 8)
            bytes([int(model(pilots).argmax())])
            times.append(perf_counter() - start)
    return times[WARM_UP:]


def measure_network(host, requests, samples=SAMPLES):
    rng = np.random.default_rng(5)
    with connect(host, "echo") as connection:
        return [send_burst(connection, requests, rng, 1)[0] for _ in range(samples)]


def measure_service(host, requests, network):
    """Returns the service times and the wake-up time of a worker after a pause."""
    rng = np.random.default_rng(6)
    with connect(host, "beam") as connection:
        bursts = np.array([send_burst(connection, requests, rng, SERVICE_BURST)
                           for _ in range(SAMPLES // (SERVICE_BURST - 1))])
    service = np.diff(bursts, axis=1).ravel()
    wake_up = np.median(bursts[:, 0]) - np.median(network) - np.median(service)
    return service, max(0.0, wake_up)


def check_simulator(host, requests, service, wake_up, network):
    """Compare real bursts with one queue and one worker in the simulator."""
    rng = np.random.default_rng(7)
    rows = []
    with connect(host, "beam") as connection:
        for n in CHECK_BURSTS:
            measured = np.array([send_burst(connection, requests, rng, n)
                                 for _ in range(CHECK_REPEATS)])
            draws = rng.choice(service, (c.FRAMES, n))
            in_order = np.tile(np.arange(n), (c.FRAMES, 1))
            simulated = serve_queue(draws, in_order, 1, wake_up) + rng.choice(network, (c.FRAMES, 1))
            rows.append([n, *(round(1000 * float(f(a)), 4) for a in (measured, simulated)
                              for f in (np.mean, np.median, lambda a: np.percentile(a, 99)))])
    with open(c.RESULTS / "simulator_check.csv", "w", newline="") as f:
        out = csv.writer(f)
        out.writerow(["burst", "measured_mean_ms", "measured_median_ms", "measured_p99_ms",
                      "simulated_mean_ms", "simulated_median_ms", "simulated_p99_ms"])
        out.writerows(rows)
    return rows


if __name__ == "__main__":
    host = sys.argv[1]
    inputs = np.load(c.RESULTS / f"test_{c.SNR_DB}dB.npz")["inputs"]
    requests = [pilots.tobytes() for pilots in inputs]

    inference = measure_inference(requests)
    save("inference_ms.csv", inference)
    network = measure_network(host, requests)
    save("network_ms.csv", network)
    service, wake_up = measure_service(host, requests, network)
    save("service_ms.csv", service)
    save("wake_up_ms.csv", [wake_up])
    report = {"inference_alone": summary(inference), "service": summary(service),
              "network": summary(network), "wake_up_ms": round(wake_up * 1000, 4)}
    (c.RESULTS / "measured.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2), flush=True)
    for row in check_simulator(host, requests, service, wake_up, network):
        print("burst", row)
    print("MEASUREMENTS COMPLETE")

"""Runs on EC2 instance 2: one worker that answers beam requests.

Run:  python ec2_server.py echo        replies at once (measures only the network)
      python ec2_server.py beam        runs the neural network for each request
      python ec2_server.py batch       runs it once for all requests that arrive together

A request is 256 bytes (8 x 8 pilot powers). The reply is 1 byte (the beam index).
In batch mode, one extra byte in front says how many requests follow.
"""
import socket
import sys
from time import perf_counter

import numpy as np

import config as c

PORTS = {"echo": 5001, "beam": 5002, "batch": 5002}      # beam or batch, not both
REQUEST_BYTES = 256


def receive(connection, size):
    """Wait for exactly this many bytes. The processor keeps checking (busy polling)
    instead of sleeping, as real-time base station software does. Sleeping would add
    a wake-up delay to every burst."""
    data = b""
    while len(data) < size:
        try:
            part = connection.recv(size - len(data), socket.MSG_DONTWAIT)
        except BlockingIOError:
            continue
        if not part:
            return None
        data += part
    return data


def main(mode):
    if mode != "echo":
        import torch
        from network import load
        model = load(c.SNR_DB)

        def answer(request):
            pilots = torch.from_numpy(np.frombuffer(request, "float32").copy()).reshape(-1, 8, 8)
            with torch.inference_mode():
                return bytes(model(pilots).argmax(1).tolist())

        for _ in range(500):                    # warm up
            answer(bytes(REQUEST_BYTES))
    else:
        def answer(request):
            return b"\0"

    with socket.create_server(("0.0.0.0", PORTS[mode])) as server:
        print(mode, "server ready", flush=True)
        while True:
            connection, _ = server.accept()
            connection.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            log = []                            # when each request was started and answered
            size = 1
            with connection:
                while True:
                    if mode == "batch":
                        size = (receive(connection, 1) or b"\0")[0]
                    request = receive(connection, size * REQUEST_BYTES)
                    if not request:             # the other side has finished
                        break
                    start = perf_counter()
                    connection.sendall(answer(request))
                    log.append((start, perf_counter()))
            np.savetxt(c.RESULTS / f"server_log_{mode}.csv", np.array(log).reshape(-1, 2) * 1000,
                       header="start_ms,answered_ms", comments="", delimiter=",", fmt="%.5f")


if __name__ == "__main__":
    main(sys.argv[1])

"""Module 3. The neural network that selects a beam (Section 4, Table 1).

Run:  python network.py 20           trains and tests at 20 dB
      python network.py 20 43        the same from other random starting weights
"""
import csv
import sys

import numpy as np
import torch
from torch import nn

import config as c
from dataset import (NARROW, average_rate, make_drives, measure, network_input,
                     pilot_history, seed_name)

torch.set_num_threads(1)            # one worker = one processor core


class BeamNetwork(nn.Module):
    """Two GRU layers read the pilots over time. Two linear layers score the 32 beams."""

    def __init__(self):
        super().__init__()
        self.gru = nn.GRU(input_size=8, hidden_size=128, num_layers=2, batch_first=True)
        self.head = nn.Sequential(nn.Linear(128, 64), nn.ReLU(), nn.Linear(64, 32))

    def forward(self, pilots):
        states, _ = self.gru(pilots)
        return self.head(states[:, -1])         # keep the last time step


def load(snr_db):
    model = BeamNetwork()
    model.load_state_dict(torch.load(c.RESULTS / f"model_{snr_db}dB.pt", weights_only=True))
    return model.eval()


@torch.no_grad()
def select_beams(model, inputs):
    """Beam index for inputs of shape (drives, positions, 8, 8)."""
    parts = inputs.reshape(-1, 8, 8).split(4096)
    return torch.cat([model(p).argmax(1) for p in parts]).numpy().reshape(inputs.shape[:2])


def rate_share(beams, rates):
    """Rate of the chosen beams divided by the rate of the best beams."""
    return np.take_along_axis(rates, beams[..., None], -1).mean() / rates.max(-1).mean()


def train(snr_db, training_seed=42, epochs=15, batch=256):
    ending = f"{snr_db}dB{seed_name(training_seed)}"
    x, d, v, r, (training, validation, test) = make_drives()
    rng = np.random.default_rng(1502)
    powers = pilot_history(x, d, v, r, snr_db, rng)
    inputs = torch.from_numpy(network_input(powers))
    rates = average_rate(x, d, v, r, snr_db)
    labels = torch.from_numpy(rates.argmax(-1))

    torch.manual_seed(training_seed)
    model = BeamNetwork()
    train_x, train_y = inputs[training].reshape(-1, 8, 8), labels[training].reshape(-1)
    steps = epochs * -(-len(train_x) // batch)
    optimizer = torch.optim.Adam(model.parameters())
    schedule = torch.optim.lr_scheduler.OneCycleLR(optimizer, max_lr=0.004, total_steps=steps)

    best_score, best_weights = 0, None
    for epoch in range(epochs):
        for rows in torch.randperm(len(train_x)).split(batch):
            optimizer.zero_grad()
            nn.functional.cross_entropy(model(train_x[rows]), train_y[rows]).backward()
            optimizer.step()
            schedule.step()
        score = rate_share(select_beams(model, inputs[validation]), rates[validation])
        print(f"{snr_db} dB, epoch {epoch + 1}: validation rate {score:.4f} of ideal", flush=True)
        if score > best_score:                  # keep the best epoch
            best_score = score
            best_weights = {k: w.clone() for k, w in model.state_dict().items()}
    model.load_state_dict(best_weights)
    torch.save(best_weights, c.RESULTS / f"model_{ending}.pt")

    # Test on drives the network has never seen, against two methods without AI
    network_beam = select_beams(model, inputs[test])
    strongest_wide = powers[test].mean(-2).argmax(-1)
    sweep = measure(x[test], d[test], r[test], snr_db, rng, NARROW).argmax(-1)
    table = {
        "center of strongest wide beam": strongest_wide * 4 + 2,
        "neural network": network_beam,
        "full sweep": sweep,
    }
    with open(c.RESULTS / f"table4_{ending}.csv", "w", newline="") as f:
        out = csv.writer(f)
        out.writerow(["snr_db", "method", "rate_percent_of_ideal"])
        for method, beams in table.items():
            out.writerow([snr_db, method, round(100 * rate_share(beams, rates[test]), 2)])

    # What the simulator and the EC2 measurement need
    np.savez(c.RESULTS / f"test_{ending}.npz", beam=network_beam.ravel(),
             wide=strongest_wide.ravel(), inputs=inputs[test].reshape(-1, 8, 8).numpy())


if __name__ == "__main__":
    train(*(int(a) for a in sys.argv[1:]))

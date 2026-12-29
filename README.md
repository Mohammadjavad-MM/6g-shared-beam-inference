# When should 6G base stations share AI inference?

Scripts and results for the article *When should 6G base stations share AI inference? Finding the
break-even with Amazon EC2 measurements* by Mohammadjavad Mirzazadeh, École de technologie
supérieure, Montréal.

A base station can use a neural network to choose the beam for a moving user. The network can run
on a processor at each base station (**local selection**) or on a remote pool that serves several
base stations (**shared selection**). The scripts measure processing and network times on two
Amazon EC2 instances, then simulate four cells with those times.

## Main results

48 users, 70% of them in one cell, 1 ms network round trip, throughput per user:

| | A: local | D: shared | Sharing helps up to a round trip of |
|---|---|---|---|
| One request at a time | 391.3 Mbit/s | **445.2 Mbit/s** | 2.3 ms (3.0 ms with deadline order, F) |
| All waiting requests in one batch | **485.3 Mbit/s** | 466.5 Mbit/s | 0.29 ms |

![Local against shared selection](results/figure_2.png)

## The files, in reading order

In the code, a user is called a *car*, as in Figure 1 of the article. Comments inside the scripts
still use the section and table numbers of an earlier version. The last column below gives the
place in the published article.

| File | What it does | Article |
|---|---|---|
| `config.py` | Every setting of the simulation | Table 5 |
| `channel.py` | Road, antenna, beams, beam coherence time | "The simulated radio" |
| `dataset.py` | User trajectories, noisy pilots, best beam | "The simulated radio", "The neural network" |
| `network.py` | The neural network: training and test | Tables 4, 6 |
| `scheduler.py` | Queues and workers for runs A to F | Table 1 |
| `metrics.py` | Throughput, beam loss, missed deadlines | "What I compared" |
| `simulate.py` | Runs A to F, one request at a time | "Results", Table 7 |
| `batching.py` | The same runs with batches | "Results", Tables 7, 8 |
| `robustness.py` | Hybrid design, spread requests, other SNRs, five new trainings | Figure 3, Table 9 |
| `summarize.py` | Averages over the random seeds | Tables 7, 8, 9 |
| `plots.py` | Result figures | Figures 2, 3 |
| `ec2_server.py`, `ec2_measure.py`, `ec2_batch.py` | Real service, network and batch times on EC2 | "What I measured", Table 3 |
| `check.py` | Checks the code against formulas and numbers in the article | |
| `aws/` | Scripts that start, prepare and delete the two instances | "The EC2 setup", Table 2 |

## Redraw the figures from the recorded results

No AWS account is needed. Python 3.12 or newer:

```
pip install -r requirements.txt
python check.py
python summarize.py
python plots.py
```

`python simulate.py` and `python batching.py` repeat the simulations with the recorded EC2 times
(a few minutes). They overwrite the CSV files in `results/`.

## Repeat the experiment on AWS

This starts two `m7i-flex.large` instances in Ohio (us-east-2) and **uses credit or costs money**.
`launch.ps1` stops if the account is not on the AWS Free plan. The instances delete themselves
after 3 hours.

1. Windows PowerShell: `aws\launch.ps1 -Profile <your AWS CLI profile>`. It prints the addresses.
2. Copy the files to `~/code` on both instances with `scp` (user `ubuntu`, key `~/.ssh/beam-sim`),
   then run `bash aws/setup.sh` on both. The next steps use `~/venv/bin/python`.
3. Instance 1: `bash aws/train.sh`. Copy `results/model_20dB.pt` to instance 2.
4. Instance 2: `python ec2_server.py echo` and `python ec2_server.py beam`, both running.
   Instance 1: `python ec2_measure.py <private address of instance 2>`
5. Instance 2: stop the beam server and start `python ec2_server.py batch`.
   Instance 1: `python ec2_batch.py <private address of instance 2>`
6. Instance 1: `python simulate.py`, `python batching.py`, `python robustness.py train 1` (to 5),
   `python robustness.py simulate 2`, `python summarize.py`, `python plots.py`
7. Copy `results/` back, then run `aws\cleanup.ps1 -Profile <your AWS CLI profile>`.

## How the times are measured

- **Service time:** 1,000 bursts of 11 requests to one worker. The time between two answers is the
  time one request occupies the worker, 10,000 values in total (mean 0.255 ms).
- **Round trip:** 10,000 single requests of 256 bytes with a 1-byte answer, one per 20 ms
  (median 0.140 ms).
- **Batches:** 1 to 48 and 64 requests in one message, 200 times each, in mixed order. The recorded
  time is the delay minus the median round trip.
- **Check:** new bursts of 1 to 32 requests. The simulated mean delay is within 2.7% of the
  measured one (`results/simulator_check.csv`).

Known open point: a batch of one request took 0.44 ms, but a single request about 0.31 ms. I could
not explain the difference.

`results/` holds every recorded time and the simulation output. The trained weights are not
included. `network.py` trains them again.

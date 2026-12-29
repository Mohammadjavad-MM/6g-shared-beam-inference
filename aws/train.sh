#!/bin/bash
# Instance 1: trains one network per SNR, two at a time.
set -euo pipefail
cd ~/code
printf '20\n5\n15\n25\n' | xargs -P 2 -I{} ~/venv/bin/python network.py {}
echo TRAINING COMPLETE

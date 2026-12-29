#!/bin/bash
# Runs on both machines: installs Python packages, then checks the code.
set -euo pipefail
cd ~/code
python3 -m venv ~/venv
~/venv/bin/pip install -q --index-url https://download.pytorch.org/whl/cpu torch==2.16.0
~/venv/bin/pip install -q numpy==2.5.5 matplotlib==3.11.2
~/venv/bin/python check.py
mkdir -p results
{ uname -a; lscpu; ~/venv/bin/pip freeze; } > "results/environment_$(hostname).txt"

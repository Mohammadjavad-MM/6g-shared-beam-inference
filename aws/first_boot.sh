#!/bin/bash
# Runs once when a machine starts.
# Safety: the machine turns itself off after 3 hours. launch.ps1 sets "terminate on
# shutdown", so the machine and its disk are then deleted even if the PC is offline.
shutdown -h +180
echo "__PUBLIC_KEY__" >> /home/ubuntu/.ssh/authorized_keys
apt-get update -q
apt-get install -y -q python3-venv
touch /home/ubuntu/ready

#!/usr/bin/env python3
"""The train-runs app: runs train-probe's program, asking for its view."""

import os
import sys

here = os.path.dirname(os.path.abspath(__file__))
# Installed, train-probe is beside this app as probablyrobot.train-probe; in the source, as train-probe.
for name in ("probablyrobot.train-probe", "train-probe"):
    program = os.path.join(here, "..", name, "probe.py")
    if os.path.exists(program):
        os.execv(sys.executable, [sys.executable, program, "app", "runs"])
sys.exit("train-probe (probablyrobot.train-probe) is not installed beside this app")

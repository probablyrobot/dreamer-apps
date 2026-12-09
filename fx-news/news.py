#!/usr/bin/env python3
"""The news page of the FX app: runs that app's program, asking for news."""

import os
import sys

here = os.path.dirname(os.path.abspath(__file__))
# Installed, the FX app is beside this one as probablyrobot.fx; in the source, as fx.
for name in ("probablyrobot.fx", "fx"):
    program = os.path.join(here, "..", name, "fx.py")
    if os.path.exists(program):
        os.execv(sys.executable, [sys.executable, program, "news"])
sys.exit("the FX app (probablyrobot.fx) is not installed beside this one")

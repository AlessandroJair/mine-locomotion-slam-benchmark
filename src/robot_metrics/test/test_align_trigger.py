#!/usr/bin/env python3
"""The alignment turn triggers on heading relative to the ROUTE, not the goal."""
import math
import os
import sys

SCRIPTS = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'scripts')
sys.path.insert(0, SCRIPTS)
from trajectory_follower import off_heading  # noqa

PTS = [(18.3, -26.0 + 0.25 * k) for k in range(40)]
TH = 0.8
NORTH = math.pi / 2


def main():
    assert not off_heading(NORTH + math.radians(6), PTS, 10, TH)
    assert off_heading(0.0, PTS, 10, TH)
    assert off_heading(NORTH + TH + 0.01, PTS, 10, TH)
    assert not off_heading(NORTH - TH + 0.01, PTS, 10, TH)
    assert off_heading(-NORTH, PTS, 10, TH)
    assert not off_heading(NORTH, PTS, len(PTS) - 1, TH)
    assert not off_heading(0.0, [(0.0, 0.0), (0.0, 0.0)], 0, TH)
    print('test_align_trigger: OK')
    return 0


if __name__ == '__main__':
    sys.exit(main())

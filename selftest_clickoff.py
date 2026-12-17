"""Checks for the click-off spot (the click that closes a tower's panel). Run: python selftest_clickoff.py"""
import os, sys
import numpy as np
ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)
from btd6ai import game_io as G

PASSED = FAILED = 0


def check(name, ok, extra=""):
    global PASSED, FAILED
    if ok:
        PASSED += 1
        print("  ok    " + name)
    else:
        FAILED += 1
        print("  FAIL  " + name + ("  " + extra if extra else ""))


def clear(p, slots, cells):
    a = np.array([p], float)
    return float(min(G._clearance(a, np.array(slots, float).reshape(-1, 2))[0], G._clearance(a, cells)[0]))


def main():
    real = G.placeable_cells
    try:
        # a field where a tower can stand everywhere except one hole: the pick must be inside the hole, well clear of the rest
        cells = np.array([(x, y) for x in range(0, 1921, 10) for y in range(0, 1081, 10)
                          if not (800 <= x <= 1000 and 500 <= y <= 700)], float)
        G.placeable_cells = lambda cfg: cells
        cfg = {"slots": [[100, 100], [1000, 80]], "safe_click": [1000, 80], "pops": {}}
        pts = G.compute_safe_points(cfg)
        check("the pick lands in the only empty ground", 800 <= pts[0][0] <= 1000 and 500 <= pts[0][1] <= 700, str(pts))
        check("a recorded safe_click on a tower spot is not used", (1000, 80) not in pts, str(pts))
        check("the pick is well clear of every placeable cell", clear(pts[0], cfg["slots"], cells) >= G.CLICKOFF_CLEARANCE)
        # a recorded safe_click that IS clear stays first
        cfg2 = {"slots": [[100, 100]], "safe_click": [900, 600], "pops": {}}
        check("a clear safe_click stays first", G.compute_safe_points(cfg2)[0] == (900, 600))
        # the picks stay in the middle band, off its edges
        check("the picks stay inside the usable band", all(540 <= x <= 1155 and 190 <= y <= 930 for x, y in pts))
        # no map data at all: slots alone still work (the old behaviour)
        G.placeable_cells = lambda cfg: None
        p3 = G.compute_safe_points({"slots": [[700, 500]], "pops": {}})
        check("with only slots the pick keeps away from them", float(np.hypot(p3[0][0] - 700, p3[0][1] - 500)) > 200, str(p3))
    finally:
        G.placeable_cells = real
    print("\n%d passed, %d failed" % (PASSED, FAILED))
    return 1 if FAILED else 0


if __name__ == "__main__":
    sys.exit(main())

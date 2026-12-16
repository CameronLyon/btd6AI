#!/usr/bin/env python
"""Morning-after summary:  python report.py [run_name]   (default: the run_name in config.json)"""
import csv
import json
import os
import sys

from btd6ai.config import load_config


def main():
    name = sys.argv[1] if len(sys.argv) > 1 else load_config("config.json")["run_name"]
    d = os.path.join("runs", name)
    if not os.path.isdir(d):
        d = os.path.join("runs", name + "_sim")
    path = os.path.join(d, "episodes.csv")
    if not os.path.exists(path):
        print("no episodes.csv in", d)
        return 1
    rows = list(csv.DictReader(open(path, encoding="utf-8")))
    r = [int(float(x["rounds_done"])) for x in rows]
    print(f"{d}: {len(r)} episodes | best round {max(r)} | wins {sum(x['status'] == 'victory' for x in rows)}")
    print("\n episodes      avg rounds   best")
    for i in range(0, len(r), 10):
        chunk = r[i:i + 10]
        print(f" {i + 1:4d}-{i + len(chunk):<4d}     {sum(chunk) / len(chunk):7.1f}     {max(chunk):3d}")
    print("\nlast 5 builds:")
    for x in rows[-5:]:
        print(f"  ep {x['episode']:>4}  round {x['rounds_done']:>3}  {x['towers']}")
    kp = os.path.join(d, "knowledge.json")
    if os.path.exists(kp):
        k = json.load(open(kp, encoding="utf-8"))
        print("\nmeasured tower prices:", k.get("place_cost"))
        if k.get("disabled"):
            print("DISABLED towers (fix the hotkey, then remove from knowledge.json):", k["disabled"])
        bad = {kk: v for kk, v in k.get("slot_fail", {}).items() if v >= 2}
        if bad:
            print("spots the bot learned don't work:", sorted(bad))
    return 0


if __name__ == "__main__":
    sys.exit(main())

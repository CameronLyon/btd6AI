#!/usr/bin/env python
"""Check that the bot sees and controls the game correctly BEFORE you leave it running overnight.

    python diagnose.py            # live readout: screen state, anchor scores, money/lives/round (Ctrl+C to quit)
    python diagnose.py --slots    # hovers the mouse over every tower spot so you can see they're sane
    python diagnose.py --hotkeys  # presses each tower hotkey so you can see which tower sticks to the cursor
    python diagnose.py --buy      # buys ONE tower on spot #1 and reports the money change (full end-to-end test)
    python diagnose.py --pops     # reads the pop counter of the tower whose info panel is currently open

Debug crops (what the OCR actually sees) are written to ./debug/ - look at them if the numbers are wrong.
"""
import argparse
import sys
import time

from btd6ai import winutil
from btd6ai.config import load_config
from btd6ai.game_io import Game


def countdown(n=5):
    for i in range(n, 0, -1):
        print(f"  switch to BTD6... {i}", end="\r")
        time.sleep(1)
    print(" " * 40, end="\r")


def main():
    from btd6ai import tee
    mode = next((m for m in ("slots", "hotkeys", "buy", "pops") if "--" + m in sys.argv), "live")
    tee.install("diagnose.log" if mode == "live" else f"diagnose_{mode}.log")
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="config.json")
    ap.add_argument("--calib-dir", default="calibration")
    ap.add_argument("--slots", action="store_true")
    ap.add_argument("--hotkeys", action="store_true")
    ap.add_argument("--buy", action="store_true")
    ap.add_argument("--pops", action="store_true")
    ap.add_argument("--seconds", type=float, default=0, help="stop the live readout by itself after N seconds")
    args = ap.parse_args()

    winutil.enable_dpi_awareness()
    cfg = load_config(args.config)
    g = Game(cfg, args.calib_dir)
    print(f"OCR backend: {g.ocr.backend} | anchors: {', '.join(g.anchors) or 'none'} | {len(cfg['slots'])} slots")

    if args.pops:
        import cv2
        frame = g.frame()
        side = g._panel_side(frame)
        print(f"info panel side: {side}")
        cv2.imwrite("debug/pops_frame.png", frame) if __import__("os").makedirs("debug", exist_ok=True) is None else None
        val = g.read_pops(debug_dir="debug")
        print(f"POPS READ: {val}")
        return 0

    if args.slots:
        countdown()
        for i, (x, y) in enumerate(cfg["slots"]):
            print(f"  slot {i}: ({x}, {y})")
            g.move(x, y)
            time.sleep(0.8)
        x, y = cfg["safe_click"]
        print(f"  safe click spot: ({x}, {y})")
        g.move(x, y)
        return 0

    if args.hotkeys:
        countdown()
        x, y = cfg["slots"][0]
        for t in cfg["towers"]:
            print(f"  pressing '{t['hotkey']}' for {t['name']} - a ghost tower should follow the cursor")
            g.key(t["hotkey"])
            time.sleep(0.3)
            g.move(x, y)
            time.sleep(1.6)
            g.cancel_placement()
            time.sleep(0.4)
        print("  If a tower didn't appear, fix its hotkey in config.json (Settings -> Hotkeys in BTD6).")
        return 0

    if args.buy:
        countdown()
        t = cfg["towers"][0]
        x, y = cfg["slots"][0]
        before = g.read_money()
        print(f"  money before: {before}; buying {t['name']} at slot 0 ...")
        g.key(t["hotkey"]); time.sleep(0.15)
        g.move(x, y); time.sleep(0.15)
        g.click(); time.sleep(0.5)
        after = g.read_money()
        print(f"  money after: {after}  (delta {before - after})")
        g.deselect()
        print("  OK - placement + OCR work." if before - after > 20 else
              "  Money didn't drop: wrong hotkey, bad spot, or money OCR is wrong. Check ./debug and the screen.")
        return 0

    countdown(10)  # time to click on the BTD6 window so nothing overlaps the HUD
    g.dump_debug("debug")
    print("Live readout (Ctrl+C to quit). Debug crops saved to ./debug/\n")
    t_end = time.time() + args.seconds if args.seconds else None
    try:
        while t_end is None or time.time() < t_end:
            f = g.frame()
            scores = {n: round(a.score(f), 2) for n, a in g.anchors.items()}
            try:
                money = g.read_money()
            except Exception as e:
                money = f"?? ({e})"
            print(f"state={g.state(f):8s} money={money!s:>8} lives={g.read_lives()!s:>5} round={g.read_round()!s:>4} "
                  f"anchor scores={scores}")
            time.sleep(1.0)
    except KeyboardInterrupt:
        pass
    return 0


if __name__ == "__main__":
    sys.exit(main())

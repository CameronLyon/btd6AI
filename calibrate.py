#!/usr/bin/env python
"""Calibration wizard: teaches the bot where things are on YOUR screen.

    python calibrate.py                 # everything, in order
    python calibrate.py --only slots    # redo one step (hud, play, ff, defeat, victory, slots, safe,
                                        #                placing, reset_defeat, reset_victory, reset_restart, recover)

How it works: this window tells you what to do. Switch to BTD6, put the game in the state described,
hover the mouse over the thing, and press F8 (global hotkey - the game keeps focus, nothing gets covered).
F9 skips / finishes a step. Progress is saved after every step.
"""
import argparse
import os
import queue
import sys
import time

import cv2

from btd6ai import winutil
from btd6ai.config import load_config, save_config
from btd6ai.game_io import OCR, Screen, parse_int, parse_round

CALIB_DIR = "calibration"
_q = queue.Queue()


def wait_key(keys):
    while not _q.empty():
        _q.get_nowait()
    while True:
        k = _q.get()
        if k in keys:
            time.sleep(0.25)
            return k


def point(msg):
    print(f"  {msg}   [hover + F8]")
    wait_key({"f8"})
    p = winutil.cursor_pos()
    print(f"     -> {p}")
    return p


def rect(msg):
    a = point(msg + " - TOP-LEFT corner")
    b = point(msg + " - BOTTOM-RIGHT corner")
    x, y = min(a[0], b[0]), min(a[1], b[1])
    return [x, y, abs(b[0] - a[0]), abs(b[1] - a[1])]


def optional(msg):
    print(f"\n{msg}\n  F8 = do this step now, F9 = skip it")
    return wait_key({"f8", "f9"}) == "f8"


# ---------------------------------------------------------------------------- steps
def step_hud(cfg, ctx):
    print("\n== HUD numbers ==\nStart a game and leave it on the map, before round 1.")
    ocr = ctx["ocr"]
    for name, parser in (("money", parse_int), ("lives", parse_int),
                         ("round", lambda t: parse_round(t, cfg["game"]["max_round"]))):
        while True:
            r = rect(f"Draw a tight box around the {name.upper()} digits only (no icon" + (", and NOT the $ sign)" if name == "money" else ")"))
            img = ctx["screen"].grab(r)
            reads = [parser(ocr.text(v)) for v in ocr.variants(img)]
            print(f"     OCR read: {reads}   (F8 = looks right, F9 = redo)")
            if wait_key({"f8", "f9"}) == "f8":
                cfg["regions"][name] = r
                break
    cfg["screen"] = {"w": ctx["screen"].w, "h": ctx["screen"].h}


def _save_anchor(cfg, ctx, name, r, threshold=0.8):
    os.makedirs(CALIB_DIR, exist_ok=True)
    img = ctx["screen"].grab(r)
    cv2.imwrite(os.path.join(CALIB_DIR, f"{name}.png"), img)
    cfg["anchors"][name] = {"rect": r, "file": f"{name}.png", "threshold": threshold}


def step_play(cfg, ctx):
    print("\n== Play button ==\nGame on the map, round NOT started (the Play button shows the play arrow).")
    r = rect("Box around the Play button icon")
    _save_anchor(cfg, ctx, "play_idle", r)
    ctx["play_rect"] = r


def step_ff(cfg, ctx):
    if not optional("== Fast-forward icon (optional but recommended: makes rounds ~3x faster) ==\n"
                    "Start a round and press Space once more so fast-forward is ON, then come back here."):
        return
    r = ctx.get("play_rect") or cfg["anchors"].get("play_idle", {}).get("rect")
    if r is None:
        r = rect("Box around the Play/Fast-forward button")
    else:
        print("  (using the same box as the Play button) hover anywhere and press F8 when fast-forward is ON")
        wait_key({"f8"})
    _save_anchor(cfg, ctx, "ff_on", r)


def step_end(kind):
    def run(cfg, ctx):
        if not optional(f"== {kind.upper()} screen ==\nGet the game to its {kind.upper()} screen."
                        + ("  (Tip: start a game and just let it run with no towers - you'll lose.)" if kind == "defeat" else
                           "  (Skip if you've never won on this map; re-run later with --only victory.)")):
            return
        r = rect(f"Box around the '{kind.upper()}' banner/title")
        _save_anchor(cfg, ctx, kind, r)
    return run


def step_slots(cfg, ctx):
    print("\n== Tower spots ==\nOn the map, hover over empty ground next to the track where you'd like towers, press F8.\n"
          "  * Put the BEST spots first (the bot fills them in order).\n"
          "  * Keep spots ~80+ px apart, away from the track, and out of the right-hand shop panel.\n"
          "  * 20-40 spots is plenty. Press F9 when done.")
    slots = []
    while True:
        k = wait_key({"f8", "f9"})
        if k == "f9":
            break
        p = winutil.cursor_pos()
        near = [s for s in slots if ((s[0] - p[0]) ** 2 + (s[1] - p[1]) ** 2) ** 0.5 < 70]
        if near:
            print(f"     {p} is close to another spot - ignored")
            continue
        slots.append(list(p))
        print(f"     spot #{len(slots)}: {p}")
    if slots:
        cfg["slots"] = slots


def step_safe(cfg, ctx):
    print("\n== Safe click spot ==\nAn empty patch of ground (not a tower, not the track, not UI) - used to deselect towers.")
    cfg["safe_click"] = list(point("Hover over it"))


def step_placing(cfg, ctx):
    if not optional("== Placing indicator (needed if any tower can be FREE, e.g. a free first Dart Monkey) ==\n"
                    "Press a tower hotkey (e.g. Q) so a ghost tower follows the cursor and the red cancel-X shows above the shop."):
        return
    r = rect("Box around the red cancel-X button (keep the box edges just OUTSIDE the button)")
    print("  Now move the ghost tower onto empty ground in the middle of the map (away from the shop) and press F8 to capture.   [hover + F8]")
    wait_key({"f8"})
    _save_anchor(cfg, ctx, "placing", r, threshold=0.75)


def record_sequence(title, intro, first_key=None):
    print(f"\n== {title} ==\n{intro}\n"
          "  For each button the bot must press: hover it, press F8, then CLICK it yourself.\n"
          "  When the fresh game is ready (Play button visible), press F9.")
    steps = []
    if first_key:
        steps.append({"type": "key", "key": first_key, "wait": 1.5})
    while True:
        k = wait_key({"f8", "f9"})
        if k == "f9":
            return steps
        p = winutil.cursor_pos()
        steps.append({"type": "click", "x": p[0], "y": p[1], "wait": 2.5})
        print(f"     step {len(steps)}: click {p}")


def step_reset_defeat(cfg, ctx):
    if optional("Defeat screen -> new game"):
        cfg["reset"]["defeat"] = record_sequence("Defeat -> new game", "Be on the DEFEAT screen.")


def step_reset_victory(cfg, ctx):
    if optional("Victory screen -> new game"):
        cfg["reset"]["victory"] = record_sequence("Victory -> new game", "Be on the VICTORY screen.")


def step_reset_restart(cfg, ctx):
    if optional("Mid-game restart (lets the bot recover from a half-finished game; strongly recommended)"):
        cfg["reset"]["restart"] = record_sequence(
            "Restart from pause menu", "Be in a running game. Record the blue settings cog (top right) first - the bot "
            "clicks it, it never presses Esc - then the Restart button and any confirm button.")


def step_recover(cfg, ctx):
    if optional("Popup dismissers (optional): spots like 'OK' / 'Continue' that appear after games (level-ups, rewards)"):
        print("  Hover each such button, press F8 (don't need to click). F9 when done.")
        spots = []
        while wait_key({"f8", "f9"}) == "f8":
            p = winutil.cursor_pos()
            spots.append({"type": "click", "x": p[0], "y": p[1], "wait": 1.5})
            print(f"     {p}")
        cfg["reset"]["recover"] = spots


STEPS = [("hud", step_hud), ("play", step_play), ("ff", step_ff), ("defeat", step_end("defeat")),
         ("victory", step_end("victory")), ("slots", step_slots), ("safe", step_safe), ("placing", step_placing),
         ("reset_defeat", step_reset_defeat), ("reset_victory", step_reset_victory),
         ("reset_restart", step_reset_restart), ("recover", step_recover)]


def main():
    from btd6ai import tee
    tee.install("calibrate.log")
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="config.json")
    ap.add_argument("--only", choices=[n for n, _ in STEPS])
    args = ap.parse_args()

    winutil.enable_dpi_awareness()
    import keyboard
    keyboard.hook(lambda e: _q.put(e.name) if e.event_type == "down" else None)

    cfg = load_config(args.config)
    ctx = {"screen": Screen(), "ocr": OCR(cfg["ocr"])}
    cfg["screen"] = {"w": ctx["screen"].w, "h": ctx["screen"].h}
    print(f"Screen {ctx['screen'].w}x{ctx['screen'].h}, OCR backend: {ctx['ocr'].backend}.  Monitors (left, top, w, h): {ctx['screen'].layout}")
    print("Run BTD6 on the PRIMARY monitor, same resolution/window mode you'll use for training.")
    print("Tip: set your game to 'Easy' difficulty on a map like Monkey Meadow, standard mode, and don't change it later.")

    for name, fn in STEPS:
        if args.only and name != args.only:
            continue
        fn(cfg, ctx)
        save_config(cfg, args.config)
    print(f"\nSaved {args.config}. Next: python diagnose.py   (verify it reads the screen correctly)")


if __name__ == "__main__":
    sys.exit(main())

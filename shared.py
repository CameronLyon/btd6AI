#!/usr/bin/env python
"""Play together with another PC: the shared cloud folder, the shared spots, the shared experience.

    python shared.py                 a small menu (this is what 00_btd6_shared.bat opens)
    python shared.py setup           point this PC at the shared folder (first time) and do the first sync
    python shared.py sync            sync now (the trainer also does this by itself between games)
    python shared.py sync --adopt-shared   take the shared copy of every file that differs (use on the SECOND PC's first sync)
    python shared.py status          what is shared and what happened last
    python shared.py spots-match     make this PC's spots the shared ones, converted to this screen (map open and EMPTY)
    python shared.py spots-same      this PC's spots already are the shared ones: switch the shared numbering on
    python shared.py spots-publish   make this PC's spots the shared ones for the other PC to convert (map open and EMPTY)
"""
import json
import os
import sys
import threading
import time

ROOT = os.path.dirname(os.path.abspath(__file__))
os.chdir(ROOT)
sys.path.insert(0, ROOT)

CONFIG = os.path.join(ROOT, "config.json")
MAPS = os.path.join(ROOT, "maps")
SHARED_FILE = "shared_settings.json"


# ---------------------------------------------------------------------------------------------------- settings file
def initial_settings(cfg):
    """The first shared_settings.json: this PC's current values for the settings both PCs should agree on."""
    from btd6ai.config import SHARED_KEYS, LOCAL_LEAVES
    out = {}
    for key in SHARED_KEYS:
        if key in cfg:
            out[key] = json.loads(json.dumps(cfg[key]))
    for top, leaf in LOCAL_LEAVES:
        if isinstance(out.get(top), dict):
            out[top].pop(leaf, None)
    out.setdefault("reward_points", {})            # {} = the numbers written in btd6ai/scoring.py; e.g. {"win": 60, "round": 1.2}
    return out


def ensure_settings(root, cfg):
    """Create shared_settings.json if it is not there. True when it was created."""
    path = os.path.join(root, SHARED_FILE)
    if os.path.exists(path):
        return False
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as fh:
        json.dump(initial_settings(cfg), fh, indent=1, sort_keys=True)
    os.replace(tmp, path)
    return True


def write_sync_config(config_path, folder, machine):
    """Put the "sync" section into config.json (a copy of the old file is kept next to it the first time)."""
    with open(config_path, "r", encoding="utf-8") as fh:
        raw = json.load(fh)
    backup = config_path + ".before_sync"
    if not os.path.exists(backup):
        with open(backup, "w", encoding="utf-8") as fh:
            json.dump(raw, fh, indent=2)
    sec = dict(raw.get("sync") or {})
    sec.update({"enabled": True, "dir": folder, "machine": machine})
    sec.setdefault("pool", True)
    sec.setdefault("interval_s", 120)
    raw["sync"] = sec
    tmp = config_path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as fh:
        json.dump(raw, fh, indent=2)
    os.replace(tmp, config_path)
    return sec


def check_folder(folder):
    """None when the folder can be used, else the reason."""
    if not folder or not os.path.isdir(folder):
        return "that folder does not exist (create it in your cloud drive first, then give its full path)"
    probe = os.path.join(folder, ".btd6_write_test")
    try:
        with open(probe, "w") as fh:
            fh.write("x")
        os.remove(probe)
    except OSError as exc:
        return "cannot write there (%s)" % exc
    return None


# ---------------------------------------------------------------------------------------------------- commands
def do_setup(folder=None, machine=None, adopt=None, ask=input, out=print):
    from btd6ai import sync
    from btd6ai.config import load_config
    folder = (folder or ask("Full path of the shared cloud folder (the one both of you can see): ")).strip().strip('"')
    why = check_folder(folder)
    if why:
        out("Cannot use it: " + why)
        return 1
    default = os.environ.get("COMPUTERNAME", "pc")
    machine = (machine or ask("A short name for THIS PC, e.g. evan or cameron [%s]: " % default)).strip() or default
    first = not os.path.exists(os.path.join(folder, "code", sync.MANIFEST))
    write_sync_config(CONFIG, folder, machine)
    cfg = load_config(CONFIG)
    if first and ensure_settings(ROOT, cfg):                      # the second PC takes the shared file instead of making its own
        out("Created shared_settings.json from this PC's current values.")
    if adopt is None:
        if first:
            adopt = False
            out("Nothing is in the shared folder yet, so this PC's files become the shared ones.")
        else:
            out("The shared folder already has the bot's files (from the other PC).")
            adopt = ask("For files that differ from yours, use the shared copy? (your old file is kept in .sync\\backup) [Y/n]: "
                        ).strip().lower() != "n"
    return do_sync(adopt, out)


def do_sync(adopt=False, out=print):
    from btd6ai import sync
    from btd6ai.config import load_config
    s = sync.from_config(ROOT, load_config(CONFIG))
    if s is None:
        out("No shared folder is set up on this PC. Run the setup first.")
        return 1
    rep = s.run(adopt_shared=adopt)
    out(s.summary(rep))
    for key in ("pulled", "merged", "pushed"):
        for rel in rep[key]:
            out("  %-7s %s" % (key, rel))
    for rel in rep["conflicts"]:
        out("  CONFLICT %s  (yours was kept; the other version is in .sync\\conflicts)" % rel)
    for e in rep["errors"]:
        out("  ERROR " + e)
    if rep["restart_needed"]:
        out("New code arrived. Stop the trainer and start it again to use it.")
    return 1 if rep["errors"] else 0


def do_status(out=print):
    from btd6ai import scoring, sync
    from btd6ai.config import load_config
    from btd6ai import screenmap
    cfg = load_config(CONFIG)
    screenmap.apply_shared_state(cfg, ROOT)
    sc = cfg.get("sync") or {}
    out("Shared folder: %s   this PC is called: %s" % (sc.get("dir") or "(not set)", sc.get("machine") or "(not set)"))
    out("Shared spots on this PC: %s%s" % ("yes" if cfg.get("shared_slots") else "no",
                                          ("   switched off here: %s" % cfg["slot_off"]) if cfg.get("slot_off") else ""))
    out("Reward values in force: " + ", ".join("%s %g" % kv for kv in sorted(scoring.current().items())))
    try:
        with open(os.path.join(ROOT, sync.LOCAL_DIR, "last_report.json"), encoding="utf-8") as fh:
            rep = json.load(fh)
        out("Last sync %s: %d got, %d shared, %d conflicts%s" % (rep["ts"], len(rep["pulled"]) + len(rep["merged"]), len(rep["pushed"]),
                                                              len(rep["conflicts"]), ", RESTART NEEDED" if rep["restart_needed"] else ""))
    except (OSError, ValueError):
        out("No sync has run yet.")
    pool = os.path.join(sc.get("dir") or "", "pool")
    if os.path.isdir(pool):
        for fp in sorted(os.listdir(pool)):
            base = os.path.join(pool, fp)
            games = {m: len([f for f in os.listdir(os.path.join(base, m)) if f.endswith(".npz")])
                     for m in os.listdir(base) if os.path.isdir(os.path.join(base, m))}
            out("Experience pile %s: %s" % (fp, ", ".join("%s %d games" % kv for kv in sorted(games.items())) or "empty"))
    return 0


def _slug():
    from btd6ai import mapswitch
    from btd6ai.config import load_config
    slug, _ = mapswitch.current(load_config(CONFIG))
    return slug or "skull_tweak"


def _with_stop_keys(fn):
    """Run fn(stop_event) with the usual stop keys (Ctrl+Alt+F10 / F10) and the game in front."""
    from btd6ai import winutil
    winutil.enable_dpi_awareness()
    stop = threading.Event()
    try:
        import keyboard
        for combo in ("ctrl+alt+f10", "f10"):
            keyboard.add_hotkey(combo, lambda: stop.set())
        print("Stop keys: Ctrl+Alt+F10 or F10 (or the mouse in the top-left corner)")
    except Exception as exc:                                       # noqa: BLE001
        print("stop hotkeys unavailable (%s) - fling the mouse to the top-left corner to stop" % exc)
    for _ in range(3):
        if winutil.focus_window():
            break
        time.sleep(1.0)
    time.sleep(1.0)
    return fn(stop)


def do_spots(kind, slug=None):
    from btd6ai import screenmap
    slug = slug or _slug()
    if kind == "same":
        res = screenmap.use_as_reference(CONFIG, slug)
    elif kind == "match":
        res = _with_stop_keys(lambda stop: screenmap.adopt(CONFIG, slug, stop_check=stop.is_set, on_status=print))
    else:
        who = os.environ.get("COMPUTERNAME", "pc")
        res = _with_stop_keys(lambda stop: screenmap.publish(CONFIG, slug, MAPS, made_by=who, on_status=print))
    print(res["message"])
    return 0 if res.get("ok") else 1


MENU = [("1", "Set up the shared folder on this PC (first time)", lambda: do_setup()),
        ("2", "Sync now", lambda: do_sync()),
        ("3", "Show what is shared", lambda: do_status()),
        ("4", "Match this screen to the shared spots (open the map with NO towers first)", lambda: do_spots("match")),
        ("5", "My spots already ARE the shared ones (the PC they were made on)", lambda: do_spots("same")),
        ("6", "Publish my spots for the other PC (open the map with NO towers first)", lambda: do_spots("publish"))]


def main(argv):
    args = [a for a in argv if not a.startswith("--")]
    cmd = args[0] if args else ""
    if cmd == "setup":
        return do_setup()
    if cmd == "sync":
        return do_sync("--adopt-shared" in argv)
    if cmd == "status":
        return do_status()
    if cmd in ("spots-match", "spots-same", "spots-publish"):
        return do_spots(cmd.split("-", 1)[1], args[1] if len(args) > 1 else None)
    if cmd:
        print(__doc__)
        return 2
    while True:
        print("\nPlaying together\n")
        for key, text, _ in MENU:
            print("  %s  %s" % (key, text))
        print("  q  Quit")
        pick = input("\nPick: ").strip().lower()
        if pick in ("q", ""):
            return 0
        for key, _, fn in MENU:
            if key == pick:
                try:
                    fn()
                except Exception as exc:                           # noqa: BLE001
                    print("Failed: %s: %s" % (type(exc).__name__, exc))


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))

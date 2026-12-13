"""Change the map and mode the single-map trainer will play.

The panel calls this with the mouse free. It opens that map in the game, and when the
map itself changed it sweeps where towers can stand. A saved brain for the new
map and mode is what the next Start loads. A map with no brain yet gets one then,
copied from the default algorithm.
"""
import json
import os
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def catalog():
    from . import campaign as C
    maps = [{"slug": m["slug"], "name": m["name"]} for m in C.MAPS]
    modes = []
    for m in C.MODES:
        modes.append({
            "id": m["id"],
            "name": "%s · %s" % (m["diff"].title(), m["name"]),
            "supported": m.get("supported", True) is not False,
        })
    return maps, modes


def load_config(path):
    with open(path, encoding="utf-8") as f:
        data = json.load(f)
    if not isinstance(data, dict):
        raise ValueError("config.json is not an object")
    return data


def save_config(path, cfg):
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(cfg, f, indent=2)
        f.write("\n")
    os.replace(tmp, path)


def current(cfg):
    """(map slug, mode id) from run_name, or (None, None) when it is not a campaign pair."""
    from . import campaign as C
    run = str((cfg or {}).get("run_name") or "")
    for mode in sorted(C.MODES, key=lambda m: len(m["id"]), reverse=True):
        suffix = "__" + mode["id"]
        if run.endswith(suffix):
            slug = run[: -len(suffix)]
            if slug in C.MAP_BY_SLUG:
                return slug, mode["id"]
    return None, None


def menu_clicks(m, mode, w, h):
    """Play -> map card -> difficulty -> mode, in real screen pixels."""
    from . import campaign as C
    clicks = []

    def add(pt, wait):
        x, y = C.px(pt[0], pt[1], w, h)
        clicks.append({"type": "click", "x": int(x), "y": int(y), "wait": wait})

    add(C.PLAY_BTN, 3.5)
    if m["page"] > 0:
        add((C.DOT0_X + C.DOT_DX * m["page"], C.DOT_Y), 1.6)
    add((C.CARD_X[m["col"]], C.CARD_Y[m["row"]]), 2.5)
    add(C.DIFF_BTN[mode["diff"]], 2.5)
    add(mode["node"], 4.0)
    return clicks


def apply_to_config(cfg, m, mode, hud, info, screen):
    """Point config at this map and mode. `info` is a slot-scan result, or None to keep the current spots."""
    from . import campaign as C
    money, lives, first, last = hud
    roster = [n for n in C.roster_for(mode, C.extras_count(0)) if C.TOWER_BY_NAME[n].get("hotkey")]
    if info is not None:
        ov = C.stage_overrides(m, mode, hud, info, None, cfg, roster=roster)
        cfg["slots"] = ov["slots"]
        cfg["slot_kinds"] = ov["slot_kinds"]
        cfg["safe_click"] = ov["safe_click"]
        for key in ("slot_aim", "slot_room", "slot_gate", "slot_cat", "slot_big", "slot_allow"):
            if key in ov:
                cfg[key] = ov[key]
        label = ov["game"]["label"]
        played = ov["game"]["max_round"]
    else:
        played = int(last) - int(first) + 1
        label = "%s - %s - %s (rounds %d-%d, %d played, %d lives, $%d)" % (
            m["name"], mode["diff"].title(), mode["name"], first, last, played, lives, money)
    game = cfg.setdefault("game", {})
    game["max_round"] = int(played)
    game["start_lives"] = int(lives)
    game["start_money"] = int(money)
    game["cost_mult"] = mode["cost_mult"]
    game["first_round"] = int(first)
    game["last_round"] = int(last)
    game["label"] = label
    game["fresh_launch"] = True
    game["continuous"] = bool(mode.get("continuous"))
    if mode["id"] == "easy_deflation":
        game["spend_all_first"] = True
    else:
        game.pop("spend_all_first", None)
    cfg["run_name"] = C.run_name(m["slug"], mode["id"])
    cfg["allowed_towers"] = roster
    hero = cfg.get("hero")
    if isinstance(hero, dict):
        hero["cost"] = C.hero_cost(mode["cost_mult"])
    screen = screen or cfg.get("screen") or {}
    w = int(screen.get("w") or 1920)
    h = int(screen.get("h") or 1080)
    clicks = menu_clicks(m, mode, w, h)
    reset = cfg.setdefault("reset", {})
    reset["from_menu"] = clicks
    victory = list(reset.get("victory") or [])
    reset["victory"] = (victory[:2] if len(victory) >= 2 else []) + clicks
    return cfg["run_name"], label


def _backup_slots(cfg, maps_dir, slug):
    if not slug or not cfg.get("slots"):
        return
    os.makedirs(maps_dir, exist_ok=True)
    path = os.path.join(maps_dir, slug + "_kept.json")
    payload = {
        "slug": slug,
        "slots": cfg.get("slots"),
        "slot_kinds": cfg.get("slot_kinds"),
        "safe_click": cfg.get("safe_click"),
        "slot_aim": cfg.get("slot_aim"),
    }
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=1)
    os.replace(tmp, path)


def _sweep(game, m, mode, maps_dir):
    from . import campaign as C
    from . import slotscan
    roster = [n for n in C.roster_for(mode, C.extras_count(0)) if C.TOWER_BY_NAME[n].get("hotkey")]
    land_key, water_key = C.scan_probe_keys(roster)
    return slotscan.scan_map(game, land_key, water_key, maps_dir, m["slug"], existing=None, amph_keys=())


def _write_switch(runs, **payload):
    from . import livefeed
    path = livefeed.switch_path(runs)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    payload["ts"] = time.time()
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(payload, f)
    os.replace(tmp, path)


def switch(config_path, runs, slug, mode_id, stop_check=None, on_status=None):
    """Open the map and, when the map changed, sweep tower spots. Saves config.json.

    Returns a dict with ok, message, run, label. Raises nothing for a locked mode or a
    failed sweep: those come back as ok False. UserStop is re-raised.
    """
    from . import campaign as C
    from .envbase import UserStop
    from .game_io import Game

    def status(message, phase="working", **extra):
        _write_switch(runs, phase=phase, message=message, ok=phase == "done", **extra)
        if on_status:
            on_status(message)

    slug = str(slug or "").strip()
    mode_id = str(mode_id or "").strip()
    m = C.MAP_BY_SLUG.get(slug)
    mode = C.MODE_BY_ID.get(mode_id)
    if m is None or mode is None:
        status("Pick a map and a mode.", phase="error")
        return {"ok": False, "message": "Pick a map and a mode."}
    if mode.get("supported", True) is False:
        message = "%s is not set up to be played by the bot yet." % mode["name"]
        status(message, phase="error")
        return {"ok": False, "message": message}

    cfg = load_config(config_path)
    old_slug, old_mode = current(cfg)
    run = C.run_name(slug, mode_id)
    maps_dir = os.path.join(ROOT, "maps")
    same = old_slug == slug and old_mode == mode_id
    if same:
        message = "Already on %s. Start training when you want it to play." % cfg.get("game", {}).get("label", run)
        status(message, phase="done", run=run, label=cfg.get("game", {}).get("label", ""), map_name=m["name"],
               mode_name="%s · %s" % (mode["diff"].title(), mode["name"]))
        return {"ok": True, "message": message, "run": run, "label": cfg.get("game", {}).get("label", ""), "same": True}

    try:
        status("Opening %s, %s. The mouse is in use." % (m["name"], mode["name"]))
        game = Game(cfg, os.path.join(ROOT, "calibration"), stop_check or (lambda: False))
        nav = C.Navigator(game)
        nav.launch(m, mode, idle_timeout=45)
        hud = nav.read_hud()
        C.check_hud_matches_mode(mode, hud)
        C.check_map_identity(game.frame(), slug, maps_dir)
        info = None
        if old_slug != slug:
            _backup_slots(cfg, maps_dir, old_slug)
            status("Sweeping %s for tower spots and obstacles. This takes a few minutes." % m["name"])
            info = _sweep(game, m, mode, maps_dir)
        run, label = apply_to_config(cfg, m, mode, hud, info, cfg.get("screen"))
        save_config(config_path, cfg)
    except UserStop:
        status("Map switch cancelled.", phase="error")
        raise
    except Exception as exc:
        message = "Could not switch to %s: %s" % (m["name"], exc)
        status(message, phase="error")
        return {"ok": False, "message": message}

    has_brain = os.path.isfile(os.path.join(runs, run, "model.npz"))
    if has_brain:
        brain = "The saved brain for this map will load the next time you press Start."
    else:
        brain = "This map has no brain yet. The next Start creates one from the default algorithm."
    spots = ""
    if info is not None:
        kinds = cfg.get("slot_kinds") or []
        spots = " Saved %d tower spots (%d land, %d water)." % (
            len(kinds), kinds.count("land"), kinds.count("water"))
    elif old_slug == slug:
        spots = " Tower spots stay as they were; only the mode changed."
    message = "%s. %s%s" % (label, brain, spots)
    status(message, phase="done", run=run, label=label, map_name=m["name"],
           mode_name="%s · %s" % (mode["diff"].title(), mode["name"]))
    return {"ok": True, "message": message, "run": run, "label": label, "created": not has_brain}

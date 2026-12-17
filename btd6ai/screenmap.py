"""Which spot on one PC's screen is the same spot on another PC's screen.

Two screens draw the same map at different sizes and offsets (a 1920x1080 screen and a 2880x1800 one do not differ by a
plain scale: the map art is scaled and placed on its own). So the conversion is measured, not assumed: the same empty map
is photographed on both PCs, matching points in the art (stone, skull, pond) are found with SIFT, and RANSAC fits the
scale + shift between them. The fit is refused unless it is tight (enough matches, small error, no rotation).

The spots (tower positions, in the order the network's outputs use) live in a "canon" file in ONE screen's pixels, with a
small picture of the empty map taken on that screen. Every PC matches its own picture of the empty map against that
picture and converts the spots to its own pixels. Spot 7 is then the same place on every PC, so a brain trained on
one PC's spot numbers means the same thing on the other.

A spot that does not work on a PC (the ghost tower shows red there) is listed in that PC's config as slot_off: it keeps
its number, so the action space stays identical, but that PC never picks it.
"""
import json
import logging
import os
import time

import cv2
import numpy as np

log = logging.getLogger("screenmap")

WORK_W = 960                     # both pictures are matched at this width
MIN_INLIERS = 25
MAX_RMS = 2.2                    # in work pixels (= ~4 screen px at 1920 wide)
MAX_ROT_DEG = 1.0
SCALE_RANGE = (0.4, 3.0)
# parts of a picture that are not map: shop panel on the right, lives/money, round/settings
_MASKS = ((0.83, 1.0, 0.0, 1.0), (0.0, 0.35, 0.0, 0.14), (0.60, 0.83, 0.0, 0.13))      # (x0, x1, y0, y1) as fractions


def _work(img):
    """The picture at WORK_W wide, grey, with the HUD masked out, and the factor from its own pixels to work pixels."""
    h, w = img.shape[:2]
    f = WORK_W / float(w)
    small = cv2.resize(img, (WORK_W, max(1, int(round(h * f)))), interpolation=cv2.INTER_AREA)
    grey = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY) if small.ndim == 3 else small
    mask = np.full(grey.shape, 255, np.uint8)
    for x0, x1, y0, y1 in _MASKS:
        mask[int(y0 * grey.shape[0]): int(y1 * grey.shape[0]) + 1, int(x0 * grey.shape[1]): int(x1 * grey.shape[1]) + 1] = 0
    return grey, mask, f


def register(ref_img, ref_scale, img, img_scale):
    """The transform from the reference's screen pixels to this screen's pixels.

    ref_scale / img_scale = picture pixels per screen pixel (1.0 for a full-size screenshot, 0.5 for a half-size one).
    Returns {"M": 3x3 list (canon px -> local px), "scale", "rot_deg", "inliers", "rms"} or None when the fit is not
    good enough to trust."""
    ga, ma, fa = _work(ref_img)
    gb, mb, fb = _work(img)
    sift = cv2.SIFT_create(4000)
    ka, da = sift.detectAndCompute(ga, ma)
    kb, db = sift.detectAndCompute(gb, mb)
    if da is None or db is None or len(ka) < MIN_INLIERS or len(kb) < MIN_INLIERS:
        return None
    pairs = cv2.BFMatcher().knnMatch(da, db, k=2)
    good = [p[0] for p in pairs if len(p) == 2 and p[0].distance < 0.75 * p[1].distance]
    if len(good) < MIN_INLIERS:
        return None
    pa = np.float32([ka[m.queryIdx].pt for m in good])
    pb = np.float32([kb[m.trainIdx].pt for m in good])
    M, inl = cv2.estimateAffinePartial2D(pa, pb, method=cv2.RANSAC, ransacReprojThreshold=3.0)
    if M is None:
        return None
    keep = inl.ravel() == 1
    n = int(keep.sum())
    proj = (M[:, :2] @ pa[keep].T).T + M[:, 2]
    rms = float(np.sqrt(((proj - pb[keep]) ** 2).sum(1).mean())) if n else 1e9
    scale = float(np.hypot(M[0, 0], M[0, 1]))
    rot = float(np.degrees(np.arctan2(M[1, 0], M[0, 0])))
    out = {"scale": round(scale, 5), "rot_deg": round(rot, 4), "inliers": n, "rms": round(rms, 3)}
    # a canon screen pixel p is at ref picture pixel p * ref_scale, which is at work pixel p * ref_scale * fa
    to_work_ref = np.diag([ref_scale * fa, ref_scale * fa, 1.0])
    from_work_img = np.diag([1.0 / (img_scale * fb), 1.0 / (img_scale * fb), 1.0])
    T = from_work_img @ np.vstack([M, [0, 0, 1]]) @ to_work_ref
    out["M"] = T.tolist()
    ok = (n >= MIN_INLIERS and rms <= MAX_RMS and abs(rot) <= MAX_ROT_DEG
          and SCALE_RANGE[0] <= scale <= SCALE_RANGE[1])
    out["ok"] = bool(ok)
    return out


def apply_pts(M, pts):
    """Convert [[x, y], ...] with a 3x3 transform. Rounded to whole pixels."""
    A = np.asarray(M, dtype=float)
    out = []
    for x, y in pts:
        v = A @ np.array([float(x), float(y), 1.0])
        out.append([int(round(v[0])), int(round(v[1]))])
    return out


# ---------------------------------------------------------------------------------------------------- canon files
CANON_KEYS_PTS = ("slots", "aim", "big_slots", "big_aim")
CANON_COPY = ("slot_kinds", "room", "tower_scan", "slug")


def canon_paths(maps_dir, slug):
    return (os.path.join(maps_dir, slug + ".canon.json"), os.path.join(maps_dir, slug + ".canon.jpg"))


def make_canon(info, frame_w, frame_h, ref_img, ref_scale, made_by=""):
    """A canon file from one PC's scan result (`info` = maps/<slug>.json) and a picture of the empty map on that screen.
    The picture is stored at WORK_W wide. Returns (json dict, jpeg bytes)."""
    h, w = ref_img.shape[:2]
    f = WORK_W / float(w)
    small = cv2.resize(ref_img, (WORK_W, max(1, int(round(h * f)))), interpolation=cv2.INTER_AREA)
    ok, buf = cv2.imencode(".jpg", small, [int(cv2.IMWRITE_JPEG_QUALITY), 88])
    if not ok:
        raise RuntimeError("could not encode the reference picture")
    canon = {"frame": {"w": int(frame_w), "h": int(frame_h)},
             "ref": {"w": int(small.shape[1]), "h": int(small.shape[0]), "scale": float(ref_scale * f)},
             "made_by": made_by, "made": time.strftime("%Y-%m-%d %H:%M:%S"),
             "info": {k: info[k] for k in info if k in CANON_KEYS_PTS + CANON_COPY + ("safe_click",) and info[k] is not None}}
    return canon, buf.tobytes()


def save_canon(maps_dir, slug, canon, jpeg):
    jpath, ipath = canon_paths(maps_dir, slug)
    os.makedirs(maps_dir, exist_ok=True)
    for path, data, mode in ((ipath, jpeg, "wb"), (jpath, json.dumps(canon, indent=1), "w")):      # the picture first, the json says it is ready
        tmp = path + ".tmp"
        with open(tmp, mode) as fh:
            fh.write(data)
        os.replace(tmp, path)


def load_canon(maps_dir, slug):
    jpath, ipath = canon_paths(maps_dir, slug)
    if not (os.path.isfile(jpath) and os.path.isfile(ipath)):
        return None, None
    with open(jpath, encoding="utf-8") as fh:
        canon = json.load(fh)
    return canon, cv2.imread(ipath)


def localize_info(canon, T):
    """The canon's scan result with every pixel position converted by T. Order and counts do not change."""
    src = canon["info"]
    out = dict(src)
    for key in CANON_KEYS_PTS:
        if src.get(key):
            out[key] = apply_pts(T, src[key])
    if src.get("safe_click"):
        out["safe_click"] = apply_pts(T, [src["safe_click"]])[0]
    return out


def usable_field(w, h):
    """The part of this screen that is map, as slotscan measures it (x0, y0, x1, y1)."""
    from . import slotscan
    slotscan.fit_screen(w, h)
    return slotscan.FIELD


def off_screen_slots(info, w, h):
    """Indexes (in config slot order: slots, then big slots) of spots that fall outside this screen's map area."""
    x0, y0, x1, y1 = usable_field(w, h)
    pts = list(info.get("slots") or []) + list(info.get("big_slots") or [])
    return [i for i, (x, y) in enumerate(pts) if not (x0 <= x <= x1 and y0 <= y <= y1)]


def verify_spots(game, info, land_key, water_key, on_status=None):
    """Put a ghost tower on every converted spot and look at it. Returns the indexes (config slot order) of the spots
    where the ghost shows red, or None when the check could not be made (no ghost seen). Nothing is bought."""
    from . import slotscan
    frame = game.frame()
    slotscan.fit_screen(frame.shape[1], frame.shape[0])
    slots = [tuple(p) for p in (info.get("slots") or [])] + [tuple(p) for p in (info.get("big_slots") or [])]
    kinds = list(info.get("slot_kinds") or []) + ["land"] * len(info.get("big_slots") or [])
    bad = []
    checked = 0
    for kind, key in (("land", land_key), ("water", water_key)):
        idx = [i for i, k in enumerate(kinds) if k == kind and i < len(slots)]
        if not idx or not key:
            continue
        game.clear_placement()
        game.sleep(0.3)
        base = game.frame()
        rows = [(int(slots[i][1]), int(slots[i][0]), int(slots[i][0])) for i in idx]
        if on_status:
            on_status("Checking %d %s spots with a ghost tower." % (len(idx), kind))
        hit, ok = slotscan.sweep_rows(game, key, base, rows, label=kind.title(), step=1)
        if not ok:                        # no ghost seen for this kind: its spots are left as they are
            if on_status:
                on_status("The %s ghost did not show, so those spots were not checked." % kind)
            game.clear_placement()
            continue
        checked += 1
        for i in idx:
            got = hit.get((int(slots[i][0]), int(slots[i][1])))
            if got is False:
                bad.append(i)
        game.clear_placement()
    return sorted(bad) if checked else None


# ---------------------------------------------------------------------------------------------------- live steps
def _local_info_path(maps_dir, slug):
    return os.path.join(maps_dir, slug + ".json")


def adopt(config_path, slug, canon_dir=None, stop_check=None, on_status=None, verify=True):
    """Use the shared spots for `slug` on this screen. The map must be open, empty and in front (like a sweep).

    1. take a picture of the empty map and match it against the canon's picture (refused unless the fit is tight),
    2. convert every spot to this screen's pixels (same order, same count),
    3. put a ghost tower on each one and note the spots that show red (switched off on this PC only),
    4. write them into config.json and maps/<slug>.json, and save the conversion in maps/<slug>.xform.json.
    The brain and its knowledge are NOT touched: the numbering is the same as the canon's. Returns {"ok", "message", ...}."""
    from . import campaign as C
    from . import mapswitch
    from .game_io import Game

    def say(message):
        log.info(message)
        if on_status:
            on_status(message)

    m = C.MAP_BY_SLUG.get(slug)
    if m is None:
        return {"ok": False, "message": "Pick a map."}
    cfg = mapswitch.load_config(config_path)
    maps_dir = os.path.join(mapswitch.ROOT, "maps")
    canon, ref = load_canon(canon_dir or maps_dir, slug)
    if canon is None or ref is None:
        return {"ok": False, "message": "There are no shared spots for %s yet. Publish them from the PC that has them, "
                                        "and wait for the shared folder to sync." % m["name"]}
    game = Game(cfg, os.path.join(mapswitch.ROOT, "calibration"), stop_check or (lambda: False))
    frame = game.frame()
    where = mapswitch.screen_where(C.is_main_menu(frame), C.is_in_game(frame), game.state(frame))
    if where != "map":
        return {"ok": False, "message": "Open %s first, with no towers on it. The check uses the map that is on screen." % m["name"]}
    if game.state(frame) == "paused":
        game.dismiss_pause()
        frame = game.frame()
    try:
        C.check_map_identity(frame, slug, maps_dir)
    except C.CampaignError as exc:
        return {"ok": False, "message": str(exc)}
    h, w = frame.shape[:2]
    say("Matching this screen (%dx%d) against the shared picture of %s." % (w, h, m["name"]))
    fit = register(ref, canon["ref"]["scale"], frame, 1.0)
    if fit is None or not fit.get("ok"):
        return {"ok": False, "message": "This screen does not match the shared picture closely enough (%s). Nothing was changed. "
                                        "Is the map empty, with no towers or menus over it?" % (
                                            "no match" if fit is None else "%d points, error %.1f px" % (fit["inliers"], fit["rms"]))}
    local = localize_info(canon, fit["M"])
    off = off_screen_slots(local, w, h)
    bad = []
    if verify:
        mode_id = mapswitch.current(cfg)[1]
        mode = C.MODE_BY_ID.get(mode_id) or C.MODE_BY_ID["hard_standard"]
        roster = [n for n in C.roster_for(mode, C.extras_count(0)) if C.TOWER_BY_NAME[n].get("hotkey")]
        land_key, water_key = C.scan_probe_keys(roster)
        got = verify_spots(game, local, land_key, water_key, on_status=say)
        if got is None:
            say("The ghost tower did not show, so the spots were not checked. They are used as converted.")
        else:
            bad = got
    switched_off = sorted(set(off) | set(bad))
    # local scan record: keep this PC's own grids, take the shared spots
    path = _local_info_path(maps_dir, slug)
    try:
        with open(path, encoding="utf-8") as fh:
            mine = json.load(fh)
    except (OSError, ValueError):
        mine = {}
    mine.update({k: v for k, v in local.items() if k in CANON_KEYS_PTS + CANON_COPY + ("safe_click",)})
    mine["slug"] = slug
    mine["shared_from"] = canon.get("made_by") or "shared"
    with open(path + ".tmp", "w", encoding="utf-8") as fh:
        json.dump(mine, fh)
    os.replace(path + ".tmp", path)
    if mapswitch.current(cfg)[0] == slug:
        mapswitch.apply_scan_slots(cfg, m, local)
        mapswitch.save_config(config_path, cfg)
    xf = {"M": fit["M"], "inliers": fit["inliers"], "rms": fit["rms"], "scale": fit["scale"], "screen": [w, h],
          "ts": time.strftime("%Y-%m-%d %H:%M:%S"), "off": switched_off}
    with open(os.path.join(maps_dir, slug + ".xform.json"), "w", encoding="utf-8") as fh:
        json.dump(xf, fh, indent=1)
    total = len(local["slots"]) + len(local.get("big_slots") or [])
    message = ("Shared spots for %s are in place on this screen: %d spots, %d switched off here (%s). Match: %d points, error %.1f px."
               % (m["name"], total, len(switched_off), ", ".join(str(i) for i in switched_off) or "none",
                  fit["inliers"], fit["rms"]))
    return {"ok": True, "message": message, "off": switched_off, "fit": fit}


def publish(config_path, slug, canon_dir, made_by="", on_status=None):
    """Share this PC's spots for `slug`: its scan result plus a picture of the empty map on this screen go to the canon folder.
    The map must be open, empty and in front. Other PCs then convert them to their own screens with adopt()."""
    from . import campaign as C
    from . import mapswitch
    from .game_io import Game

    m = C.MAP_BY_SLUG.get(slug)
    if m is None:
        return {"ok": False, "message": "Pick a map."}
    cfg = mapswitch.load_config(config_path)
    maps_dir = os.path.join(mapswitch.ROOT, "maps")
    try:
        with open(_local_info_path(maps_dir, slug), encoding="utf-8") as fh:
            info = json.load(fh)
    except (OSError, ValueError):
        return {"ok": False, "message": "This PC has no spots for %s yet. Sweep the map first." % m["name"]}
    game = Game(cfg, os.path.join(mapswitch.ROOT, "calibration"), lambda: False)
    frame = game.frame()
    where = mapswitch.screen_where(C.is_main_menu(frame), C.is_in_game(frame), game.state(frame))
    if where != "map":
        return {"ok": False, "message": "Open %s first, with no towers on it." % m["name"]}
    h, w = frame.shape[:2]
    canon, jpeg = make_canon(info, w, h, frame, 1.0, made_by=made_by)
    save_canon(canon_dir, slug, canon, jpeg)
    n = len(info.get("slots") or []) + len(info.get("big_slots") or [])
    return {"ok": True, "message": "Shared %d spots for %s (screen %dx%d)." % (n, m["name"], w, h)}


def use_as_reference(config_path, slug, canon_dir=None):
    """For the PC whose spots ARE the shared ones (the shared file was made from them): switch on the shared numbering here
    without moving anything. Refused when this PC's spots are not the ones in the shared file."""
    from . import campaign as C
    from . import mapswitch

    m = C.MAP_BY_SLUG.get(slug)
    if m is None:
        return {"ok": False, "message": "Pick a map."}
    maps_dir = os.path.join(mapswitch.ROOT, "maps")
    canon, _ = load_canon(canon_dir or maps_dir, slug)
    if canon is None:
        return {"ok": False, "message": "There are no shared spots for %s yet." % m["name"]}
    try:
        with open(_local_info_path(maps_dir, slug), encoding="utf-8") as fh:
            mine = json.load(fh)
    except (OSError, ValueError):
        return {"ok": False, "message": "This PC has no spots for %s yet." % m["name"]}
    ci = canon["info"]
    same = all([list(map(list, mine.get(k) or [])) == list(map(list, ci.get(k) or [])) for k in ("slots", "big_slots")])
    if not same:
        return {"ok": False, "message": "This PC's spots for %s are not the shared ones. Use 'match my screen' instead "
                                        "(or 'publish' to make this PC's spots the shared ones)." % m["name"]}
    mine["shared_from"] = canon.get("made_by") or "shared"
    path = _local_info_path(maps_dir, slug)
    with open(path + ".tmp", "w", encoding="utf-8") as fh:
        json.dump(mine, fh)
    os.replace(path + ".tmp", path)
    with open(os.path.join(maps_dir, slug + ".xform.json"), "w", encoding="utf-8") as fh:
        json.dump({"M": [[1, 0, 0], [0, 1, 0], [0, 0, 1]], "reference": True, "off": [],
                   "ts": time.strftime("%Y-%m-%d %H:%M:%S")}, fh, indent=1)
    return {"ok": True, "message": "This PC's spots are the shared ones. Experience sharing for %s can start." % m["name"]}


def shared_state(root, slug):
    """(on the shared numbering?, spots switched off on this PC) for one map, from this PC's files. A new sweep of the map writes
    a new map file without the 'shared_from' mark, so the shared numbering switches itself off then."""
    maps_dir = os.path.join(root, "maps")
    try:
        with open(_local_info_path(maps_dir, slug), encoding="utf-8") as fh:
            mine = json.load(fh)
    except (OSError, ValueError):
        return False, []
    if not mine.get("shared_from") or not os.path.exists(canon_paths(maps_dir, slug)[0]):
        return False, []
    try:
        with open(os.path.join(maps_dir, slug + ".xform.json"), encoding="utf-8") as fh:
            off = [int(i) for i in (json.load(fh).get("off") or [])]
    except (OSError, ValueError):
        off = []
    return True, off


def apply_shared_state(cfg, root):
    """Put 'shared_slots' and 'slot_off' for the map this config points at into `cfg` (in memory only). True if shared."""
    from . import mapswitch
    slug = mapswitch.current(cfg)[0]
    shared, off = shared_state(root, slug) if slug else (False, [])
    cfg["shared_slots"] = bool(shared)
    if off:
        cfg["slot_off"] = list(off)
    else:
        cfg.pop("slot_off", None)
    return shared


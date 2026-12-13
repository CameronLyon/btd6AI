"""Where the bloon track really is, learned from the bloons themselves.

The slot scan can only GUESS the track: it reads thin bands of 'cannot place here' cells, and cliff edges, ravines and the
rim of the map make such bands too (seen live on Skull Tweak: most Dartling aim points landed on the map edge or on a cliff,
not on the track). Colour does not help either - the buildable ground next to the track is almost the same cream.

What does tell the track from everything else is that bloons only ever travel along it. So while a round runs the bot takes a
frame on every poll, compares it with the previous one and notes where coloured things MOVED (a bloon that moved 100 px
shows up at its old and its new place, both on the track). The hits are counted per grid cell (same grid as the slot scan),
kept in maps/<slug>_track.json and used to aim the Dartling Gunner (locked targeting) and the Mortar (set target).

Static scenery never shows up (it does not change between frames); the HUD, the shop column and the area around every
placed tower (attack animations) are ignored; a moving blob must be bloon-sized and coloured.
"""
import json
import logging
import os

import cv2
import numpy as np

from . import slotscan as S

log = logging.getLogger("trackscan")

DIFF_T = 110             # summed change of the three colour channels that counts as 'this pixel moved'
MIN_AREA = 40            # a moving blob, in pixels of the half-resolution picture (a bloon is ~ 230 px there) ...
MAX_AREA = 1500          # ... anything bigger is an explosion / an effect, anything smaller a dart or a twinkle
COLOURED = 0.30          # share of the blob that must be saturated colour (bloons are; white / grey scenery is not)
OPEN_PX = 5              # thinner moving bands than this (half-res px) are leaves / foam, not bloons
FILE_VERSION = 2         # the saved heat map of an older version (it still held leaf and foam noise) is not read
EXCLUDE_R = 60           # px around a placed tower that are ignored (its attack animation is not a bloon)
MAX_GAP = 1.5            # seconds: frames further apart than this are not compared
READY_HITS = 150         # detections before the map is trusted for aiming
STOP_HITS = 3000         # detections after which the bot stops watching (the picture is firm by then)
MIN_CELL = 3.0           # a track cell has at least this much (smoothed) weight ...
HOT_FRAC = 0.12          # ... and at least this share of what the busier cells have (90th percentile)
DARTLING_REACH = 230     # px: how far from itself a Dartling can usefully be aimed
MORTAR_REACH = 900       # px: the Mortar reaches anywhere, but the nearer bit of track is preferred


def moving_points(prev, cur, towers=()):
    """Centres (x, y in full-resolution px) of the coloured, bloon-sized things that moved between two frames.
    `towers` = positions of placed towers; a disc around each is ignored."""
    if prev is None or cur is None or prev.shape != cur.shape:
        return []
    h, w = cur.shape[:2]
    a = cv2.resize(prev, (w // 2, h // 2), interpolation=cv2.INTER_AREA)
    b = cv2.resize(cur, (w // 2, h // 2), interpolation=cv2.INTER_AREA)
    moved = cv2.absdiff(a, b).astype(np.int16).sum(axis=2) > DIFF_T
    mask = np.zeros(moved.shape, np.uint8)
    x0, y0, x1, y1 = (v // 2 for v in S.FIELD)
    mask[y0:y1, x0:x1] = moved[y0:y1, x0:x1]
    for bx0, by0, bx1, by1 in S.HUD_BOXES:
        mask[by0 // 2:by1 // 2, bx0 // 2:bx1 // 2] = 0
    for tx, ty in towers:
        cv2.circle(mask, (int(tx) // 2, int(ty) // 2), EXCLUDE_R // 2, 0, -1)
    # Swaying leaves, water foam and ripples change as thin bands only a pixel or two wide; a bloon (a solid disc, or two when it
    # moved far) is much thicker. Opening drops everything thinner than OPEN_PX half-resolution pixels.
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((OPEN_PX, OPEN_PX), np.uint8))
    mask = cv2.dilate(mask, np.ones((3, 3), np.uint8))
    n, lab, stats, cen = cv2.connectedComponentsWithStats(mask, connectivity=8)
    if n <= 1:
        return []
    col = []
    for img in (a, b):
        hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
        col.append((hsv[..., 1] > 90) & (hsv[..., 2] > 80))
    pts = []
    for k in range(1, n):
        area = int(stats[k, cv2.CC_STAT_AREA])
        if not MIN_AREA <= area <= MAX_AREA:
            continue
        bx, by, bw, bh = (int(stats[k, i]) for i in range(4))
        blob = lab[by:by + bh, bx:bx + bw] == k
        frac = max(float(c[by:by + bh, bx:bx + bw][blob].mean()) for c in col)
        if frac >= COLOURED:
            pts.append((int(cen[k][0] * 2), int(cen[k][1] * 2)))
    return pts


class TrackHeat:
    """Per-cell count of how often a moving bloon was seen there (grid of slotscan.grid_points)."""

    def __init__(self, path=None):
        self.xs, self.ys = S.grid_points()
        shape = (len(self.ys), len(self.xs))
        self.hits = np.zeros(shape, np.float32)
        self.sx = np.zeros(shape, np.float64)      # sum of the x / y of the hits in each cell: their centre is the aim point,
        self.sy = np.zeros(shape, np.float64)      # which sits on the track itself, not on the middle of the grid cell
        self.path = path
        self.dirty = False
        if path and os.path.exists(path):
            self._load()

    def _load(self):
        try:
            with open(self.path, encoding="utf-8") as f:
                d = json.load(f)
            h = np.array(d["hits"], np.float32)
            if d.get("v") != FILE_VERSION:
                log.info("%s is from an older version - starting the track map again", self.path)
            elif h.shape == self.hits.shape:
                self.hits = h
                sx, sy = np.array(d.get("sx", []), np.float64), np.array(d.get("sy", []), np.float64)
                if sx.shape == h.shape and sy.shape == h.shape:
                    self.sx, self.sy = sx, sy
                else:                                   # an older file: the cell centres will do
                    self.sx = h * np.array(self.xs, np.float64)[None, :]
                    self.sy = h * np.array(self.ys, np.float64)[:, None]
        except (OSError, ValueError, KeyError):
            log.warning("could not read %s - starting the track map again", self.path)

    def save(self):
        if not self.path or not self.dirty:
            return
        tmp = self.path + ".tmp"
        try:
            with open(tmp, "w", encoding="utf-8") as f:
                json.dump({"v": FILE_VERSION, "step": S.STEP, "total": int(self.total()), "hits": self.hits.astype(int).tolist(),
                           "sx": np.round(self.sx).astype(int).tolist(), "sy": np.round(self.sy).astype(int).tolist()}, f)
            os.replace(tmp, self.path)
            self.dirty = False
        except OSError as e:
            log.warning("could not save the track map: %s", e)

    def add_points(self, pts):
        n = 0
        for x, y in pts:
            i = int(round((x - self.xs[0]) / S.STEP))
            j = int(round((y - self.ys[0]) / S.STEP))
            if 0 <= j < self.hits.shape[0] and 0 <= i < self.hits.shape[1]:
                self.hits[j, i] += 1
                self.sx[j, i] += x
                self.sy[j, i] += y
                n += 1
        if n:
            self.dirty = True
        return n

    def total(self):
        return float(self.hits.sum())

    def done(self):
        return self.total() >= STOP_HITS

    def _smooth(self):
        return cv2.blur(self.hits, (3, 3)) * 9.0

    def cells(self):
        """[(x, y, weight)] of the cells taken to be track: busy enough, and with hits of their own."""
        sm = self._smooth()
        pos = sm[sm > 0]
        if not pos.size:
            return []
        thr = max(MIN_CELL, HOT_FRAC * float(np.percentile(pos, 90)))
        out = []
        seen = (self.hits > 0).astype(np.float32)
        nb = cv2.filter2D(seen, -1, np.ones((3, 3), np.float32), borderType=cv2.BORDER_CONSTANT) - seen   # hit neighbours (0-8)
        for j, i in zip(*np.nonzero((sm >= thr) & (self.hits > 0) & (nb >= 1))):         # a lone cell is not a road
            n = float(self.hits[j, i])
            out.append((int(round(self.sx[j, i] / n)), int(round(self.sy[j, i] / n)), float(sm[j, i])))
        return out

    def ready(self):
        return self.total() >= READY_HITS and len(self.cells()) >= 6

    def aim_for(self, x, y, reach=DARTLING_REACH):
        """The track cell to aim a tower at (x, y) at: busy and within `reach`, else simply the nearest. None if unknown."""
        return self._pick(x, y, reach, floor=0.25)

    def mortar_aim(self, x, y, reach=MORTAR_REACH):
        """Where the Mortar's reticle goes: the busiest bit of track, the nearer the better."""
        return self._pick(x, y, reach, floor=0.3)

    def _pick(self, x, y, reach, floor):
        cells = self.cells()
        if not cells:
            return None
        best, bs = None, -1.0
        for cx, cy, wgt in cells:
            d = float(np.hypot(cx - x, cy - y))
            if d <= reach:
                sc = wgt * max(floor, 1.0 - d / reach)
                if sc > bs:
                    best, bs = (cx, cy), sc
        if best is None:
            best = min(((cx, cy) for cx, cy, _ in cells), key=lambda p: np.hypot(p[0] - x, p[1] - y))
        return [int(best[0]), int(best[1])]

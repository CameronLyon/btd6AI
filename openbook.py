"""The opening book: which spots worked for the towers bought before a game's first round.

The model keeps it in Knowledge.open_rec (see BuildModel.learn_opening). A run that has no record yet - the first start after
this feature came in - rebuilds one from its own train.log, so the hundreds of games it already played are not thrown away.
"""
import logging
import os
import re

log = logging.getLogger("env")

_NEW = re.compile(r"new game started")
_BUY = re.compile(r"\bbuy (\w+) @slot (\d+)\s+-> place_ok")
_START = re.compile(r"\bstart round\s+-> start\b")
_END = re.compile(r"\bep\s+(\d+) \| rounds\s+(\d+)")


def games_from_log(text):
    """[([(tower name, slot), ...] bought before the first round, rounds finished)] for every game whose end was logged."""
    games, cur = [], None
    for line in text.splitlines():
        if _NEW.search(line):
            cur = {"open": [], "started": False}
            continue
        if cur is None:
            continue
        if not cur["started"]:
            m = _BUY.search(line)
            if m:
                cur["open"].append((m.group(1), int(m.group(2))))
                continue
            if _START.search(line):
                cur["started"] = True
                continue
        m = _END.search(line)
        if m:
            games.append((cur["open"], int(m.group(2))))
            cur = None
    return games


def keys_of(opening, limit=4):
    """The record keys one opening counts for: each tower, and each pair (the same pair whichever was bought first)."""
    keys = [f"{n}|{s}" for n, s in opening[:limit]]
    return keys + [pair_key(a, b) for i, a in enumerate(keys) for b in keys[i + 1:]]


def pair_key(a, b):
    return "+".join(sorted((a, b)))


def signature(opening):
    """One whole opening - every tower bought before the first round, with its slot - as a single key (order does not matter)."""
    return "+".join(sorted(f"{n}|{s}" for n, s in opening))


def rebuild_from_log(path, got_past_rounds=3):
    """(open_rec, open_exact) from a train.log (({}, {}) if there is none). A game 'got past' its opening with at least
    `got_past_rounds` finished. open_rec counts towers and pairs; open_exact counts whole openings."""
    if not path or not os.path.exists(path):
        return {}, {}
    with open(path, encoding="utf-8", errors="replace") as f:
        text = f.read()
    rec, exact = {}, {}
    games = games_from_log(text)
    for opening, rounds in games:
        if not opening:
            continue
        got = 1 if rounds >= got_past_rounds else 0
        for key in keys_of(opening):
            ok, n = rec.get(key, [0, 0])
            rec[key] = [ok + got, n + 1]
        sig = signature(opening)
        ok, n = exact.get(sig, [0, 0])
        exact[sig] = [ok + got, n + 1]
    log.info("opening record rebuilt from %s: %d games, %d entries, %d different whole openings", path, len(games), len(rec),
             len(exact))
    return rec, exact

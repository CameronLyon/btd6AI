"""Which special bloons a round sends.

Standard rounds are what Easy, Medium, Hard, Primary Only, Deflation, Military Only,
Apopalypse, Reverse, Magic Only, Double HP MOABs, Half Cash, Impoppable, CHIMPS, and
Test send. Alternate Bloons Rounds has its own list. Bosses, odysseys, quests, and
Rogue Legends are left out: their rounds are not a fixed list. Past round 140 the game
makes the rounds up as it goes, so those are not marked either.

The numbers are the bloons the round sends, not the children that spill out when a
blimp pops. A DDT counts as camo and lead as well as a DDT, because that is what it is.
"""

# Bit order matches THREATS. Round 1 is index 0.
THREATS = ("Camo", "Lead", "Purple", "Ceramic", "MOAB", "BFB", "ZOMG", "DDT", "BAD")
N_THREATS = len(THREATS)

# mode id -> which list. Anything not named here, including Test, uses the standard list.
ROUND_SET_BY_MODE = {
    "easy_standard": "standard",
    "easy_primary": "standard",
    "easy_deflation": "standard",
    "medium_standard": "standard",
    "medium_military": "standard",
    "medium_apopalypse": "standard",
    "medium_reverse": "standard",
    "hard_standard": "standard",
    "hard_magic": "standard",
    "hard_doublehp": "standard",
    "hard_halfcash": "standard",
    "hard_alt": "alt",
    "hard_impoppable": "standard",
    "hard_chimps": "standard",
    "test": "standard",
}

_STANDARD = (
    0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
    0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
    0, 0, 0, 1, 4, 0, 0, 2, 0, 2,
    0, 4, 1, 0, 0, 1, 3, 10, 0, 16,
    0, 1, 8, 0, 7, 8, 9, 13, 8, 26,
    9, 24, 17, 24, 24, 17, 16, 24, 11, 32,
    16, 21, 10, 16, 56, 16, 25, 48, 10, 17,
    24, 40, 48, 41, 50, 8, 48, 45, 32, 64,
    32, 32, 24, 48, 64, 32, 64, 112, 48, 131,
    40, 80, 163, 96, 151, 112, 64, 96, 147, 256,
    28, 227, 84, 62, 42, 131, 77, 64, 116, 163,
    64, 163, 57, 243, 243, 100, 131, 195, 256, 112,
    112, 34, 80, 32, 112, 131, 48, 171, 207, 147,
    64, 69, 112, 32, 195, 48, 112, 131, 16, 256,
)
_ALT = (
    0, 0, 0, 0, 1, 0, 1, 0, 0, 2,
    1, 0, 0, 1, 4, 1, 0, 0, 0, 0,
    0, 4, 2, 3, 4, 0, 1, 2, 0, 3,
    1, 12, 1, 0, 13, 9, 2, 14, 1, 16,
    0, 1, 16, 2, 15, 8, 17, 15, 9, 18,
    9, 24, 17, 48, 25, 21, 56, 24, 11, 32,
    18, 55, 25, 48, 56, 48, 25, 48, 13, 16,
    24, 40, 48, 41, 50, 32, 48, 45, 97, 64,
    48, 96, 25, 48, 64, 32, 64, 179, 48, 139,
    40, 211, 163, 96, 151, 243, 195, 96, 403, 256,
    47, 195, 211, 62, 42, 387, 199, 64, 247, 163,
    195, 419, 57, 243, 243, 101, 139, 336, 112, 256,
    112, 51, 147, 64, 179, 139, 48, 97, 195, 179,
    256, 195, 112, 32, 195, 48, 368, 387, 32, 256,
)
_TABLES = {"standard": _STANDARD, "alt": _ALT}


def set_for_mode(mode_id):
    """The round list for this mode. Test, and any mode that is not named, uses the standard list."""
    return ROUND_SET_BY_MODE.get(str(mode_id or ""), "standard")


def _bits(round_no, alt=False, round_set=None):
    name = round_set or ("alt" if alt else "standard")
    table = _TABLES.get(name) or _STANDARD
    n = int(round_no)
    if n < 1 or n > len(table):
        return 0
    return int(table[n - 1])


def threats(round_no, alt=False, round_set=None):
    """The special bloons sent on this round, in a stable order. Empty when the round has none."""
    bits = _bits(round_no, alt, round_set)
    return [name for i, name in enumerate(THREATS) if bits & (1 << i)]


def threat_vector(round_no, alt=False, round_set=None):
    """One 0/1 value per special type, for the network. Same order as THREATS."""
    import numpy as np
    bits = _bits(round_no, alt, round_set)
    return np.asarray([1.0 if bits & (1 << i) else 0.0 for i in range(N_THREATS)], dtype=np.float32)


def describe(round_no, alt=False, round_set=None):
    names = threats(round_no, alt, round_set)
    if not names:
        return "no special bloons"
    return ", ".join(names)


def round_count(round_set="standard"):
    return len(_TABLES.get(round_set) or _STANDARD)

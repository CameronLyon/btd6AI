"""The bot's internal picture of its own defence + the action space the DQN chooses from.

Action space (small on purpose - real-time games give you few episodes, so every action
has to carry a lot of meaning):

    0                      START the next round (and ride it out)
    1 .. T                 BUY tower type t on the best free slot
    T+1 .. T+3T            UPGRADE path p (0/1/2) of tower type t - applied to the tower of that
                           type that already has the most upgrades on that path (focus fire)

Which exact spot / which exact tower is handled here with simple rules, so the network
only has to learn *strategy*: what to buy, when to upgrade, when to stop spending and play.
"""
import json
import csv
import logging
import math
import os

import numpy as np

from . import openbook
from . import prices


# Beast Handler (checked in the game): a beast's power is its tier's base power plus whatever was merged into it, and
# it can hold at most the tier's maximum. Only tier 2+ beasts accept merges, from another handler's beast on the same
# path whose tier is not higher (two tier-5s never merge).
BEAST_BASE = {1: 1, 2: 3, 3: 8, 4: 16, 5: 36}
BEAST_MAX = {1: 1, 2: 6, 3: 24, 4: 64, 5: 132}
MERGER = "beast_handler"


# Tab cycles an ordinary tower through these four. The per-tower observation stores the index.
TARGET_ORDER = ("First", "Last", "Close", "Strong")
# Glue, Village, and Banana Farm do not contribute pops, so a reading of 0 never bans them.
POP_EXEMPT = ("glue_gunner", "monkey_village", "banana_farm")
# Fixed board the network reads: one record per tower, in the order they were placed.
# 16 covers the 15-tower cap plus one tower that does not use the cap (the hero).
BOARD_SLOTS = 16
TOWER_FEATS = 13


class Tower:
    __slots__ = ("t", "slot", "tiers", "spent", "placed_round", "pops", "pops_spent", "pops_round", "step", "merged", "merge_in",
                 "sel_fails", "skip_until", "opening", "t5_round", "t5_step", "upg_steps", "target", "target_mismatch")

    def __init__(self, t, slot):
        self.t = t
        self.slot = slot
        self.tiers = [0, 0, 0]
        self.spent = 0            # money put into this tower so far (purchase + upgrades)
        self.placed_round = 0
        self.pops = None          # last pop count read from the game (None = never sampled)
        self.pops_spent = 0       # `spent` at the time of that reading
        self.pops_round = 0
        self.step = 0             # index of the env step that bought it (to find its transition in the replay buffer)
        self.merged = [False, False, False]   # Beast Handler: this path's beast was merged away (its power moved on)
        self.merge_in = [0, 0, 0]             # Beast Handler: power received from merged-in beasts, per path
        self.sel_fails = 0                    # clicks on it in a row that selected nothing (a tower the mouse can not reach)
        self.skip_until = 0                   # no upgrades are offered for it before this round (see note_select_fail)
        self.opening = False                  # bought before the first round was started (the opening of the game)
        self.t5_round = None                  # the round in which one of its paths reached tier 5 (None = never)
        self.t5_step = 0                      # index of the env step of that upgrade (kept so an old replay can still find it)
        self.upg_steps = []                   # env steps of the upgrades bought on this tower
        self.target = 0                       # index into TARGET_ORDER; a new tower starts on First
        self.target_mismatch = None           # set when the pop check reads a different targeting than this


class Knowledge:
    """Things the bot figures out about the game and remembers across episodes AND restarts."""
    KEYS = ("place_cost", "slot_fail", "type_streak", "disabled", "upg_cost", "upg_fail",
            "slot_eff", "type_eff", "path_eff", "build_eff", "type_last_game", "games", "click_dy", "slot_dead", "space_off", "open_rec", "open_exact", "path_closed", "hero_eff", "combo_eff",
            "action_visits", "glue_rec", "glue_base", "hero_trained",
            "placement_bans", "open_dud", "score_log")

    def __init__(self, path=None):
        self.path = path
        self.place_cost = {}     # tower name -> measured price
        self.slot_fail = {}      # "name|slot" -> failed placements with nothing nearby
        self.type_streak = {}    # tower name -> consecutive blameless placement failures
        self.disabled = {}       # tower name -> why it was switched off
        self.upg_cost = {}       # "name|path|tier" -> measured price
        self.upg_fail = {}       # "name|path|tier" -> [fail count, highest money it failed at]
        # what the pop counters taught us: smoothed pops per $1000 spent per round owned, plus sample count
        self.slot_eff = {}       # "name|slot" -> [eff, n]
        self.type_eff = {}       # name -> [eff, n]
        self.path_eff = {}       # "name|path" -> [eff, n]   (towers that use that upgrade path)
        # the exact upgrade, crosspath included: "name|2-0-4" (top-middle-bottom) -> [eff, n]
        self.build_eff = {}
        # tower + spot + upgrade path as ONE value: "name|slot|path" (path = the tower's main path 0/1/2, "-" = never upgraded) -> [eff, n]
        self.combo_eff = {}
        self.type_last_game = {}  # tower name -> number of the last game it was bought (or tried) in
        self.games = {}          # {"n": games started so far, across restarts}
        self.click_dy = {}       # "name|slot" -> how many px above the slot point the click must land to select that tower
        self.space_off = {}      # "slot" -> [dx, dy] click offset that placed a tower on that tower space
        self.path_closed = {}    # "name|slot|path" -> refusals of that path's first upgrade with the money in hand (a Beast Handler's
        #                          water path with no water in range of that slot: never tried there again)
        self.hero_eff = {}       # "slot" -> [Silas's share of the board's pops when he stood there, games]
        self.slot_dead = {}      # "slot" -> games in which two different tower types were both refused there (3 = never offered again)
        # The opening (everything bought before the first round starts) judged by what came of it: did the game get past the
        # first rounds? "name|slot" and "name|slot+name|slot" (the two sorted by name) -> [games that got past them, games].
        self.open_rec = {}
        # Whole openings (every tower bought before the first round, with its slot): "a|1+b|2" -> [games that got past, games].
        # One that has lost and never once got past is not played again (BuildModel.opening_blocked).
        self.open_exact = {}
        self.action_visits = {}   # {"n": action count, "counts": {"action index": times tried on this map}}
        self.glue_rec = {}        # "slot|path" -> {n, rounds, past} for on-track glues of that shape
        self.glue_base = {}       # {n, rounds, past} over every finished game, glue or not
        self.hero_trained = ""    # which hero's scores this brain has been learning
        # "name|slot" -> {n, ...}: that tower type is banned from that exact slot after ending a game on 0 pops.
        self.placement_bans = {}
        # Startup key -> {n, start, after}. A startup is the towers bought before the first round
        # (the same "name|slot" set as open_exact; an empty board is "none"). It is recorded when
        # lives after that first round differ from the lives the game started with.
        self.open_dud = {}
        self.score_log = []       # recent game totals, oldest first, so a display can show how the scores moved
        if path and os.path.exists(path):
            self.load()

    def load(self):
        with open(self.path, "r", encoding="utf-8") as f:
            d = json.load(f)
        for k in self.KEYS:
            if k == "hero_trained":
                v = d.get(k, "")
                setattr(self, k, v if isinstance(v, str) else "")
            elif k == "score_log":
                v = d.get(k, [])
                setattr(self, k, v if isinstance(v, list) else [])
            else:
                setattr(self, k, d.get(k, {}))
        if "open_rec" not in d or "open_exact" not in d:     # first start with this feature: rebuild from the run's own log
            try:
                rec, exact = openbook.rebuild_from_log(os.path.join(os.path.dirname(self.path), "train.log"))
                if "open_rec" not in d:
                    self.open_rec = rec
                self.open_exact = exact
            except Exception as e:      # (a log that cannot be read just means an empty record)
                logging.getLogger("env").warning("could not rebuild the opening record from the log: %s", e)

    def note_score(self, row):
        """Remember one finished game's score. The list stays short so the file does not grow without limit."""
        log = self.score_log if isinstance(self.score_log, list) else []
        log.append(row)
        self.score_log = log[-40:]

    def save(self):
        if not self.path:
            return
        d = {k: getattr(self, k) for k in self.KEYS}
        tmp = self.path + ".tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(d, f, indent=1)
        os.replace(tmp, self.path)


class BuildModel:
    def __init__(self, cfg, knowledge, rng):
        self.cfg = cfg
        self.k = knowledge
        self.rng = rng
        g = cfg["game"]
        ep = cfg["episode"]
        self.towers_cfg = cfg["towers"]
        self.T = len(self.towers_cfg)
        self.slots = [tuple(s) for s in cfg["slots"]]
        self.n_slots = len(self.slots)
        # spots that do not work on THIS screen (the ghost tower showed red there when the shared spots were checked): they keep their
        # number, so the action space is the same on every PC, but this PC never offers them
        self.slot_off = {int(i) for i in (cfg.get("slot_off") or []) if 0 <= int(i) < self.n_slots}
        # slot kinds: "land" (default) or "water" (naval towers only). cfg["slot_kinds"] runs parallel to cfg["slots"].
        kinds = list(cfg.get("slot_kinds") or [])
        self.slot_kind = (kinds + ["land"] * self.n_slots)[: self.n_slots]
        # clearance per slot (0-8 free grid cells around it, see slotscan.room_around); towers marked "big" only go on slots
        # with at least big_min_room. No data (an old map) = no restriction.
        self.slot_room = list(cfg.get("slot_room") or [])
        self.big_min_room = int(ep.get("big_min_room", 8))
        self.early_loss_rounds = int(ep.get("early_loss_rounds", 2))        # a game lost with at most this many rounds finished ...
        self.early_loss_factor = float(ep.get("early_loss_factor", 0.25))   # ... teaches its spots only this fraction of their pops
        # The opening is judged on its own (see Knowledge.open_rec): a game "gets past" its opening with more than
        # early_loss_rounds rounds finished.
        self.open_prior_n = float(ep.get("opening_prior_n", 2.0))           # an unseen opening starts at 50%, worth this many games
        self.open_explore_prob = float(ep.get("opening_explore_prob", 0.12))   # chance to try a spot with little evidence instead
        self.open_repeat_limit = int(ep.get("opening_repeat_limit", 1))     # a whole opening that lost this often and never got past: never again
        self.open_min_tries = int(ep.get("opening_min_tries", 3))           # fewer games than this = still worth a try ...
        self.open_bad_rate = float(ep.get("opening_bad_rate", 0.3))         # ... unless it already looks this bad
        # "spaces" maps (One Two Tree): slot_gate[s] = rounds that must be played before slot s is open (None = always open),
        # slot_cat[s] = the tower class it takes (None = any; "water_only" = naval towers). Both parallel to cfg["slots"].
        self.slot_gate = (list(cfg.get("slot_gate") or []) + [None] * self.n_slots)[: self.n_slots]
        self.slot_cat = (list(cfg.get("slot_cat") or []) + [None] * self.n_slots)[: self.n_slots]
        # slots found by the big-tower scan (campaign.stage_overrides): only towers marked "big" (not the Banana Farm) go there
        self.slot_big = [bool(b) for b in (list(cfg.get("slot_big") or []) + [False] * self.n_slots)[: self.n_slots]]
        # tower-specific scan (campaign.sandbox_tower_scan): where each scanned tower's real ghost fitted. A tower with an entry is
        # offered on those slots only; a tower without one (never refused yet) on every slot as before.
        self.slot_allow = {n: set(int(i) for i in idx) for n, idx in (cfg.get("slot_allow") or {}).items()}
        # tower types refused somewhere (this session, or in an earlier one: knowledge.slot_fail) - each is due a scan of its own
        self.failed_types = {str(key).rsplit("|", 1)[0] for key in self.k.slot_fail}
        self.first_round = int(g.get("first_round", 1))
        # The mode picks the round list. Test, and every mode except Alternate Bloons Rounds, uses the standard list.
        from .rounds import set_for_mode
        mode_id = str(g.get("mode_id") or "")
        named = str(g.get("round_set") or "")
        if mode_id:
            self.round_set = set_for_mode(mode_id)
        elif named in ("standard", "alt"):
            self.round_set = named
        elif bool(g.get("round_alt")) or "Alternate Bloons" in str(g.get("label") or ""):
            self.round_set = "alt"
        else:
            self.round_set = "standard"
        self.round_alt = self.round_set == "alt"
        # modes like Primary Only / Military Only / Magic Monkeys Only: only these tower names may be bought
        allowed = cfg.get("allowed_towers")
        self.allowed = set(allowed) if allowed else None
        # actions: START, BUY x T, UPGRADE x 3T, MERGE, then (new, at the END so every older action keeps its number) TARGET x T:
        # "cycle the targeting of every tower of that type". obs: 7 + 5 per type, then one targeting feature per type,
        # then one flag per special bloon in the round it is about to start.
        tcfg = cfg.get("targeting") or {}
        self.n_target = self.T if tcfg.get("enabled", True) else 0
        self.targets_per_round = int(tcfg.get("per_round", 2))
        self.MERGE = 1 + 4 * self.T
        self.TARGET0 = 2 + 4 * self.T
        self.SLOT0 = 2 + 4 * self.T + self.n_target          # where the slot actions start (the layout before them is unchanged)
        # The network picks the SLOT too: one action per (tower type, slot) - "buy tower t on slot s" - appended AFTER every older
        # action, so an older brain keeps every action number. Each pair has its own output, i.e. one value for the tower on that
        # slot. Off (the old way: the net picks the type, BuildModel.pick_slot picks the spot) with episode.net_picks_slot False.
        self.slot_pick = bool(ep.get("net_picks_slot", True)) and self.n_slots > 0
        self.n_actions = self.SLOT0 + (self.T * self.n_slots if self.slot_pick else 0)
        from .rounds import N_THREATS
        self.n_threat = N_THREATS
        # The per-tower board is appended after the bloon flags, so an older brain keeps every input it had.
        # Each record is one tower: where it stands, its pops, what it cost, the round it was placed,
        # its targeting, and its three upgrade paths. Empty slots stay zero.
        self.board_slots = BOARD_SLOTS
        self.tower_feats = TOWER_FEATS
        self.board_dim = BOARD_SLOTS * TOWER_FEATS
        self.obs_dim = 7 + 5 * self.T + self.n_target + self.n_threat + self.board_dim
        self.max_round = g["max_round"]
        self.start_lives = g["start_lives"]
        self.cost_mult = g["cost_mult"]
        self.price_table = False        # the real game turns this on (enable_price_table); the simulator keeps its own prices
        self.max_tier = min(5, g["max_tier"])
        self.limit = ep["max_actions_per_round"]
        # Deflation: no cash ever comes in, so everything is bought BEFORE the first round - START stays masked until
        # nothing affordable is left (capped, so failing guesses can not loop for ever).
        self.spend_all = bool(g.get("spend_all_first", False))
        self.first_limit = int(ep.get("max_actions_first_round", 200))
        self.explore_prob = ep["slot_explore_prob"]
        self.explore_top = ep["slot_explore_top"]
        self.min_upg_money = ep["min_upgrade_money"]
        self.tier5_min = ep.get("tier5_min_price", 8000)
        self.tier5_mult = ep.get("tier5_prev_mult", 4.0)
        self.force_spend = ep.get("force_spend", True)                  # bank covers an upgrade -> buy the priciest one
        self.force_min_towers = ep.get("force_spend_min_towers", 15)    # ...but only once the board is built out
        self.must_have_max_fails = int(ep.get("must_have_max_fails", 6))   # refused attempts before a must-have upgrade is dropped
        self.force_needs_all = ep.get("force_spend_needs_all", True)    # ...and only when the bank covers EVERY upgrade on offer
        # (Also: on a board that is not built out yet, the spend rule applies only when the agent CHOSE to start the round while the
        # bank covers every upgrade on offer - see forced_upgrade(declined=True) and train.run_episode. Seen live: 14 rounds of
        # nothing but START with 7 of 15 towers and the bank growing from $267 to $5,032 - the net prefers START, it pays +1.)
        self.hero_explore_prob = float(ep.get("hero_explore_prob", 0.3))   # chance to try a spot Silas has not stood on yet
        self.hero_pool = int(ep.get("hero_pool", 8))                       # ... among the best-looking spots (by what the towers popped there)
        self.hero_alpha = float(ep.get("hero_alpha", 0.4))
        # hard cap on how many towers the bot buys per game (the hero is not counted); 0 = no cap
        self.max_towers = int(ep.get("max_towers", 15))
        # new-type trial: by `trial_by` the board must hold a tower type that was not bought in the last `trial_gap` games
        self.trial_on = bool(ep.get("trial_new_type", True))
        self.trial_gap = int(ep.get("trial_gap_games", 10))
        self.trial_from = int(ep.get("trial_from_round", 14))          # from here on the bot saves for it
        self.trial_by = int(ep.get("trial_by_round", 20))
        self.trial_give_up = int(ep.get("trial_give_up_round", 30))    # still not bought by here: forget it this game
        self.trial_max_price = int(ep.get("trial_max_price", 3000))    # only types it can plausibly afford by then are forced
        self.trial_max_fails = int(ep.get("trial_max_fails", 3))       # refused placements before the trial is dropped
        self.trial_exclude = set(ep.get("trial_exclude", []))   # types never to pick (empty: any type may be)
        self.neighbor_px = ep["neighbor_px"]
        self.reset()

    # ------------------------------------------------------------------ episode state
    def reset(self):
        self.towers = []
        self.taken = set()
        self.ep_bad = set()          # (t, slot) pairs that failed this episode only
        self.ep_fail_types = {}      # slot -> tower types refused there this episode
        self.ep_dead = set(self.slot_off)   # slots that refused two different types this episode (+ the ones off on this screen): not offered again this game
        self.gate_block = {}         # gated slot -> the round count at which a placement there was refused (not retried that round)
        self.actions_since_start = 0
        self.target_cycles = [0] * self.T     # times the targeting of each type was cycled this game
        self.targets_this_round = 0
        self.phase_fails = 0         # failed upgrade guesses since the last round start
        self.key_fails = {}          # (slot, path) -> refused upgrades of that very upgrade since the last round start
        self.place_fails_phase = 0   # refused placements since the last round start (see place_capped)
        self.limit_place_fails = False   # the real game turns this on: a build phase ends after PLACE_FAILS_PER_PHASE refusals
        self.round_now = 0           # set by the env: rounds finished so far
        self.last_pops_report = ""
        self.hold_spending = False   # True while the bot is saving up for the hero (only START is allowed)
        self.started = False         # True once the first round has been started
        self.bad_merge = set()       # (donor slot, recipient slot, path) the game refused this episode
        self.stood = {}              # slot -> (x, y) where the tower actually stands, when the click had to move off the spot
        self.game_no = 0
        self.fresh = set()           # tower names not bought in the last `trial_gap` games (set by begin_game)
        self.trial_t = None          # the type the bot will be made to buy if it has not tried a fresh one on its own
        self.trial_done = True       # no trial until begin_game() sets one up
        self.trial_active = False    # True while the bot is saving for / buying the trial tower
        self.trial_fails = 0
        self.trial_placed = None     # name of the fresh type that satisfied the trial (shown in the note)
        self.trial_upgrades = 0      # upgrades bought on it so far this game (they earn a small bonus)
        self.trial_dropped = False
        self.reserved_slot = None    # the spot kept free for the trial tower (a water spot for a Buccaneer, ...)

    # ------------------------------------------------------------------ new-type trial
    def _episode_history(self):
        """(episodes logged, {tower name: last episode whose final board had it}) from episodes.csv next to knowledge.json,
        or None when there is no such file (a test, a brand new run)."""
        path = getattr(self.k, "path", None)
        if not path:
            return None
        csv_path = os.path.join(os.path.dirname(path), "episodes.csv")
        if not os.path.exists(csv_path):
            return None
        rows, last = 0, {}
        try:
            with open(csv_path, newline="", encoding="utf-8") as fh:
                for row in csv.DictReader(fh):
                    rows += 1
                    for tw in (row.get("towers") or "").split():
                        last[tw.split("@")[0]] = rows
        except Exception as e:
            logging.getLogger("env").warning("could not read the episode history (%s) - guessing which types were used", e)
            return None
        return (rows, last) if rows else None

    def begin_game(self):
        """Call once per game, after reset(): counts the game and picks this game's trial tower - a type that was not
        bought in the last `trial_gap` games, so the bot gets to find out whether it likes it."""
        last = self.k.type_last_game
        seeded = int(self.k.games.get("seeded", 0))
        if seeded < 2:
            hist = self._episode_history()
            if hist:
                # exact history: game numbers become episode numbers, and a type was last used in the last episode that
                # ended with it on the board (the earlier guess marked every type ever bought as "used last game")
                rows, ep_last = hist
                recorded = {nm: v for nm, v in last.items() if v >= 2}    # bought since the guess: in games not logged yet
                last.clear()
                known = {self.name(t) for t in range(self.T)}
                for nm, e in ep_last.items():
                    if nm in known:
                        last[nm] = e
                for nm in recorded:
                    last[nm] = rows
                self.k.games["n"] = rows
                self.k.games["seeded"] = 2
                logging.getLogger("env").info("trial history rebuilt from episodes.csv (%d games): %s", rows, ", ".join(
                    "%s %d ago" % (nm, rows + 1 - v) for nm, v in sorted(last.items(), key=lambda x: x[1])[:6]))
            elif not seeded:
                # first game with this memory: nothing says which towers were used before, but every type with a measured
                # price (or pop record) has been bought at some point - count those as "just used", so the first thing it
                # buys is not mistaken for a type it had not touched for ten games
                self.k.games["seeded"] = 1
                known = {self.name(t) for t in range(self.T)}
                for nm in list(self.k.place_cost) + list(self.k.type_eff):
                    if nm in known:
                        last.setdefault(nm, int(self.k.games.get("n", 0)))
        n = int(self.k.games.get("n", 0)) + 1
        self.k.games["n"] = n
        self.game_no = n
        self.fresh = {self.name(t) for t in range(self.T)
                      if self.usable(t) and n - last.get(self.name(t), -10 ** 9) > self.trial_gap}
        self.trial_t, self.trial_done, self.trial_active, self.trial_fails = None, True, False, 0
        self.trial_placed, self.trial_dropped, self.trial_upgrades = None, False, 0
        if not self.trial_on or not self.fresh:
            return
        cands = [t for t in range(self.T)
                 if self.name(t) in self.fresh and self.place_cost(t) <= self.trial_max_price and self.free_slots(t)
                 and self.name(t) not in self.trial_exclude
                 and not self.towers_cfg[t].get("once")]            # a hero is bought by choice, never as the forced trial
        if not cands:
            return
        oldest = min(last.get(self.name(t), -10 ** 9) for t in cands)       # never bought beats long ago
        pool = [t for t in cands if last.get(self.name(t), -10 ** 9) == oldest]
        self.trial_t = int(self.rng.choice(pool))
        self.trial_done = False
        self._reserve_for_trial()
        logging.getLogger("env").info("new-type trial: a type not bought in the last %d games must be on the board by round %d - "
                                      "if the bot picks none itself it is made to buy %s (slot %s is kept free for it)",
                                      self.trial_gap, self.trial_by, self.name(self.trial_t), self.reserved_slot)

    def _reserve_for_trial(self):
        """Keep one slot the trial tower can really use free of everything else (the 2 water spots of a map go to subs
        fast: a Buccaneer would find none). The trial tower itself takes the best spot that is free when it is bought.
        Refreshed whenever the kept slot stops being usable."""
        ranked = sorted(self.free_slots(self.trial_t), key=lambda s: -self.slot_score(self.trial_t, s))
        self.reserved_slot = ranked[-1] if ranked else None      # the least wanted spot: the hero and the rest keep the good ones

    def in_trial_zone(self, s):
        """The slot kept for the trial tower and the ones right next to it (a neighbour could block the placement)."""
        if not self.trial_pending() or self.reserved_slot is None:
            return False
        if s == self.reserved_slot:
            return True
        (x, y), (rx, ry) = self.slots[s], self.slots[self.reserved_slot]
        return math.hypot(x - rx, y - ry) < self.neighbor_px

    def trial_pending(self):
        return self.trial_t is not None and not self.trial_done

    def update_trial(self, rounds):
        """Called every step with the rounds finished so far: switches the 'save for the trial tower' mode on and off."""
        self.trial_active = False
        if not self.trial_pending() or self.hold_spending:
            return                          # nothing to do, or the hero comes first
        t = self.trial_t
        why = None
        if not self.usable(t) or not self.free_slots(t):
            why = "it can not be placed any more"
        elif rounds >= self.trial_give_up:
            why = "round %d and still not bought" % rounds
        elif self.reserved_slot is None or self.reserved_slot not in self.free_slots(t):
            self._reserve_for_trial()           # the kept slot failed or went away: keep another one
        if why:
            self.trial_done = True
            self.trial_dropped = True
            logging.getLogger("env").warning("new-type trial dropped (%s): %s", self.name(t), why)
        elif rounds >= self.trial_from:
            self.trial_active = True

    def forced_trial(self, money):
        """The trial tower's BUY action once the bot is in trial mode and can pay for it, else None."""
        if not self.trial_active or self.hold_spending or self.actions_since_start >= self.cur_limit():
            return None
        return 1 + self.trial_t if self.can_place(self.trial_t, money) else None

    def _placed_count(self):
        """Towers that count toward the cap. A hero (once) does not: the only limit on him is that one is already down."""
        return sum(1 for tw in self.towers if not self.towers_cfg[tw.t].get("once"))

    def _cap_ok(self, t):
        """The hard tower cap. While a trial tower is still owed, the last slot is kept for it.
        A tower marked once (the hero) can be bought a single time and does not use up a cap slot."""
        if self.towers_cfg[t].get("once") and any(tw.t == t for tw in self.towers):
            return False
        cap = self.max_towers
        if not cap or self.towers_cfg[t].get("once"):
            return True
        n = self._placed_count()
        if n >= cap:
            return False
        return not (self.trial_pending() and n >= cap - 1 and self.name(t) not in self.fresh)

    def _tower_limit(self):
        cap = self.max_towers
        if not cap:
            return self.force_min_towers
        return min(self.force_min_towers, cap - (1 if self.trial_pending() else 0))

    def cur_limit(self):
        """Build actions allowed before START is forced: the normal per-round cap, or the bigger cap for the shopping
        spree before round one of a no-income mode."""
        return self.first_limit if (self.spend_all and not self.started) else self.limit

    def name(self, t):
        return self.towers_cfg[t]["name"]

    def buy_action(self, t, s):
        """The action number of 'buy tower type t on slot s' (slot-pick mode)."""
        return self.SLOT0 + t * self.n_slots + s

    def slot_buy(self, a):
        """(t, s) for a 'buy t on slot s' action number, else None."""
        if not self.slot_pick or a < self.SLOT0:
            return None
        return divmod(int(a) - self.SLOT0, self.n_slots)

    def buy_slots(self, t):
        """The slots the network may buy tower type t on right now: every free slot of that type. Before the first round a slot that
        would complete a whole opening that has already lost and never got past the first rounds is left out (unless that leaves
        nothing), so a known losing opening is never repeated."""
        free = self.free_slots(t)
        if not self.started:
            allowed = [s for s in free if not self.opening_blocked(t, s)]
            return allowed or free
        return free

    def _mark_buy(self, m, t):
        if self.slot_pick:
            for s in self.buy_slots(t):
                m[self.buy_action(t, s)] = True
        else:
            m[1 + t] = True

    def decode(self, a):
        if a == 0:
            return ("start",)
        sb = self.slot_buy(a)
        if sb is not None:
            return ("place", sb[0], sb[1])
        if a == self.MERGE:
            return ("merge",)
        if a >= self.TARGET0:
            return ("target", a - self.TARGET0)
        if a <= self.T:
            return ("place", a - 1)
        j = a - 1 - self.T
        return ("upgrade", j // 3, j % 3)

    def describe_action(self, a):
        """One line for the control panel: what action number `a` actually does."""
        act = self.decode(int(a))
        kind = act[0]
        if kind == "start":
            return "start the round"
        if kind == "place":
            if len(act) > 2:
                return "buy %s on slot %d" % (self.name(act[1]), act[2])
            return "buy %s" % self.name(act[1])
        if kind == "upgrade":
            return "upgrade %s, path %d" % (self.name(act[1]), act[2] + 1)
        if kind == "merge":
            return "merge a beast handler"
        if kind == "target" and 0 <= act[1] < self.T:
            return "change targeting of %s" % self.name(act[1])
        return "action %d" % int(a)

    # ------------------------------------------------------------------ costs
    def place_cost(self, t):
        c = self.towers_cfg[t]
        return self.k.place_cost.get(c["name"], int(round(c["base_cost"] * self.cost_mult)))

    def place_cost_seed(self, t):
        c = self.towers_cfg[t]
        if self.price_table:
            p = prices.place_price(c["name"], self.cost_mult)
            if p is not None:
                return p
        return int(round(c["base_cost"] * self.cost_mult))

    def enable_price_table(self):
        """Use the wiki's prices (btd6ai/prices.py) instead of prices learnt from the money counter: replaces every remembered
        placement and upgrade price the table knows (those were measured and could be skewed by income), and stops the money
        counter from re-learning placement prices. Returns how many remembered values changed."""
        self.price_table = True
        n = prices.seed_knowledge(self.k, [c["name"] for c in self.towers_cfg], self.cost_mult)
        logging.getLogger("env").info("price table on: %d remembered prices replaced by the wiki's (%d towers known)", n,
                                      sum(1 for c in self.towers_cfg if prices.has(c["name"])))
        return n

    def table_knows(self, t):
        return self.price_table and prices.has(self.name(t))

    def table_upgrade(self, t, p, tier):
        """The wiki table's price of this upgrade (None: table off, or it has no price for it)."""
        if not self.price_table:
            return None
        return prices.upgrade_price(self.name(t), p, tier, self.cost_mult)

    def ukey(self, t, p, tier):
        return f"{self.name(t)}|{p}|{tier}"

    # ------------------------------------------------------------------ placement
    def usable(self, t):
        """Is tower type t allowed in this mode and not switched off by repeated failures?"""
        n = self.name(t)
        tc = self.towers_cfg[t]
        if tc.get("hero") and not tc.get("enabled", True):
            return False
        if self.allowed is not None and n not in self.allowed:
            return False
        return n not in self.k.disabled

    def wants_water(self, t):
        return bool(self.towers_cfg[t].get("water"))

    def free_slots(self, t):
        n = self.name(t)
        amphibious = bool(self.towers_cfg[t].get("amphibious"))     # Mermonkey: land or water
        kind = "water" if self.wants_water(t) else "land"
        tc = self.towers_cfg[t]
        big = bool(tc.get("big")) and bool(self.slot_room)
        need = int(tc.get("min_room", self.big_min_room))     # per-tower override (Banana Farm placed fine at 4)
        # the big-tower spots: big towers that are not income towers (a Banana Farm needs no reach and keeps to the ordinary slots)
        for_big = bool(tc.get("big")) and not tc.get("income")
        return [s for s in range(self.n_slots)
                if (amphibious or self.slot_kind[s] == kind)
                and (not self.slot_big[s] or (for_big and not amphibious))
                and (n not in self.slot_allow or s in self.slot_allow[n])
                and (not big or (s < len(self.slot_room) and self.slot_room[s] >= need))
                and s not in self.taken and (t, s) not in self.ep_bad and s not in self.ep_dead
                and self._space_ok(t, s)
                and self.k.slot_dead.get(str(s), 0) < self.SLOT_DEAD_GAMES
                and not (t != self.trial_t and self.in_trial_zone(s))      # kept for the trial tower
                and self.k.slot_fail.get(f"{n}|{s}", 0) < 2
                and f"{n}|{s}" not in self.k.placement_bans]

    def hud_rounds_done(self):
        """HUD rounds played so far (a game that starts at round 3 has played round 2 before its first action)."""
        return self.first_round - 1 + self.round_now

    def _space_ok(self, t, s):
        """A tower space of a 'spaces' map takes only its own tower class, and only once its tree has fallen."""
        gate = self.slot_gate[s]
        cat = self.slot_cat[s]
        if gate is not None and (self.hud_rounds_done() < gate or self.gate_block.get(s) == self.hud_rounds_done()):
            return False
        if cat == "water_only":
            return self.wants_water(t) or self.name(t) == "mermonkey"
        tc = self.towers_cfg[t].get("category")
        return not (cat and tc and tc != cat)

    def commit_cost(self, t):
        """What must be in the bank before this tower is offered. Usually just the place price. A tower with buy_with
        (the Heli: Quad Darts then Pursuit) is not offered until the place and those upgrades are all covered. If one of
        those upgrade prices is unknown, fall back to the place price so the tower is not hidden forever."""
        base = self.place_cost(t)
        total = base
        for p, tier in self.towers_cfg[t].get("buy_with") or ():
            for step in range(1, int(tier) + 1):
                price = self.table_upgrade(t, p, step)
                if price is None:
                    price = self.k.upg_cost.get(self.ukey(t, p, step))
                if price is None:
                    return base
                total += int(price)
        return total

    def can_place(self, t, money):
        if not self.usable(t) or not self._cap_ok(t):
            return False
        return money >= self.commit_cost(t) and bool(self.free_slots(t))

    def slot_score(self, t, s):
        """Expected pops per $1000 per round for tower type t on slot s. Spots never tried count as an average spot
        for that type (slightly favouring the hand-ordered earlier slots); measured spots are shrunk toward that."""
        n = self.name(t)
        te = self.k.type_eff.get(n)
        base = te[0] if te else 1.0
        prior = base * (1.0 - 0.015 * s)
        if self.slot_kind[s] == "water" and self.towers_cfg[t].get("amphibious"):
            # Mermonkey / Ice Monkey also stand on water. The water slots are the LAST in the list, so the late-place penalty above
            # kept them below every land slot and neither tower was ever tried there (12 buys in one run, all on land): no penalty,
            # so exploration reaches them, and the Mermonkey (x1.35 range in water) starts a little ahead. What the towers pop there
            # then decides, like everywhere else.
            prior = base * (1.1 if n == "mermonkey" else 1.0)
        if self.slot_big[s]:
            prior = base * 1.1             # picked for reach and room: no penalty for its late place in the list
        if self.slot_gate[s] is not None or self.slot_cat[s]:
            # a tower space: no penalty for its late place in the list, and it carries a buff (attack speed, discount, damage
            # or pierce) and sits right beside the lane
            prior = base * 1.25
        e = self.k.slot_eff.get(f"{n}|{s}")
        if not e:
            return prior
        return (e[1] * e[0] + prior) / (e[1] + 1)

    # ---- the opening: what was bought before the first round, and how the game went
    def _open_rate(self, key, prior=None):
        """(share of games that got past this opening, games) with an unseen opening worth `prior` (default 50%)."""
        rec = self.k.open_rec.get(key)
        ok, n = (rec[0], rec[1]) if rec else (0, 0)
        p0 = 0.5 if prior is None else prior
        return (ok + self.open_prior_n * p0) / (n + self.open_prior_n), n

    def opening_score(self, t, s):
        """How well tower type t on slot s has worked as part of an opening: its own record, and - once something is already
        standing - the record of that exact pair (the pair's record leans on the single one until it has games of its own)."""
        key = f"{self.name(t)}|{s}"
        single, _ = self._open_rate(key)
        prev = [tw for tw in self.towers if tw.opening]
        if not prev:
            return single
        rates = [self._open_rate(openbook.pair_key(f"{self.name(tw.t)}|{tw.slot}", key), prior=single)[0] for tw in prev]
        return sum(rates) / len(rates)

    def opening_key(self, extra=None):
        """The startup: every tower bought before the first round, with its slot. Order does not matter."""
        keys = [f"{self.name(tw.t)}|{tw.slot}" for tw in self.towers if tw.opening]
        if extra:
            keys.append(extra)
        if not keys:
            return ""
        return "+".join(sorted(keys))

    def opening_blocked(self, t, s):
        """True when this placement would rebuild a startup that changed the life total on round 1,
        or a whole opening that has already lost and never got past the first rounds."""
        key = self.opening_key(f"{self.name(t)}|{s}")
        if key and self.k.open_dud.get(key):
            return True
        if self.open_repeat_limit <= 0:
            return False
        rec = self.k.open_exact.get(key)
        return bool(rec) and rec[0] == 0 and rec[1] >= self.open_repeat_limit

    def note_startup_lives(self, start, after):
        """Call once the first round has been played. A life total that moved (down or up) retires that startup.

        The startup is the towers standing before that round. An empty board is stored as "none", and the
        next game is then asked to place something before it presses start, when it can afford to.
        """
        if int(start) == int(after):
            return ""
        key = self.opening_key() or "none"
        rec = dict(self.k.open_dud.get(key) or {})
        rec["n"] = int(rec.get("n", 0)) + 1
        rec["start"] = int(start)
        rec["after"] = int(after)
        self.k.open_dud[key] = rec
        from .dist.trace import note
        note("startup", key=key, start=int(start), after=int(after))
        return key

    def _pick_opening_slot(self, t, free):
        allowed = [s for s in free if not self.opening_blocked(t, s)]
        skipped = len(free) - len(allowed)
        if not allowed:                      # (never leave the bot with nowhere to put the tower)
            allowed, skipped = free, 0
        by_pops = sorted(allowed, key=lambda s: -self.slot_score(t, s))
        ranked = sorted(by_pops, key=lambda s: -self.opening_score(t, s))    # (stable: ties keep the pops order)
        pick = ranked[0]
        if self.rng.random() < self.open_explore_prob:
            fresh = []
            for s in by_pops:
                rate, n = self._open_rate(f"{self.name(t)}|{s}")
                if n < self.open_min_tries and not (n >= 2 and rate < self.open_bad_rate):
                    fresh.append(s)
            if fresh:
                pick = int(self.rng.choice(fresh[: self.explore_top]))
        rate, n = self._open_rate(f"{self.name(t)}|{pick}")
        logging.getLogger("env").info("opening: %s -> slot %d (this spot got past the opening in %.0f%% of %d games; with the "
                                      "tower(s) already down: %.0f%%)%s", self.name(t), pick, 100 * rate, n,
                                      100 * self.opening_score(t, pick),
                                      (" - %d spot(s) skipped: that exact opening already failed" % skipped) if skipped else "")
        return pick

    def pick_slot(self, t):
        free = self.free_slots(t)
        if not free:
            return None
        if not self.started:
            return self._pick_opening_slot(t, free)
        ranked = sorted(free, key=lambda s: -self.slot_score(t, s))     # stable: no data -> original slot order
        if self.rng.random() < self.explore_prob:
            return int(self.rng.choice(ranked[: self.explore_top]))
        return ranked[0]

    def learn_opening(self, lost=False):
        """End of a game: the towers bought before its first round get a point if the game got past the first rounds, singly
        and pair by pair (a pair counts the same whichever tower was bought first). A game cut short by the stop key within those rounds says nothing and is not counted.
        Returns a short line for the notes ('' if there was no opening to judge)."""
        op = [tw for tw in self.towers if tw.opening]
        got_past = self.round_now > self.early_loss_rounds
        if not op or not (lost or got_past):
            return ""
        keys = [f"{self.name(tw.t)}|{tw.slot}" for tw in op[:4]]
        rec = self.k.open_rec
        for key in keys + [openbook.pair_key(a, b) for i, a in enumerate(keys) for b in keys[i + 1:]]:
            ok, n = rec.get(key, [0, 0])
            rec[key] = [ok + (1 if got_past else 0), n + 1]
        whole = "+".join(sorted(f"{self.name(tw.t)}|{tw.slot}" for tw in op))      # the opening as a whole
        ok, n = self.k.open_exact.get(whole, [0, 0])
        self.k.open_exact[whole] = [ok + (1 if got_past else 0), n + 1]
        return " | opening %s: %s" % (" + ".join(keys), "got past it" if got_past else "lost within the first rounds")

    SELECT_FAILS_BEFORE_SKIP = 2        # unreachable this many times in a row: leave it alone for a few rounds
    SKIP_ROUNDS = 5

    def note_select_fail(self, tw):
        """The mouse could not select this tower (every click spot tried). Do not offer its upgrades again straight away: the
        old code asked for the same upgrade 23 times in a row on one Desperado. A later success resets the count."""
        tw.sel_fails += 1
        if tw.sel_fails >= self.SELECT_FAILS_BEFORE_SKIP:
            tw.skip_until = self.round_now + self.SKIP_ROUNDS
            tw.sel_fails = 0

    def note_wrong_panel(self, tw):
        """Clicking this tower's slot opened ANOTHER tower's panel (the prices on it fit nothing this tower could cost): its
        upgrades are not offered again for a few rounds - each try is a click, two panel reads and a click-off."""
        tw.skip_until = self.round_now + self.SKIP_ROUNDS
        tw.sel_fails = 0

    def note_key_fail(self, tw, p):
        k = (tw.slot, p)
        self.key_fails[k] = self.key_fails.get(k, 0) + 1

    KEY_FAILS_PER_ROUND = 2
    PLACE_FAILS_PER_PHASE = 2

    def place_capped(self):
        """Two refused placements in one build phase (between two round starts): stop trying to place towers until the next round.
        Seen live: seven refusals in a row, ~6 s each, with the bank not covering the tower - the money was gone, not the spots."""
        return self.limit_place_fails and self.place_fails_phase >= self.PLACE_FAILS_PER_PHASE

    def pop_rate(self, tw):
        """Pops per dollar this tower has delivered so far this game (None if it was never sampled)."""
        if tw.pops is None or tw.pops_spent <= 0:
            return None
        return tw.pops / tw.pops_spent

    def _tower_near(self, slot):
        x, y = self.stood.get(slot, self.slots[slot])
        for tw in self.towers:
            tx, ty = self.stood.get(tw.slot, self.slots[tw.slot])
            if math.hypot(tx - x, ty - y) < self.neighbor_px:
                return True
        return False

    def apply_place_ok(self, t, slot, cost):
        tw = Tower(t, slot)
        tw.spent = max(int(cost), int(0.25 * self.place_cost(t)))      # a free first tower still counts a little
        tw.placed_round = self.round_now
        tw.opening = not self.started
        self.towers.append(tw)
        self.taken.add(slot)
        self.actions_since_start += 1
        seed = self.place_cost_seed(t)
        if not self.table_knows(t) and 0.6 * seed <= cost <= 1.6 * seed:      # a table price is not re-learnt from the money counter
            self.k.place_cost[self.name(t)] = int(cost)
        self.k.type_streak[self.name(t)] = 0
        self.k.slot_fail.pop(f"{self.name(t)}|{slot}", None)
        if self.game_no:
            self.k.type_last_game[self.name(t)] = self.game_no
        if self.trial_pending() and self.name(t) in self.fresh:
            self.trial_done = True               # a fresh type is on the board (the trial tower or one it picked itself)
            self.trial_active = False
            self.trial_placed = self.name(t)
            logging.getLogger("env").info("new-type trial done: %s is on the board%s", self.name(t),
                                          "" if self.trial_t is None or self.name(t) == self.name(self.trial_t) else
                                          " (it counts as well as %s: any type not bought lately does)" % self.name(self.trial_t))
        from .dist.trace import note
        note("place_ok", tower=self.name(t), tower_id=len(self.towers) - 1, slot=int(slot),
             cost=int(cost), round=int(self.round_now), upgrades=list(tw.tiers))

    SLOT_DEAD_GAMES = 3

    # ------------------------------------------------------------------ the hero (Silas)
    def _slot_prior(self, s):
        """What the towers popped on slot s so far (pops per $1000 per round, n-weighted mean over tower types), None if no tower
        was ever measured there. Only used to order spots Silas has no record on."""
        tot, n = 0.0, 0
        for key, e in self.k.slot_eff.items():
            nm, _, sl = key.rpartition("|")
            if sl == str(s) and e and e[1] > 0:
                tot += e[0] * e[1]
                n += e[1]
        return tot / n if n else None

    def hero_slot_order(self):
        """(slots to try in order, why): where Silas goes. The spots he can stand on are the free ordinary land slots; they are
        ranked by what the towers popped there, and the best HERO_POOL are tried one after another (a spot he has not stood on
        yet comes first now and then: hero_explore_prob) - from then on he goes to the spot where he took the biggest share of the
        board's pops. The old rule was 'the first free slot', so his spot was never chosen."""
        pool = [s for s in range(self.n_slots)
                if s not in self.taken and not self.in_trial_zone(s) and self.slot_kind[s] == "land" and not self.slot_big[s]
                and self.slot_gate[s] is None and not self.slot_cat[s] and s not in self.ep_dead
                and self.k.slot_dead.get(str(s), 0) < self.SLOT_DEAD_GAMES]
        if not pool:
            return [], "no free spot"
        pri = {s: (self._slot_prior(s) or 0.0) for s in pool}
        top = sorted(pool, key=lambda s: (-pri[s], s))[: max(1, self.hero_pool)]
        tried = [s for s in top if self.k.hero_eff.get(str(s))]
        fresh = [s for s in top if s not in tried]
        best = sorted(tried, key=lambda s: (-self.k.hero_eff[str(s)][0], s))
        explore = bool(fresh) and (not best or self.rng.random() < self.hero_explore_prob)
        if explore:
            first, why = fresh[0], "a spot he has not stood on yet (%d of %d tried)" % (len(tried), len(top))
        else:
            first = best[0]
            why = "his best spot so far: %.0f%% of the board's pops over %d game(s)" % (
                100 * self.k.hero_eff[str(first)][0], self.k.hero_eff[str(first)][1])
        rest = [s for s in best + fresh if s != first] + [s for s in pool if s not in top]
        return [first] + rest, why

    def learn_hero(self, slot, hero_pops, placed_round, last_round, min_rounds=2):
        """End of a game: Silas's share of all the pops (his and the towers') where he stood goes into hero_eff[slot]. Returns a
        short note. Nothing is learned if his counter was never read, he stood less than min_rounds rounds, or fewer than half
        of the towers have a reading (the share would mean nothing)."""
        if slot is None or hero_pops is None or placed_round is None or last_round is None:
            return ""
        if last_round - placed_round < min_rounds:
            return ""
        read = [tw.pops for tw in self.towers if tw.pops is not None and not self.is_income(tw)]
        if not self.towers or len(read) * 2 < len([tw for tw in self.towers if not self.is_income(tw)]) or not read:
            return ""
        share = hero_pops / float(hero_pops + sum(read)) if hero_pops + sum(read) > 0 else 0.0
        key = str(slot)
        old = self.k.hero_eff.get(key)
        if old:
            n = min(old[1] + 1, 1000)
            self.k.hero_eff[key] = [round(old[0] + max(self.hero_alpha, 1.0 / n) * (share - old[0]), 4), n]
        else:
            self.k.hero_eff[key] = [round(share, 4), 1]
        from .dist.trace import note
        note("hero", slot=int(slot), pops=int(hero_pops), share=round(share, 4))
        return " | Silas@%d: %d pops, %.0f%% of the board's pops" % (slot, hero_pops, 100 * share)

    def rescan_wanted(self, scanned):
        """Tower types that were refused somewhere and have no tower-specific scan of this map yet (`scanned` = names that have
        one, or that gave up on it), sorted. Asked after every finished game."""
        known = {self.name(t) for t in range(self.T)}
        return sorted(n for n in self.failed_types if n not in set(scanned) and n in known
                      and (self.allowed is None or n in self.allowed))      # (a tower this mode does not allow is never bought)

    def apply_place_fail(self, t, slot):
        self.actions_since_start += 1
        self.place_fails_phase += 1
        from .dist.trace import note
        note("place_fail", tower=self.name(t), slot=int(slot))
        gate = self.slot_gate[slot]
        if gate is not None:
            # A tower space whose tree may simply not have fallen yet: leave it alone for the rest of this round. Only a
            # refusal after it should certainly be open is blamed on the tower type / the spot.
            self.gate_block[slot] = self.hud_rounds_done()
            if self.hud_rounds_done() <= gate:
                return
        self.ep_bad.add((t, slot))
        self.failed_types.add(self.name(t))
        # A spot that refuses two DIFFERENT towers in one game is itself unusable (seen live on One Two Tree: slot 1 sits on a
        # sign post, and since the hero stands near it the failure was never blamed on the spot, so every game spent a try on
        # each tower type there). Drop it for this game, and for good once it has happened in three games.
        ft = self.ep_fail_types.setdefault(slot, set())
        ft.add(t)
        if len(ft) == 2:
            self.ep_dead.add(slot)
            self.k.slot_dead[str(slot)] = self.k.slot_dead.get(str(slot), 0) + 1
        if self.trial_pending() and t == self.trial_t:
            self.trial_fails += 1
            if self.game_no:
                self.k.type_last_game[self.name(t)] = self.game_no     # it was tried: someone else gets the next trial
            if self.trial_fails >= self.trial_max_fails:
                self.trial_done, self.trial_active, self.trial_dropped = True, False, True
                logging.getLogger("env").warning("new-type trial dropped (%s): placing it failed %d times",
                                                 self.name(t), self.trial_fails)
        if self._tower_near(slot):
            return  # probably blocked by a neighbour this episode - don't blame the spot or the hotkey
        n = self.name(t)
        key = f"{n}|{slot}"
        self.k.slot_fail[key] = self.k.slot_fail.get(key, 0) + 1
        self.k.type_streak[n] = self.k.type_streak.get(n, 0) + 1
        if self.k.type_streak[n] >= 8 and n not in self.k.disabled:
            self.k.disabled[n] = "8 failed placements in a row - wrong hotkey, or not unlocked?"

    # ------------------------------------------------------------------ upgrades
    def path_closed(self, tw, p):
        """True for a tower whose path p needs something the slot lacks (Beast Handler top path: water in range) and which was
        already refused that path's first upgrade here with the money in hand."""
        return (self.towers_cfg[tw.t].get("water_path") == p and tw.tiers[p] == 0
                and self.k.path_closed.get("%s|%d|%d" % (self.name(tw.t), tw.slot, p), 0) >= 1)

    def _legal_next(self, tw, p):
        if self.towers_cfg[tw.t].get("no_upgrade"):
            return False
        nt = tw.tiers[p] + 1
        if nt > self.max_tier:
            return False
        if self.path_closed(tw, p):
            return False
        new = list(tw.tiers)
        new[p] = nt
        s = sorted(new, reverse=True)
        if s[2] > 0 or s[1] > 2:          # BTD6: max two paths used, only one may pass tier 2
            return False
        if nt == 5 and any(o is not tw and o.t == tw.t and o.tiers[p] == 5 for o in self.towers):
            return False                    # only one of each tier-5 upgrade at a time
        need = int(self.towers_cfg[tw.t].get("tier5_others", 0))
        if nt == 5 and need and sum(1 for o in self.towers if o is not tw and o.t == tw.t and o.tiers[p] >= 4) < need:
            return False                    # Beast Handler: tier 5 needs 3 OTHER handlers already at tier 4 on the same path
        return True

    def _needs(self, tw, p):
        """True while this tower still lacks a must-have upgrade on path p (Heli Pilot: the top path to tier 2 = Pursuit)."""
        return any(pp == p and tw.tiers[p] < tier for pp, tier in self.towers_cfg[tw.t].get("must_have", ()))

    HOVER_OFFSETS = ((0, 0), (36, 0), (0, 36), (-36, 0), (0, -36))

    def hover_point(self, i):
        """Where the mouse should be during a round, step i: bananas only count once the cursor has been over them, so the
        mouse sits on a Banana Farm (towers marked "hover") and wiggles a little around it to catch the crates that drop
        next to it; with several farms it moves on to the next one after each wiggle. None when there is no farm."""
        farms = [tw for tw in self.towers if self.towers_cfg[tw.t].get("hover")]
        if not farms:
            return None
        tw = farms[(i // len(self.HOVER_OFFSETS)) % len(farms)]
        (x, y), (dx, dy) = self.stood.get(tw.slot, self.slots[tw.slot]), self.HOVER_OFFSETS[i % len(self.HOVER_OFFSETS)]
        return x + dx, y + dy

    def priority_upgrade(self):
        """(t, p, tower) of the upgrade a tower must get before anything else is bought, or None. A Heli Pilot follows the mouse
        (so it does nothing useful) until the two top-path upgrades unlock Pursuit; after it is placed those two come first.
        Given up on after must_have_max_fails refused attempts, so a broken upgrade can not freeze all buying."""
        for tw in self.towers:
            for p, tier in self.towers_cfg[tw.t].get("must_have", ()):
                if tw.tiers[p] >= tier or not self._legal_next(tw, p):
                    continue
                fails = self.k.upg_fail.get(self.ukey(tw.t, p, tw.tiers[p] + 1), [0, 0])[0]
                if fails < self.must_have_max_fails:
                    return tw.t, p, self.upgrade_target(tw.t, p)
        return None

    def forced_priority(self, money):
        """Action id of the must-have upgrade as soon as the bank covers it, else None (the mask keeps everything else off)."""
        if self.hold_spending or self.actions_since_start >= self.cur_limit():
            return None
        pr = self.priority_upgrade()
        if pr is None:
            return None
        t, p, tw = pr
        return 1 + self.T + 3 * t + p if self.upgrade_money_ok(t, p, tw, money) else None

    def upgrade_target(self, t, p):
        best = None
        for tw in self.towers:
            if tw.t != t or not self._legal_next(tw, p) or tw.skip_until > self.round_now:
                continue
            rate = self.pop_rate(tw)
            # a tower that still lacks a must-have upgrade goes first; then focus fire (continue the most advanced tower on
            # this path); among equals prefer whichever tower is actually popping the most per dollar
            key = (self._needs(tw, p), tw.tiers[p], rate if rate is not None else 0.0, sum(tw.tiers))
            if best is None or key > best[0]:
                best = (key, tw)
        return best[1] if best else None

    def _upgrade_price(self, t, p, tw):
        """(price, known): the remembered price of the next upgrade on this path, else the lowest price it can have."""
        tier = tw.tiers[p] + 1
        key = self.ukey(t, p, tier)
        c = self.k.upg_cost.get(key)
        if c is not None:
            return c, True
        # price unknown: it must at least exceed the (known) price of the previous tier on this path
        floor = self.min_upg_money
        prev = self.k.upg_cost.get(self.ukey(t, p, tier - 1)) if tier > 1 else None
        if prev is not None:
            floor = max(floor, prev + 1)
        f = self.k.upg_fail.get(key)
        if f:
            # The cost is above where it last failed (every upgrade is unlocked). With a small bank creep up $1 at a time
            # (money is tight, buy the moment it is affordable). From $2,000 up ask for a 20% bigger bank before trying
            # again: late-game banks grow by thousands a round, so creeping probed (and failed) every round for 40 rounds -
            # 74 refused upgrades in one 84-round game.
            floor = max(floor, f[1] + 1, int(f[1] * 1.2) + 1 if f[1] >= 2000 else 0)
        if tier >= 5:                      # big-ticket upgrades: don't even try until the money is plausible
            floor = max(floor, self.tier5_min)
            if prev is not None:
                floor = max(floor, int(prev * self.tier5_mult))
        if tier >= 2 and self.price_table and self.table_knows(t):
            # The wiki knows this tower but not this tier. A tier-2 upgrade is not a $100 guess: opening the
            # panel to find out takes several seconds, and a short bank (seen: $143 against a Skywarden tier 3)
            # was spent clicking upgrades the game refused.
            floor = max(floor, self.place_cost(t))
        return floor, False

    def upgrade_money_ok(self, t, p, tw, money):
        price, known = self._upgrade_price(t, p, tw)
        if known:
            if self.price_table and self.key_fails.get((tw.slot, p), 0) >= self.KEY_FAILS_PER_ROUND:
                return False               # a table price is never dropped on a refusal, so cap how often one upgrade is retried
            return money >= price
        if self.phase_fails >= 2:
            return False                   # already guessed wrong twice this build phase - wait for more money
        return money >= price

    def build_complete(self):
        """True once there is nothing left to place: the tower cap is reached or no type has a free slot."""
        if self._placed_count() >= self._tower_limit():
            return True
        return not any(self.usable(t) and self.free_slots(t) and self._cap_ok(t) for t in range(self.T))

    def forced_upgrade(self, money, declined=False):
        """Action id of the upgrade the spend rule forces right now, or None. The rule only fires once the board is built
        out AND the bank covers every upgrade that is on offer (the next step on every path of every tower type); it
        then buys the most expensive of them. Until the bank covers all of them the agent chooses freely - it may save
        for a big upgrade instead of being pushed into a cheaper one (the net itself prefers START: it pays +1).
        `declined` = the agent just chose to start the round: then the rule also applies on a board that is not built out
        (fewer than the cap of towers is fine) - but only because the bank covers EVERY upgrade on offer and it still did not
        buy one. A bank that merely could buy another tower never forces anything."""
        if not self.force_spend or self.hold_spending or self.trial_active or self.actions_since_start >= self.cur_limit():
            return None
        if self.priority_upgrade() is not None:
            return None                    # a must-have upgrade is still owed: forced_priority handles it
        if not declined and not self.build_complete():
            return None
        if declined and not self.force_needs_all:
            return None                    # (the 'bank covers every offer' condition is what makes a declined buy forceable)
        offers = []
        for t in range(self.T):
            for p in range(3):
                tw = self.upgrade_target(t, p)
                if tw is None:
                    continue
                price, known = self._upgrade_price(t, p, tw)
                offers.append((price, known, t, p, tw))
        if not offers:
            return None
        if self.force_needs_all and money < max(o[0] for o in offers):
            return None                    # something on the board is still out of reach: no forcing
        best = None
        for price, known, t, p, tw in offers:
            if not self.upgrade_money_ok(t, p, tw, money):
                continue
            if not known and price <= self.min_upg_money:
                continue               # a blind guess with nothing to go on: leave that to the agent's exploration
            key = (price, -t, -p)
            if best is None or key > best[0]:
                best = (key, 1 + self.T + 3 * t + p)
        return None if best is None else best[1]

    def trial_bonus(self, tw, rw):
        """Small extra reward for upgrading this game's new-type trial tower (`rw` = the reward config): the first
        trial_upgrade_bonus_max upgrades of it. Counted here, so call it once per bought upgrade."""
        if not self.trial_placed or self.name(tw.t) != self.trial_placed:
            return 0.0
        if self.trial_upgrades >= int(rw.get("trial_upgrade_bonus_max", 0)):
            return 0.0
        self.trial_upgrades += 1
        return float(rw.get("trial_upgrade_bonus", 0.0))

    def tier_bonus(self, tw, p, rw):
        """Reward for the upgrade that was just bought on path p of `tw` (call it after apply_upgrade_ok, once per bought
        upgrade): `tier4_bonus` when it took the path to tier 4, `tier5_bonus` when it took it to tier 5, else 0."""
        tier = tw.tiers[p]
        if tier == 4:
            return float(rw.get("tier4_bonus", 0.0))
        if tier == 5:
            return float(rw.get("tier5_bonus", 0.0))
        return 0.0

    def apply_upgrade_ok(self, tw, p, cost):
        key = self.ukey(tw.t, p, tw.tiers[p] + 1)
        tw.tiers[p] += 1
        if tw.tiers[p] == 5:
            tw.t5_round = self.round_now
        tw.spent += max(int(cost), 0)
        self.actions_since_start += 1
        if cost > 0 and self.table_upgrade(tw.t, p, tw.tiers[p]) is None:      # a table price is never re-measured: income skews a money drop
            self.k.upg_cost[key] = int(cost)
        self.k.upg_fail.pop(key, None)
        tw.merged[p] = False         # upgrading a handler whose beast was merged away gives it a fresh beast
        from .dist.trace import note
        note("upgrade_ok", tower=self.name(tw.t), slot=int(tw.slot), path=int(p),
             tier=int(tw.tiers[p]), cost=int(cost), upgrades=list(tw.tiers))

    # ------------------------------------------------------------------ Beast Handler merging
    def beast_power(self, tw, p):
        if tw.tiers[p] <= 0 or tw.merged[p]:
            return 0
        return BEAST_BASE[min(5, tw.tiers[p])] + tw.merge_in[p]

    def merge_pairs(self):
        """Every merge the Beast Handler rules allow right now, best first: (donor, recipient, path). The recipient with
        the highest tier comes first, then the biggest donor beast that still fits under its power cap."""
        hs = [tw for tw in self.towers if self.name(tw.t) == MERGER]
        out = []
        if len(hs) < 2:
            return out
        for p in range(3):
            for r in hs:
                tr = r.tiers[p]
                if tr < 2 or r.merged[p]:
                    continue
                room = BEAST_MAX[min(5, tr)] - self.beast_power(r, p)
                for d in hs:
                    if d is r or d.tiers[p] < 1 or d.merged[p] or d.tiers[p] > tr:
                        continue
                    if tr >= 5 and d.tiers[p] >= 5:
                        continue
                    if (d.slot, r.slot, p) in self.bad_merge:
                        continue
                    pw = self.beast_power(d, p)
                    if 0 < pw <= room:
                        out.append((tr, pw, d, r, p))
        out.sort(key=lambda x: (-x[0], -x[1]))
        return [(d, r, p) for _, _, d, r, p in out]

    def apply_merge(self, d, r, p):
        r.merge_in[p] += self.beast_power(d, p)
        d.merged[p] = True
        d.merge_in[p] = 0
        self.actions_since_start += 1

    def apply_merge_fail(self, d, r, p):
        self.bad_merge.add((d.slot, r.slot, p))
        self.actions_since_start += 1

    DRY_MONEY = 600      # a refusal of a first upgrade (cheap: under $300 everywhere) with this much in the bank was not about money

    def apply_upgrade_fail(self, tw, p, money):
        key = self.ukey(tw.t, p, tw.tiers[p] + 1)
        self.actions_since_start += 1
        if self.towers_cfg[tw.t].get("water_path") == p and tw.tiers[p] == 0:
            price, known = self._upgrade_price(tw.t, p, tw)
            if money >= (price if known else self.DRY_MONEY):
                # Not a money problem: the game wants water in range of this tower (Beast Handler top path). Remember it for THIS
                # slot - the refusal must not raise the price floor or wipe the learned price that other handlers use.
                ck = "%s|%d|%d" % (self.name(tw.t), tw.slot, p)
                self.k.path_closed[ck] = self.k.path_closed.get(ck, 0) + 1
                logging.getLogger("env").info("%s on slot %d: its water path was refused with $%d in the bank - no water in range "
                                              "there, not tried again on that slot", self.name(tw.t), tw.slot, money)
                from .dist.trace import note
                note("upgrade_fail", tower=self.name(tw.t), slot=int(tw.slot), path=int(p), money=int(money), water=True)
                return
        self.phase_fails += 1
        self.note_key_fail(tw, p)
        c = self.k.upg_cost.get(key)
        if c is not None and money >= c and self.table_upgrade(tw.t, p, tw.tiers[p] + 1) is None:
            del self.k.upg_cost[key]       # the remembered price was wrong (misread counter) - relearn it
        cnt, mx = self.k.upg_fail.get(key, [0, 0])
        self.k.upg_fail[key] = [cnt + 1, max(mx, int(money))]
        from .dist.trace import note
        note("upgrade_fail", tower=self.name(tw.t), slot=int(tw.slot), path=int(p), money=int(money))

    # ------------------------------------------------------------------ learning from pop counters
    def zero_pop_towers(self, min_rounds=2):
        """Towers whose last pop reading is exactly 0 after they had been out for at least `min_rounds` rounds.
        Towers that never attack by design (banana farm, village: config 'no_pops') and towers never read are not duds."""
        out = []
        for tw in self.towers:
            if tw.pops != 0 or self.towers_cfg[tw.t].get("no_pops") or any(tw.merged):
                continue            # (a handler that merged its beast away has no beast left to pop with)
            if tw.pops_round - tw.placed_round >= min_rounds:
                out.append(tw)
        return out

    def low_tier_towers(self, min_tier=3, min_rounds=2):
        """Towers that end the game without a single path at `min_tier` (tier 3 by default), after at least `min_rounds`
        rounds on the board (one bought in the last round had no time to be upgraded)."""
        return [tw for tw in self.towers if max(tw.tiers) < min_tier and self.round_now - tw.placed_round >= min_rounds]

    def is_income(self, tw):
        """A tower whose counter shows cash generated instead of pops (the Banana Farm)."""
        return bool(self.towers_cfg[tw.t].get("income"))

    def tier5_rewards(self, rw):
        """[(tower, raw score, reward)] for the end of a game: every tower that has a path at tier 5 AND a cross path of at
        least `tier5_end_cross_min` tiers (a 5-2-0) is scored  raw = its pops  (as of its last counter reading: no rounds
        factor, no division by what it cost), and paid  reward = tier5_end_coef x raw / tier5_end_scale  (no cap: the better the
        tower, the more it pays; the scale says how many pops are worth one unit). Towers that never pop by design, towers
        whose beast was merged away and towers never read get nothing (an income tower is scored on its cash counter)."""
        coef = float(rw.get("tier5_end_coef", 0.0))
        if coef <= 0:
            return []
        scale = max(float(rw.get("tier5_end_scale", 20.0)), 1e-9)
        cross = int(rw.get("tier5_end_cross_min", 2))
        out = []
        for tw in self.towers:
            if tw.t5_round is None or max(tw.tiers) < 5 or sorted(tw.tiers, reverse=True)[1] < cross:
                continue
            if tw.pops is None or any(tw.merged) or (self.towers_cfg[tw.t].get("no_pops") and not self.is_income(tw)):
                continue
            raw = float(tw.pops)
            out.append((tw, raw, coef * raw / scale))
        return out

    def learn_pops(self, min_rounds=2, alpha=0.3, lost=False):
        """Opening record first, then the pop readings (see _learn_pops); the report carries both."""
        note = self.learn_opening(lost=lost)
        rep = self._learn_pops(min_rounds=min_rounds, alpha=alpha, lost=lost)
        if note:
            rep = (rep or "") + note
            self.last_pops_report = rep
        return rep

    def _learn_pops(self, min_rounds=2, alpha=0.3, lost=False):
        """End of a game: turn each tower's last pop reading into 'pops per $1000 per round owned' and fold it
        into the long-term per-slot / per-type / per-path averages. Returns a one-line report for the notes.
        `lost` = the game was lost: the reading then includes the round that was lost, so a tower that stood through the whole
        of that one round counts for the SPOT it stood on (slot_eff only - one round says little about the tower type or path).
        Without this a bot that loses in the first round (CHIMPS, 1 life) never learned which spots pop nothing."""
        rows, cash, short = [], [], []
        # A game lost within its first rounds counts hard against the exact spots used: a reading of "26 pops" looks like an
        # ordinary tower, yet the opening it was part of lost the game (seen live: the same Tack Shooter on slot 2 and
        # Desperado on slot 5 lost round one six games in a row, because their pops looked average and nothing moved them).
        early_loss = bool(lost) and self.round_now <= self.early_loss_rounds
        for tw in self.towers:
            if tw.pops is None or tw.pops_spent <= 0 or (self.towers_cfg[tw.t].get("no_pops") and not self.is_income(tw)):
                continue          # (a Village / Glue Gunner never pops: a reading of 0 says nothing about its spot; a farm's
                                  # counter is cash, which is learned below like pops)
            owned = tw.pops_round - tw.placed_round
            only_spot = False
            if owned < min_rounds:
                if not (lost and owned >= 1) or self.is_income(tw):
                    continue      # too new for its count to say anything
                only_spot = True
            eff = tw.pops / (tw.pops_spent / 1000.0) / max(1, owned)
            n = self.name(tw.t)

            def upd(d, key, v=None):
                v = eff if v is None else v
                old = d.get(key)
                if old is None:
                    d[key] = [round(v, 3), 1]
                else:
                    cnt = old[1] + 1
                    al = max(alpha, 1.0 / cnt)
                    d[key] = [round(old[0] + al * (v - old[0]), 3), min(cnt, 1000)]
            if early_loss:
                eff_slot = eff * self.early_loss_factor
                key = f"{n}|{tw.slot}"
                old_e = self.k.slot_eff.get(key)
                if old_e is None:
                    self.k.slot_eff[key] = [round(eff_slot, 3), 1]
                else:
                    cnt = old_e[1] + 1
                    self.k.slot_eff[key] = [round(old_e[0] + max(alpha, 1.0 / cnt) * (eff_slot - old_e[0]), 3), min(cnt, 1000)]
            else:
                upd(self.k.slot_eff, f"{n}|{tw.slot}")
            if only_spot:
                short.append((tw.pops, tw))
                continue
            upd(self.k.type_eff, n)
            tiers = "-".join(str(int(x)) for x in tw.tiers)
            upd(self.k.build_eff, "%s|%s" % (n, tiers))
            for p in range(3):
                if tw.tiers[p] > 0:
                    upd(self.k.path_eff, f"{n}|{p}")
            # the same reading for the three things together: this tower type, on this spot, taken down this path
            # (a game lost in its first rounds counts for its spots at a fraction, as slot_eff does)
            upd(self.k.combo_eff, self.combo_key(n, tw.slot, tw.tiers), eff * self.early_loss_factor if early_loss else eff)
            (cash if self.is_income(tw) else rows).append((tw.pops, eff, tw))
        extra = ""
        if cash:
            extra = " | income: " + ", ".join(
                f"{self.name(tw.t)}@{tw.slot}[{''.join(map(str, tw.tiers))}] ${v} generated ({v / tw.pops_spent:.1f}x its cost)"
                for v, _, tw in cash)
        if short:
            extra += " | lost in the first round, so only the spots were judged: " + ", ".join(
                f"{self.name(tw.t)}@{tw.slot} {pops} pops" for pops, tw in short[:6])
        if not rows:
            self.last_pops_report = (("no pop readings" if not cash else "no pop readings") + extra)
            return self.last_pops_report
        rows.sort(key=lambda r: -r[0])
        total = sum(r[0] for r in rows)
        top = ", ".join(f"{self.name(tw.t)}@{tw.slot}[{''.join(map(str, tw.tiers))}] {pops} pops ({eff:.0f}/$k/rd)"
                        for pops, eff, tw in rows)
        self.last_pops_report = f"pops (last sample): {total} total over {len(rows)} towers | top: {top}" + extra
        return self.last_pops_report

    @staticmethod
    def main_path(tiers):
        """The upgrade path a tower was taken down: the path with its highest tier (the first of equals), '-' if it was never upgraded."""
        top = max(tiers)
        return "-" if top <= 0 else str(list(tiers).index(top))

    def combo_key(self, name, slot, tiers):
        return f"{name}|{slot}|{self.main_path(tiers)}"

    def combo_value(self, name, slot, tiers):
        """[pops per $1000 per round, games] of this tower type on this spot taken down this path, None if never measured."""
        return self.k.combo_eff.get(self.combo_key(name, slot, tiers))

    def slot_prior_matrix(self):
        """[T][S] starting offsets for the 'buy t on slot s' outputs of a brain that is being widened with them: how much better
        than the average slot of its kind each spot looks for each tower type, from what the pop counters taught (slot_score) and
        from how the openings that used it went. In Q-value units, a few at most: the net's own learning decides from there."""
        out = np.zeros((self.T, self.n_slots), dtype=np.float32)
        for t in range(self.T):
            sl = [s for s in range(self.n_slots)
                  if (bool(self.towers_cfg[t].get("amphibious")) or self.slot_kind[s] == ("water" if self.wants_water(t) else "land"))]
            if not sl:
                continue
            sc = np.array([self.slot_score(t, s) for s in sl], dtype=np.float64)
            base = float(sc.mean())
            for s, v in zip(sl, sc):
                rate = self._open_rate(f"{self.name(t)}|{s}")[0]
                out[t, s] = float(np.clip(math.log((v + 5.0) / (base + 5.0)), -3.0, 3.0) + 2.0 * (rate - 0.5))
        return out

    # ------------------------------------------------------------------ what the network sees
    def mask(self, money):
        m = np.zeros(self.n_actions, dtype=bool)
        m[0] = True
        if self.hold_spending or self.actions_since_start >= self.cur_limit():
            return m
        T = self.T
        pr = self.priority_upgrade()
        if pr is not None:                   # a Heli without Pursuit follows the mouse: its two top-path upgrades come first
            t, p, tw = pr
            if self.upgrade_money_ok(t, p, tw, money):
                m[1 + T + 3 * t + p] = True
            return m                         # (START stays on: the money piles up while rounds run)
        if self.trial_active:
            if self.can_place(self.trial_t, money):
                self._mark_buy(m, self.trial_t)
            if self.merge_pairs():
                m[self.MERGE] = True
            return m                         # saving for the trial tower: nothing else is bought
        capped = self.place_capped()
        for t in range(T):
            if not capped and self.can_place(t, money):
                self._mark_buy(m, t)
            for p in range(3):
                tw = self.upgrade_target(t, p)
                if tw is not None and self.upgrade_money_ok(t, p, tw, money):
                    m[1 + T + 3 * t + p] = True
        if self.merge_pairs():
            m[self.MERGE] = True     # free, so always an option while a legal pair exists
        for t in self.retargetable_types():
            m[self.TARGET0 + t] = True
        if self.spend_all and not self.started and m[1:].any():
            m[0] = False             # something is still affordable and no more money is coming: spend it first
        # An empty board whose first round moved the life total is not started that way again, when a tower can be bought.
        if not self.started and self.k.open_dud.get("none") and m[1:].any():
            m[0] = False
        return m

    def retargetable_types(self):
        """Types whose targeting the agent may cycle now: at least one tower on the board, the type has an ordinary targeting
        list (not the Dartling / Heli / Ace / Mortar / farm / Village, which have their own handling), and the per-round
        allowance is not used up."""
        if not self.n_target or self.targets_this_round >= self.targets_per_round:
            return []
        out = []
        for t in range(self.T):
            if self.towers_cfg[t].get("no_target"):
                continue
            if any(tw.t == t for tw in self.towers):
                out.append(t)
        return out

    def apply_retarget(self, t):
        self.target_cycles[t] += 1
        self.targets_this_round += 1
        self.actions_since_start += 1
        if self.towers_cfg[t].get("no_target"):
            return
        for tw in self.towers:
            if tw.t == t:
                tw.target = (int(tw.target) + 1) % len(TARGET_ORDER)

    def target_name(self, tw):
        """The targeting the bot believes this tower is on. Empty when the tower has no ordinary targeting."""
        if self.towers_cfg[tw.t].get("no_target"):
            return ""
        return TARGET_ORDER[int(tw.target) % len(TARGET_ORDER)]

    def apply_target_reading(self, tw, seen):
        """Compare a targeting word read off the panel with the belief. A mismatch is kept on the tower.

        When the word is one of First / Last / Close / Strong, the belief is corrected to it.
        Returns the mismatch dict, or None when they agree or the word could not be read.
        """
        if not seen or self.towers_cfg[tw.t].get("no_target"):
            return None
        believed = self.target_name(tw)
        if str(seen).lower() == believed.lower():
            tw.target_mismatch = None
            return None
        mismatch = {"slot": int(tw.slot), "tower": self.name(tw.t), "believed": believed, "seen": str(seen)}
        tw.target_mismatch = mismatch
        for i, name in enumerate(TARGET_ORDER):
            if name.lower() == str(seen).lower():
                tw.target = i
                break
        return mismatch

    def pops_exempt(self, tw):
        """Glue Gunner, Monkey Village, and Banana Farm do not get banned for a pop count of 0."""
        if self.name(tw.t) in POP_EXEMPT or self.towers_cfg[tw.t].get("no_pops"):
            return True
        return False

    def ban_zero_pops(self):
        """End of a game: a tower whose pop counter reads 0 is banned from the slot it stands on.

        The same tower type can still be bought on any other slot. A tower that was never read
        (pops is None) is left alone. A beast that was merged away has no beast left to pop with.
        Returns the "name|slot" keys banned from this game.
        """
        banned = []
        book = self.k.placement_bans
        for tw in self.towers:
            if tw.pops != 0 or self.pops_exempt(tw) or any(tw.merged):
                continue
            key = f"{self.name(tw.t)}|{tw.slot}"
            rec = dict(book.get(key) or {})
            rec["n"] = int(rec.get("n", 0)) + 1
            book[key] = rec
            banned.append(key)
        if banned:
            from .dist.trace import note
            note("ban", keys=list(banned))
        return banned

    def features(self, money, lives, rounds_done):
        f = np.zeros(self.obs_dim, dtype=np.float32)
        money = max(0, money)
        f[0] = rounds_done / self.max_round
        f[1] = lives / self.start_lives
        f[2] = min(money, 5000) / 5000.0
        f[3] = math.log1p(money) / 9.0
        f[4] = self.actions_since_start / max(1, self.cur_limit())
        f[5] = min(len(self.towers), 30) / 30.0
        f[6] = len(self.taken) / max(1, self.n_slots)
        i = 7
        for t in range(self.T):
            ts = [tw for tw in self.towers if tw.t == t]
            f[i] = min(len(ts), 8) / 8.0
            for p in range(3):
                f[i + 1 + p] = max((tw.tiers[p] for tw in ts), default=0) / 5.0
            c = self.commit_cost(t)
            f[i + 4] = min(money / c, 3.0) / 3.0 if c > 0 else 0.0
            i += 5
        for t in range(self.n_target):
            f[i + t] = (self.target_cycles[t] % 4) / 4.0      # where in First/Last/Close/Strong that type probably sits
        from .rounds import threat_vector
        coming = int(self.first_round) + int(rounds_done)
        threat_at = i + self.n_target
        f[threat_at: threat_at + self.n_threat] = threat_vector(coming, round_set=self.round_set)
        self._write_board(f, threat_at + self.n_threat)
        return f

    def _write_board(self, f, at):
        """Pack the towers into the fixed board at the end of the observation.

        One record per placed tower, oldest first, up to BOARD_SLOTS. The network reads this
        block when it picks an action. It is not a score.
        """
        screen = self.cfg.get("screen") or {}
        sw = float(screen.get("w") or 1920) or 1920.0
        sh = float(screen.get("h") or 1080) or 1080.0
        span = max(1, self.T)
        shown = list(self.towers)[: self.board_slots]
        for n, tw in enumerate(shown):
            b = at + n * TOWER_FEATS
            xy = self.stood.get(tw.slot, self.slots[tw.slot] if tw.slot < len(self.slots) else (0, 0))
            pops_known = tw.pops is not None
            has_target = not self.towers_cfg[tw.t].get("no_target")
            f[b] = 1.0
            f[b + 1] = float(tw.t) / float(span)
            f[b + 2] = float(xy[0]) / sw
            f[b + 3] = float(xy[1]) / sh
            f[b + 4] = 1.0 if pops_known else 0.0
            f[b + 5] = math.log1p(max(0, int(tw.pops or 0))) / 14.0
            f[b + 6] = math.log1p(max(0, int(tw.spent))) / 12.0
            f[b + 7] = float(tw.placed_round) / float(max(1, self.max_round))
            f[b + 8] = 1.0 if has_target else 0.0
            f[b + 9] = ((int(tw.target) % len(TARGET_ORDER)) + 1) / float(len(TARGET_ORDER) + 1) if has_target else 0.0
            f[b + 10] = tw.tiers[0] / 5.0
            f[b + 11] = tw.tiers[1] / 5.0
            f[b + 12] = tw.tiers[2] / 5.0

    def threat_text(self, rounds_done):
        """The special bloons in the round it is playing, or about to start."""
        from .rounds import describe
        return describe(int(self.first_round) + int(rounds_done), round_set=self.round_set)

    def describe(self):
        parts = []
        for tw in self.towers:
            parts.append(f"{self.name(tw.t)}@{tw.slot}{''.join(map(str, tw.tiers))}")
        return " ".join(parts)

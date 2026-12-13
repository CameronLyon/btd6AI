"""Shared environment logic. RealEnv (screen + mouse) and SimEnv (fake game) only implement
the four low-level hooks; all bookkeeping, rewards and 'learning what works' lives here so the
simulator exercises exactly the same code the real game does."""
import logging

import numpy as np

from .buildmodel import BuildModel


class GameStateError(RuntimeError):
    """The bot lost track of the game (OCR failed, unknown screen, ...)."""


class UserStop(Exception):
    """User pressed the stop hotkey."""


class BaseEnv:
    hero_slot = None                    # (set again by reset(); the defaults keep a never-reset env safe to read)
    hero_placed_round = None
    hero_pops = None
    hero_pops_round = None

    def __init__(self, cfg, knowledge, rng):
        self.cfg = cfg
        self.k = knowledge
        self.rng = rng
        self.model = BuildModel(cfg, knowledge, rng)
        self.n_actions = self.model.n_actions
        self.obs_dim = self.model.obs_dim
        self.rw = cfg["reward"]
        self.money = 0
        self.lives = cfg["game"]["start_lives"]
        self.rounds_done = 0
        self.stats = {}

    # ---- hooks -------------------------------------------------------------------------
    def _reset_game(self):
        """Start a brand-new game. Return (money, lives)."""
        raise NotImplementedError

    def _place(self, t, slot):
        """Try to buy tower type t at slot. Return (ok, money_after)."""
        raise NotImplementedError

    def _upgrade(self, tw, path):
        """Try to upgrade `tw` along `path`. Return (ok, money_after)."""
        raise NotImplementedError

    def _merge(self, donor, recipient, path):
        """Merge the donor Beast Handler's beast on `path` into the recipient's. Return True if the game did it."""
        return False

    def _play_round(self):
        """Start the next round and wait for it to finish.
        Return dict(status='ok'|'defeat'|'victory', money=int, lives=int)."""
        raise NotImplementedError

    # ---- gym-ish API -------------------------------------------------------------------
    def reset(self):
        self.money, self.lives = self._reset_game()
        self.rounds_done = 0
        self.model.reset()
        self.model.begin_game()
        self.stats = {"place_ok": 0, "place_fail": 0, "upg_ok": 0, "upg_fail": 0, "merge_ok": 0, "merge_fail": 0}
        self.step_no = 0                 # env steps taken this game (one per stored transition)
        self.hero_done = False
        self.hero_tries = 0
        self._hero_floor = 0
        self.hero_slot = None
        self.hero_placed_round = None
        self.hero_pops = None
        self.hero_pops_round = None
        self._low_sampled = False
        self._final_sampled = False
        self._curiosity_left = float(self.rw.get("curiosity_cap", 0.0))
        self._hero_step()
        self.model.update_trial(self.rounds_done)
        return self.features()

    def _hero_cfg(self):
        hero = self.cfg.get("hero")
        return hero if hero and hero.get("enabled", True) else None

    def _hero_price(self, hero=None):
        """What the bot believes the hero costs: the price learnt from a real placement (kept in the knowledge file of
        this stage), else the configured one - and never less than what a refused placement already showed it is not."""
        hero = hero or self._hero_cfg() or {}
        base = int(hero.get("cost", 650))
        learnt = self.k.place_cost.get("hero:" + str(hero.get("name", "hero")))
        return max(int(learnt) if learnt else base, getattr(self, "_hero_floor", 0))

    def _hero_step(self):
        """Rule-based (not learned): put the hero down as soon as he is affordable. While he is not affordable
        and the game is past `save_from_round`, spending is put on hold so the money can pile up for him."""
        hero = self._hero_cfg()
        if hero is None or self.hero_done:
            self.model.hold_spending = False
            return
        log = logging.getLogger("env")
        name = hero.get("name", "hero")
        cost = self._hero_price(hero)
        if self.money >= cost:
            free, why = self.model.hero_slot_order()       # his spot is chosen from what he popped there before
            free = free[:4]
            before = self.money
            for slot in free:
                before = self.money
                ok, after = self._place_hero(hero, slot)
                self.money = after
                if ok:
                    self.model.taken.add(slot)
                    self.hero_slot, self.hero_done = slot, True
                    self.hero_placed_round = self.rounds_done
                    spent = before - after
                    if 0.6 * hero.get("cost", 650) <= spent <= 1.6 * hero.get("cost", 650):
                        self.k.place_cost["hero:" + str(name)] = int(spent)      # the real price, for the next games
                    log.info("hero %s placed at slot %d for $%d, money now %d (%s)", name, slot, spent, after,
                             why if slot == free[0] else "his first choice was refused")
                    break
            else:
                if before < 1.3 * cost:
                    # probably just short of his real price: wait for more money (and keep saving for him)
                    self._hero_floor = before + 1
                    log.warning("hero %s was not placed with $%d: he must cost more than that - saving up for more", name, before)
                else:
                    self.hero_tries += 1
                    log.warning("hero %s was not placed with $%d (try %d of 3)", name, before, self.hero_tries)
                if self.hero_tries >= 3:
                    log.warning("could not place the hero %s - playing without him", name)
                    self.hero_done = True
        self.model.hold_spending = (not self.hero_done and self.rounds_done >= hero.get("save_from_round", 6)
                                    and self.money < self._hero_price(hero))

    def _place_hero(self, hero, slot):
        """Try to place the hero at slot. Return (ok, money_after)."""
        return False, self.money

    def _read_pops(self, slot):
        """Select the tower on `slot`, read its pop counter, deselect. Return int or None."""
        return None

    def _retarget(self, t):
        """Cycle the targeting of every tower of type t one step. Return how many towers were switched (the simulator has no
        targeting: it just counts them)."""
        return sum(1 for tw in self.model.towers if tw.t == t)

    # ---- pop counters ---------------------------------------------------------------------
    def sample_pops(self):
        """Look at every tower's pop counter (so we can later judge each placement / upgrade by what it popped)."""
        log = logging.getLogger("env")
        got, total = 0, 0
        for tw in self.model.towers:
            try:
                v = self._read_pops(tw.slot)
            except GameStateError as e:
                log.warning("pop reading failed on slot %d: %s", tw.slot, e)
                v = None
            if v is None:
                continue
            if tw.pops is not None and (v < tw.pops or v > 10 * tw.pops + 3000):
                continue          # counters only go up; anything else is a misread
            tw.pops, tw.pops_spent = v, tw.spent
            tw.pops_round = self.rounds_done + (1 if self.lives <= 0 else 0)    # the round we lost counts too
            if self.model.is_income(tw):
                log.info("income tower %s@%d: its counter reads %d (cash generated; %.1fx the $%d put into it)",
                         self.model.name(tw.t), tw.slot, v, v / max(1, tw.spent), tw.spent)
                got += 1
                continue                  # (cash is not pops: keep it out of the pop total)
            got += 1
            total += v
        log.info("pops sampled on %d/%d towers (total %d) at round %d", got, len(self.model.towers), total,
                 self.rounds_done)
        self._sample_hero_pops()

    def _sample_hero_pops(self):
        """Silas's own pop counter (he is not one of the towers): read like theirs, kept for hero_eff."""
        if self.hero_slot is None:
            return
        log = logging.getLogger("env")
        try:
            v = self._read_pops(self.hero_slot)
        except GameStateError as e:
            log.warning("pop reading failed on Silas's slot %d: %s", self.hero_slot, e)
            v = None
        if v is None:
            if not getattr(self, "_hero_pops_missed", False):
                self._hero_pops_missed = True
                log.warning("Silas's pop counter could not be read (slot %d) - the hero-spot record learns nothing from this game "
                            "until it can", self.hero_slot)
            return
        if self.hero_pops is not None and (v < self.hero_pops or v > 10 * self.hero_pops + 3000):
            return                      # counters only go up: a misread
        self.hero_pops = v
        self.hero_pops_round = self.rounds_done + (1 if self.lives <= 0 else 0)
        log.info("Silas@%d: %d pops at round %d", self.hero_slot, v, self.rounds_done)

    def _review_pops(self):
        """Hook: on the Defeat screen, read the final pop counters (real game: via the Review Map button)."""
        return

    def _final_pops(self):
        pc = self.cfg.get("pops") or {}
        if not pc.get("enabled", True) or not self.model.towers:
            return
        try:
            self._review_pops()
        except GameStateError as e:
            logging.getLogger("env").warning("final pop check failed: %s", e)

    def _maybe_sample_pops(self):
        pc = self.cfg.get("pops") or {}
        if not pc.get("enabled", True) or not self.model.towers:
            return
        due = self.rounds_done % max(1, int(pc.get("every", 5))) == 0
        low = (not self._low_sampled
               and self.lives <= pc.get("low_lives_frac", 0.4) * self.cfg["game"]["start_lives"])
        # A win ends on the Victory card, which has no Review Map to read the counters from (the Defeat screen has one), so the
        # last look at the board is taken right before the last round is started.
        final = not self._final_sampled and self.rounds_done >= int(self.model.max_round) - 1
        if due or low or final:
            self._low_sampled = self._low_sampled or low
            self._final_sampled = self._final_sampled or final
            self.sample_pops()

    def finish_episode(self):
        """Game over: learn from the last pop readings. Returns a short report for the notes."""
        try:
            rep = self.model.learn_pops(lost=self.lives <= 0)
        except Exception as e:      # never let bookkeeping kill a run
            logging.getLogger("env").warning("learn_pops failed: %s", e)
            return ""
        try:
            note = self.model.learn_hero(self.hero_slot, self.hero_pops, self.hero_placed_round, self.hero_pops_round)
            if note:
                logging.getLogger("env").info("hero spot%s", note)
                rep = (rep or "") + note
        except Exception as e:
            logging.getLogger("env").warning("learn_hero failed: %s", e)
        return rep

    def zero_pop_towers(self):
        """Towers that ended the game without a single pop (see BuildModel.zero_pop_towers)."""
        return self.model.zero_pop_towers()

    def tier5_rewards(self):
        """[(tower, raw score, reward)] - see BuildModel.tier5_rewards."""
        return self.model.tier5_rewards(self.rw)

    def low_tier_towers(self, min_tier=3, min_rounds=2):
        """Towers that ended the game below `min_tier` - see BuildModel.low_tier_towers."""
        return self.model.low_tier_towers(min_tier, min_rounds)

    def pop_ratio_rewards(self, coef, cap, income_coef=0.0, income_cap=3.0):
        """[(tower, per-$ ratio, reward)] - see BuildModel.pop_ratio_rewards."""
        return self.model.pop_ratio_rewards(coef, cap, income_coef=income_coef, income_cap=income_cap)

    def features(self):
        return self.model.features(self.money, self.lives, self.rounds_done)

    def valid_mask(self):
        return self.model.mask(self.money)

    def forced_action(self):
        """The action the force-spend rule insists on (most expensive affordable upgrade), or None."""
        a = self.model.forced_priority(self.money)      # a Heli's two Pursuit upgrades come before anything else
        if a is None:
            a = self.model.forced_trial(self.money)     # then the new-type trial tower
        return a if a is not None else self.model.forced_upgrade(self.money)

    def forced_if_declined(self):
        """The agent chose to start the round: the upgrade to buy instead, if the bank covers EVERY upgrade on offer (the most
        expensive one), else None. Works on a board that is not built out too."""
        return self.model.forced_upgrade(self.money, declined=True)

    def defeat_cost(self):
        """What losing the game costs: a flat part, plus defeat_per_round for every round of THIS mode that was never played.
        Modes end at different rounds (Easy 40, Medium 60, CHIMPS 100), so the cost is counted in unplayed rounds, not in a
        fixed number: the earlier the loss, the worse, and the break-even point (where the rounds survived pay for the
        loss) sits at about the same share of every mode."""
        left = max(0, int(self.model.max_round) - int(self.rounds_done))
        return float(self.rw["defeat_penalty"]) + float(self.rw.get("defeat_per_round", 0.0)) * left

    def step(self, a):
        m = self.model
        self._hero_step()
        self.model.update_trial(self.rounds_done)
        act = m.decode(a)
        m.round_now = self.rounds_done
        info = {"event": act[0], "status": "ok", "desc": "start round"}
        reward = 0.0
        done = False

        if act[0] == "start":
            m.started = True
            prev_lives = self.lives
            res = self._play_round()
            m.actions_since_start = 0
            m.targets_this_round = 0
            m.phase_fails = 0
            m.key_fails.clear()
            m.place_fails_phase = 0
            self.money = res["money"]
            if res["status"] == "defeat":
                # Auto-start runs several rounds inside one play. Count the ones the round counter moved
                # through, or a loss at round 12 is scored as if the game ended on round 6.
                self.rounds_done += max(0, int(res.get("rounds") or 0))
                self.lives = 0
                self._final_pops()
                reward = -self.defeat_cost()
                done = True
                info["status"] = "defeat"
            else:
                n_rounds = max(1, int(res.get("rounds", 1)))      # Apopalypse: the rounds run on while the bot is busy
                self.rounds_done += n_rounds
                self.lives = res["lives"]
                reward = (self.rw["progress"] * n_rounds
                          - self.rw["life_penalty"] * max(0, prev_lives - self.lives))
                if res["status"] == "victory":
                    m.round_now = self.rounds_done          # (the end-of-game rewards count rounds up to the win)
                    reward += self.rw["victory_bonus"]
                    done = True
                    info["status"] = "victory"
                else:
                    self._maybe_sample_pops()

        elif act[0] == "target":
            t = act[1]
            if t not in m.retargetable_types():
                reward = -self.rw["fail_penalty"]            # (masked: only a mis-sized mask or a forced call gets here)
                m.actions_since_start += 1
                info["event"] = "target_none"
            else:
                n = self._retarget(t)
                m.apply_retarget(t)
                info["desc"] = "targeting: cycled %d %s" % (n, m.name(t))
                info["event"] = "target_ok" if n else "target_miss"
                self.stats["target"] = self.stats.get("target", 0) + 1

        elif act[0] == "merge":
            pairs = m.merge_pairs()
            if not pairs:
                reward = -self.rw["fail_penalty"]
                m.actions_since_start += 1
                info["event"] = "merge_nopair"
            else:
                d, r, p = pairs[0]
                info["desc"] = "merge %s@slot %d -> @slot %d path %d" % (m.name(d.t), d.slot, r.slot, p + 1)
                if self._merge(d, r, p):
                    m.apply_merge(d, r, p)
                    self.stats["merge_ok"] += 1
                    info["event"] = "merge_ok"
                else:
                    m.apply_merge_fail(d, r, p)
                    self.stats["merge_fail"] += 1
                    reward = -self.rw["fail_penalty"]
                    info["event"] = "merge_fail"

        elif act[0] == "place":
            t = act[1]
            if len(act) > 2 and act[2] in m.free_slots(t):
                slot = act[2]                       # the network chose the slot too (buy tower t on slot s)
                if not m.started:
                    rate, n = m._open_rate(f"{m.name(t)}|{slot}")
                    logging.getLogger("env").info("opening: %s -> slot %d (its own pick; this spot got past the opening in %.0f%% of %d "
                                                  "games; with the tower(s) already down: %.0f%%)", m.name(t), slot, 100 * rate, n,
                                                  100 * m.opening_score(t, slot))
            else:
                slot = m.pick_slot(t)
            if slot is None:
                reward = -self.rw["fail_penalty"]
                m.actions_since_start += 1
                info["event"] = "place_noslot"
            else:
                info["desc"] = f"buy {m.name(t)} @slot {slot}"
                before = self.money
                ok, after = self._place(t, slot)
                self.money = after
                if ok:
                    m.apply_place_ok(t, slot, before - after)
                    m.towers[-1].step = self.step_no
                    self.stats["place_ok"] += 1
                    info["event"] = "place_ok"
                else:
                    m.apply_place_fail(t, slot)
                    self.stats["place_fail"] += 1
                    reward = -self.rw["fail_penalty"]
                    info["event"] = "place_fail"

        else:  # upgrade
            _, t, p = act
            tw = m.upgrade_target(t, p)
            if tw is None:
                reward = -self.rw["fail_penalty"]
                m.actions_since_start += 1
                info["event"] = "upg_notarget"
            else:
                info["desc"] = f"upgrade {m.name(t)}@slot {tw.slot} path {p + 1} -> tier {tw.tiers[p] + 1}"
                before = self.money
                ok, after = self._upgrade(tw, p)
                self.money = after
                if ok:
                    cost = before - after
                    panel = getattr(self, "last_upgrade_price", None)    # what the button itself said, if it was read
                    if panel:
                        cost = panel
                    tw.sel_fails = 0
                    m.apply_upgrade_ok(tw, p, cost)
                    reward += m.trial_bonus(tw, self.rw)       # the new-type trial tower: a small nudge to level it up
                    reward += m.tier_bonus(tw, p, self.rw)     # any tower: the upgrade to tier 4 pays, the one to tier 5 pays more
                    if tw.tiers[p] == 5:
                        tw.t5_step = self.step_no               # the end-of-game tier-5 reward is booked on this step
                    self.stats["upg_ok"] += 1
                    info["event"] = "upg_ok"
                elif getattr(self, "blameless_fail", False):
                    if getattr(self, "wrong_panel", False):
                        m.note_wrong_panel(tw)      # another tower's panel opened: leave this slot alone for a few rounds
                    elif getattr(self, "select_failed", False):
                        m.note_select_fail(tw)      # nothing selected the tower: stop re-asking for a few rounds
                    m.actions_since_start += 1      # a misclick, not a refused purchase: keep it out of the knowledge
                    m.phase_fails += 1
                    m.note_key_fail(tw, p)
                    self.stats["upg_fail"] += 1
                    info["event"] = "upg_miss"
                else:
                    m.apply_upgrade_fail(tw, p, before)
                    self.stats["upg_fail"] += 1
                    reward = -self.rw["fail_penalty"]
                    info["event"] = "upg_fail"

        self._hero_step()
        self.model.update_trial(self.rounds_done)
        bonus = self._curiosity(a)
        if bonus:
            reward += bonus
            info["curiosity"] = bonus
        info.update(rounds_done=self.rounds_done, lives=self.lives, money=self.money)
        self.step_no += 1
        return self.features(), float(reward), done, info

    def _curiosity(self, a):
        """A small bonus for an action this map has rarely tried. Zero when no visit table is attached (tests, old callers).
        The bonus shrinks with the square root of how often the action has been taken, and the game cannot earn more than
        `curiosity_cap` from it."""
        visits = getattr(self, "visits", None)
        if visits is None:
            return 0.0
        a = int(a)
        if not (0 <= a < len(visits)):
            return 0.0
        seen = float(visits[a])
        visits[a] = seen + 1.0
        left = float(getattr(self, "_curiosity_left", 0.0))
        if left <= 0:
            return 0.0
        scale = float(self.rw.get("curiosity_start" if a == 0 else "curiosity_bonus", 0.0))
        if scale <= 0:
            return 0.0
        bonus = scale / ((seen + 1.0) ** 0.5)
        bonus = min(bonus, float(self.rw.get("curiosity_step_cap", bonus)), left)
        self._curiosity_left = left - bonus
        return bonus

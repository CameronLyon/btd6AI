"""A fake BTD6-ish game used to smoke-test the learning pipeline in seconds instead of hours.

It is NOT BTD6 - just an economy with the same *kinds* of obstacles the real bot has to learn
around: some spots/hotkeys that don't work, hidden upgrade prices, locked upgrades, towers that
differ in value-for-money, a farm that pays off only if bought early, and rounds that get harder
faster than raw tower count can keep up with.
"""
import numpy as np

from .envbase import BaseEnv

# value-for-money of each default tower type (offence power per upgrade-adjusted unit)
_EFF = {"dart_monkey": 1.0, "boomerang": 1.1, "bomb_shooter": 1.2, "tack_shooter": 0.7,
        "ice_monkey": 0.8, "sniper_monkey": 1.0, "wizard_monkey": 2.0, "banana_farm": 0.0}
_UP_MULT = [0.5, 1.2, 3.0, 7.5, 25.0]
_THREAT, _INC0, _INC1, _FARM = 0.25, 120.0, 10.0, 130.0


class SimEnv(BaseEnv):
    def __init__(self, cfg, knowledge, rng, world_seed=1234):
        super().__init__(cfg, knowledge, rng)
        w = np.random.default_rng(world_seed)
        m = self.model
        # hidden facts about this "map"
        self.bad = {(t, s) for t in range(m.T) for s in range(m.n_slots) if w.random() < 0.12}
        self.locked = {(t, p, 4) for t in range(m.T) for p in range(3) if w.random() < 0.3}
        self.start_money = cfg["game"]["start_money"]
        self.slot_quality = {(t, s): 0.3 + 1.7 * w.random() for t in range(m.T) for s in range(m.n_slots)}  # hidden
        self.stack = None

    def _real_place_cost(self, t):
        c = self.cfg["towers"][t]
        return int(round(c["base_cost"] * self.cfg["game"]["cost_mult"]))

    def _real_up_cost(self, tw, p):
        c = self.cfg["towers"][tw.t]
        tier = tw.tiers[p]
        return int(round(c["base_cost"] * self.cfg["game"]["cost_mult"] * _UP_MULT[tier] * (1 + 0.08 * p)))

    # ---- hooks ---------------------------------------------------------------------------
    def _reset_game(self):
        self.sim_towers = []
        self.sim_money = self.start_money
        self.sim_lives = self.cfg["game"]["start_lives"]
        self.sim_round = 0
        return self.sim_money, self.sim_lives

    def _place(self, t, slot):
        cost = self._real_place_cost(t)
        if (t, slot) in self.bad or self.sim_money < cost:
            return False, self.sim_money
        for tw in self.sim_towers:  # footprint overlap
            sx, sy = self.model.slots[slot]
            ox, oy = self.model.slots[tw["slot"]]
            if abs(sx - ox) + abs(sy - oy) < 40:
                return False, self.sim_money
        self.sim_money -= cost
        self.sim_towers.append({"t": t, "slot": slot, "tiers": [0, 0, 0], "pops": 0})
        return True, self.sim_money

    def _upgrade(self, tw, p):
        mine = next(x for x in self.sim_towers if x["slot"] == tw.slot)
        cost = self._real_up_cost(tw, p)
        if (tw.t, p, tw.tiers[p] + 1) in self.locked or self.sim_money < cost:
            return False, self.sim_money
        self.sim_money -= cost
        mine["tiers"][p] += 1
        return True, self.sim_money

    def _merge(self, donor, recipient, path):
        return True

    def _review_pops(self):
        self.sample_pops()

    def _read_pops(self, slot):
        for tw in self.sim_towers:
            if tw["slot"] == slot:
                return int(tw["pops"])
        return None

    def _play_round(self):
        r = self.sim_round + 1
        power = 0.0
        income = _INC0 + _INC1 * r
        for tw in self.sim_towers:
            name = self.cfg["towers"][tw["t"]]["name"]
            ts = tw["tiers"]
            if name == "banana_farm":
                income += _FARM * (1 + 0.8 * sum(ts))
                continue
            p = _EFF.get(name, 1.0) * (1.0 + 1.2 * sum(x ** 1.5 for x in ts))
            level = max(ts)
            # later rounds bring bloon types that cheap towers can barely scratch (like lead/camo/MOABs)
            if r >= 30:
                p *= 1.0 if level >= 4 else (0.35 if level == 3 else 0.08)
            elif r >= 18:
                p *= 1.0 if level >= 3 else 0.25
            power += p
            tw["pops"] += int(40 * p * self.slot_quality[(tw["t"], tw["slot"])])
        threat = _THREAT * r ** 1.7
        leak = max(0.0, threat - power)
        lost = int(min(self.sim_lives, leak * 1.0))
        self.sim_lives -= lost
        self.sim_round = r
        if self.sim_lives <= 0:
            return {"status": "defeat", "money": self.sim_money, "lives": 0}
        self.sim_money += int(income)
        status = "victory" if r >= self.cfg["game"]["max_round"] else "ok"
        return {"status": status, "money": self.sim_money, "lives": self.sim_lives}

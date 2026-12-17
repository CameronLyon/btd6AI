"""Test mode: a game that has already begun is restarted before the bot plays. Run: python selftest_teststart.py"""
import os, sys
ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)
from btd6ai.real_env import RealEnv

PASSED = FAILED = 0


def check(name, ok, extra=""):
    global PASSED, FAILED
    if ok:
        PASSED += 1
        print("  ok    " + name)
    else:
        FAILED += 1
        print("  FAIL  " + name + ("  " + extra if extra else ""))


class FakeGame:
    def __init__(self, money, lives, rnd, stuck=False):
        self.m, self.l, self.r, self.stuck, self.restarts = money, lives, rnd, stuck, 0

    def focus(self): pass
    def wait_state(self, states, timeout=10): return "idle"
    def read_money(self, ceiling=None): return self.m
    def read_lives(self, default=None): return self.l
    def read_round_range(self): return (self.r, 100) if self.r else None

    def restart_game(self):
        self.restarts += 1
        if not self.stuck:
            self.m, self.l, self.r = 650, 200, 6


def make(game):
    env = RealEnv.__new__(RealEnv)
    env.cfg = {"game": {"test": True, "start_money": 650, "start_lives": 200, "first_round": 6}}
    env.game, env.start_money, env._unverified = game, 650, False
    env._ff = env._cont_started = False
    env._aim_pending, env._aim_mortar, env._pops_unreachable = {}, set(), {}
    env._valid_pts = env._heat_prev = None
    env._cont_hud = 6
    env._remember_hud = lambda money, lives: None
    return env


def main():
    g = FakeGame(650, 200, 6); out = make(g)._reset_game()
    check("a fresh game is played as it is", g.restarts == 0 and out == (650, 200), str(out))
    g = FakeGame(167, 77, 2); out = make(g)._reset_game()
    check("a played game is restarted first", g.restarts == 1 and out == (650, 200), "%s %s" % (g.restarts, out))
    g = FakeGame(650, 200, 13); out = make(g)._reset_game()
    check("a game at the right cash but a later round is restarted", g.restarts == 1, str(g.restarts))
    g = FakeGame(430, 200, 6); out = make(g)._reset_game()
    check("a game with a tower already bought is restarted", g.restarts == 1, str(g.restarts))
    g = FakeGame(650, 200, None); out = make(g)._reset_game()
    check("an unreadable round counter alone does not trigger a restart", g.restarts == 0)
    g = FakeGame(167, 77, 2, stuck=True); out = make(g)._reset_game()
    check("a restart that does not take is tried twice at most, then the game is played", g.restarts == 2 and out == (167, 77), "%s %s" % (g.restarts, out))
    print("\n%d passed, %d failed" % (PASSED, FAILED))
    return 1 if FAILED else 0


if __name__ == "__main__":
    sys.exit(main())

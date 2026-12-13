"""A small text file saying what the bot is saving up for, shown in a little always-on-top window on the other monitor (see notewindow.py).

Every step the training loop asks `what_next` what the agent would buy if money were no object. If that is something the bank
cannot cover yet, the file says "SAVING FOR ..." with its price and how much is still missing. The moment it is bought the next
step's answer is a different purchase, and the file is rewritten with that one - nothing from the old line is left behind.

Nothing in here may ever stop or slow the bot: every file operation is wrapped, and the file is only rewritten when its text
changed and at most twice a second.
"""
import logging
import os
import subprocess
import sys
import time

import numpy as np

log = logging.getLogger("train")


def _nice(name):
    return str(name).replace("_", " ").title()


def describe_action(model, a):
    """(text, price, price_is_known) for a BUY or UPGRADE action id, None for START / MERGE / an upgrade with no target."""
    sb = model.slot_buy(a) if hasattr(model, "slot_buy") else None
    if sb is not None:
        return "buy a new %s on slot %d" % (_nice(model.name(sb[0])), sb[1]), int(model.place_cost(sb[0])), True
    if a <= 0 or a >= model.MERGE:
        return None
    T = model.T
    if a <= T:
        t = a - 1
        return "buy a new %s" % _nice(model.name(t)), int(model.place_cost(t)), True
    t, p = divmod(a - 1 - T, 3)
    tw = model.upgrade_target(t, p)
    if tw is None:
        return None
    price, known = model._upgrade_price(t, p, tw)
    text = "%s (slot %d): upgrade path %d to tier %d" % (_nice(model.name(t)), tw.slot, p + 1, tw.tiers[p] + 1)
    return text, int(price), bool(known)


def _money(x):
    return "${:,}".format(int(x))


def what_next(model, q, mask, money, forced=None, hero=None):
    """The note's lines. `q` = the agent's Q-values for this state, `mask` = the actions legal right now (money included),
    `forced` = the action the spend rule is about to force, if any, `hero` = (name, cost) while all other buying is on hold
    so the money can pile up for the hero."""
    if hero is not None:
        name, cost = hero
        return ["SAVING FOR:", "   hero %s (all other buying is paused)" % _nice(name),
                "   costs %s   |   bank %s   |   %s to go" % (_money(cost), _money(money), _money(max(cost - money, 0)))]
    pr = model.priority_upgrade() if hasattr(model, "priority_upgrade") else None
    if pr is not None:
        t, p, tw = pr
        price, known = model._upgrade_price(t, p, tw)
        what = "%s (slot %d): upgrade path %d to tier %d (must-have: Pursuit)" % (_nice(model.name(t)), tw.slot, p + 1, tw.tiers[p] + 1)
        cost = ("costs " if known else "costs at least ") + _money(price)
        if money >= price:
            return ["BUYING NOW (must-have):", "   " + what, "   %s   |   bank %s" % (cost, _money(money))]
        return ["SAVING FOR:", "   " + what, "   %s   |   bank %s   |   %s to go" % (cost, _money(money), _money(price - money))]
    if model.trial_active and model.trial_t is not None:
        t = model.trial_t
        price = int(model.place_cost(t))
        what = "a new %s (trial: not bought in the last %d games)" % (_nice(model.name(t)), model.trial_gap)
        fsb = model.slot_buy(forced) if (forced is not None and hasattr(model, "slot_buy")) else None
        if forced == 1 + t or (fsb is not None and fsb[0] == t) or money >= price:
            return ["BUYING NOW (new-type trial):", "   " + what, "   costs %s   |   bank %s" % (_money(price), _money(money))]
        return ["SAVING FOR:", "   " + what,
                "   costs %s   |   bank %s   |   %s to go" % (_money(price), _money(money), _money(price - money))]
    if forced is not None:
        d = describe_action(model, forced)
        if d:
            return ["BUYING NOW (spend rule):", "   " + d[0], "   costs " + _money(d[1]) + "   |   bank " + _money(money)]
    wish = model.mask(10 ** 9)                       # every purchase that is legal apart from the money
    if not (wish[1:model.MERGE].any() or (getattr(model, "slot_pick", False) and wish[model.SLOT0:].any())):
        return ["Nothing to buy right now.", "   (waiting for the next round)", "   bank " + _money(money)]
    g = int(np.argmax(np.where(wish, q, -1e9)))      # what it would do with unlimited money
    d = describe_action(model, g)
    if d is None:                                    # START (or a merge) is its favourite: it is not saving for anything
        return ["Not saving for anything - running the round.", "   bank " + _money(money)]
    text, price, known = d
    cost = ("costs " if known else "costs at least ") + _money(price)
    if mask[g] and money >= price:
        return ["BUYING NOW:", "   " + text, "   " + cost + "   |   bank " + _money(money)]
    # Only a guess: the bot does not wait for it. It buys the best thing it can afford meanwhile.
    return ["WANTS:", "   " + text, "   %s | bank %s | %s short (a guess, not saving)" % (
        cost, _money(money), _money(max(price - money, 0)))]


def trial_line(model):
    """One line about this game's new-type trial tower, shown under whatever the note says."""
    if not getattr(model, "trial_on", False):
        return None
    t = model.trial_t
    if t is None:
        return "   trial tower: none (all types were used in the last %d games)" % model.trial_gap
    name = _nice(model.name(t))
    if model.trial_dropped:
        return "   trial tower: %s - dropped this game" % name
    if model.trial_done:
        placed = _nice(model.trial_placed or model.name(t))
        if placed == name:
            return "   trial tower: %s - done (%s is on the board)" % (name, placed)
        # Any type that was not bought lately satisfies the trial; the named one is only the fallback it would have been made to buy.
        return "   trial: done - %s is on the board (a type not used lately; %s was only the fallback pick)" % (placed, name)
    if model.trial_active:
        return "   trial tower: %s - saving for it, due by round %d" % (name, model.trial_by)
    return "   trial tower: %s - due by round %d" % (name, model.trial_by)


def _hero_saving(env):
    """(name, cost) while the bot is holding all spending back to afford the hero, else None."""
    if not getattr(env.model, "hold_spending", False):
        return None
    hero = env._hero_cfg() if hasattr(env, "_hero_cfg") else None
    if not hero:
        return None
    price = env._hero_price(hero) if hasattr(env, "_hero_price") else hero.get("cost", 650)
    return hero.get("name", "hero"), int(price)


class Note:
    def __init__(self):
        self.path = None
        self.last_text = None
        self.last_write = 0.0
        self.failed = False

    def configure(self, path, enabled=True):
        self.path = path if enabled and path else None
        self.last_text = None
        self.failed = False
        if self.path:
            log.info("saving-up note: %s (shown by the note window on the other monitor)", self.path)

    def write(self, lines, footer=""):
        if not self.path or self.failed:
            return
        text = "\n".join(lines) + ("\n\n" + footer if footer else "") + "\n"
        now = time.time()
        if text == self.last_text or now - self.last_write < 0.5:
            return
        try:
            with open(self.path, "w", encoding="utf-8", newline="\r\n") as fh:
                fh.write(text)
            self.last_text, self.last_write = text, now
        except Exception as e:                       # a locked or read-only file must never cost a game
            self.failed = True
            log.warning("could not write the saving-up note (%s) - switching it off for this run", e)

    def step(self, env, agent, obs, mask, forced):
        try:
            q = agent.q_values(obs)
            footer = "round %d | game %d | %s" % (env.rounds_done, agent.episodes + 1, time.strftime("%H:%M:%S"))
            lines = what_next(env.model, q, mask, env.money, forced, _hero_saving(env))
            extra = trial_line(env.model)
            self.write(lines + [extra] if extra else lines, footer)
        except Exception as e:
            log.debug("saving-up note skipped: %s", e)

    def say(self, *lines):
        self.last_text, self.last_write = None, 0.0  # always shown, whatever was there
        self.write(list(lines))


def start_window(path):
    """Open the little always-on-top window that shows the note on the other monitor (once - it stays open between games and
    runs). Returns a sentence saying what happened. Never raises."""
    from btd6ai import winutil
    from btd6ai.notewindow import TITLE
    if not winutil.IS_WINDOWS:
        return "not on Windows - no window"
    try:
        import tkinter  # noqa: F401  (only to learn early that this Python cannot show the window)
    except Exception as e:
        return "this Python has no tkinter (%s), so there is no note window; the text file is still written" % e
    try:
        if winutil.find_windows(lambda t: TITLE.lower() in t):
            return "the note window is already open"
        root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        subprocess.Popen([sys.executable, "-m", "btd6ai.notewindow", path], cwd=root, creationflags=0x08000000)  # no console
        time.sleep(2.0)                              # let it appear, then the caller hands the keyboard back to the game
        return "started the note window on the monitor that is not showing the game"
    except Exception as e:
        return "could not start the note window: %s" % e


NOTE = Note()

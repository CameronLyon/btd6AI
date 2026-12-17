#!/usr/bin/env python
"""Tests for the failsafe (btd6ai/failsafe.py + its use in train.run_episode): python selftest_failsafe.py"""
import os
import sys
import threading
import time
import traceback

import numpy as np

from btd6ai import failsafe
from btd6ai.buildmodel import Knowledge
from btd6ai.config import load_config
from btd6ai.dqn import DQNAgent

PASSED, FAILED = [], []


def test(fn):
    try:
        fn()
        PASSED.append(fn.__name__)
        print("  ok    " + fn.__name__)
    except Exception:
        FAILED.append(fn.__name__)
        print("  FAIL  " + fn.__name__)
        traceback.print_exc()
    return fn


@test
def a_stuck_action_is_interrupted_after_the_limit_and_the_message_is_not_swallowed():
    wd = failsafe.Watchdog(limit_s=0.6, poll_s=0.1)
    got = []

    def work():
        try:
            wd.arm("stuck")
            try:
                while True:
                    try:
                        time.sleep(0.05)
                    except Exception:              # the game code has many of these
                        pass
                    try:
                        raise ValueError("swallowed")
                    except Exception:
                        pass
            finally:
                wd.disarm()
        except failsafe.ActionTimeout:
            got.append("timeout")

    t = threading.Thread(target=work)
    t.start()
    t.join(5.0)
    assert not t.is_alive() and got == ["timeout"], got
    assert wd.fired == 1


@test
def an_action_that_finishes_in_time_is_left_alone_and_the_timer_is_off_between_actions():
    wd = failsafe.Watchdog(limit_s=0.5, poll_s=0.1)
    wd.arm("quick")
    time.sleep(0.2)
    wd.disarm()
    time.sleep(1.0)                                # disarmed: nothing may fire, however long it takes now
    assert wd.fired == 0


def _env_and_agent(seed=0):
    from btd6ai.sim_env import SimEnv
    cfg = load_config("/nonexistent.json")
    cfg["slots"] = [[100 + 110 * (i % 6), 100 + 110 * (i // 6)] for i in range(30)]
    cfg["episode"]["net_picks_slot"] = False
    cfg["agent"].update(learn_start=50, episode_updates=2)
    rng = np.random.default_rng(seed)
    env = SimEnv(cfg, Knowledge(None), rng)
    agent = DQNAgent(env.obs_dim, env.n_actions, cfg["agent"], rng)
    return cfg, env, agent


@test
def a_hung_build_action_is_given_up_and_the_next_action_is_start_round():
    import train
    cfg, env, agent = _env_and_agent()
    cfg["failsafe"] = {"enabled": True, "action_timeout_s": 1.0}
    failsafe.get().poll_s = 0.1
    log = []
    real_step = env.step
    state = {"hung": 0}

    def step(a):
        log.append(int(a))
        if a != 0 and not state["hung"]:
            state["hung"] = 1
            while True:                            # a build action that never returns
                try:
                    time.sleep(0.05)
                except Exception:
                    pass
        return real_step(a)

    env.step = step
    recovered = []
    env.game = type("G", (), {"cancel_placement": lambda s: recovered.append("cancel"),
                              "ensure_closed": lambda s: recovered.append("close")})()
    t0 = time.time()
    res = train.run_episode(env, agent, cfg, threading.Event())
    assert state["hung"] == 1 and time.time() - t0 < 30
    i = next(n for n, a in enumerate(log) if a != 0)       # the first build action is the one that hung
    assert log[i + 1] == 0, log[: i + 3]                    # the very next action is START ROUND
    assert recovered == ["cancel", "close"], recovered
    assert res["rounds_done"] > 0, res


@test
def start_round_is_never_timed_by_the_failsafe():
    import train
    cfg, env, agent = _env_and_agent(1)
    cfg["failsafe"] = {"enabled": True, "action_timeout_s": 0.5}
    failsafe.get().poll_s = 0.1
    real_step = env.step
    slow = {"n": 0}

    def step(a):
        if a == 0 and slow["n"] < 2:
            slow["n"] += 1
            time.sleep(1.5)                        # a long round
        return real_step(a)

    env.step = step
    fired = failsafe.get().fired
    train.run_episode(env, agent, cfg, threading.Event())
    assert slow["n"] == 2 and failsafe.get().fired == fired


@test
def the_failsafe_can_be_switched_off_in_the_config():
    import train
    cfg, env, agent = _env_and_agent(2)
    cfg["failsafe"] = {"enabled": False, "action_timeout_s": 0.3}
    failsafe.get().poll_s = 0.1
    real_step = env.step
    done = {"n": 0}

    def step(a):
        if a != 0 and done["n"] < 1:
            done["n"] += 1
            time.sleep(1.0)                        # slower than the limit, but the failsafe is off
        return real_step(a)

    env.step = step
    fired = failsafe.get().fired
    train.run_episode(env, agent, cfg, threading.Event())
    assert done["n"] == 1 and failsafe.get().fired == fired


@test
def the_skip_flag_gives_up_a_running_action_and_answers():
    import tempfile
    runs = tempfile.mkdtemp()
    wd = failsafe.Watchdog(limit_s=0, poll_s=0.1)          # no timeout at all: only the button can end it
    wd.watch(runs)
    got = []

    def work():
        try:
            wd.arm("action 7 buy bomb_shooter")
            try:
                while True:
                    try:
                        time.sleep(0.05)
                    except Exception:
                        pass
            finally:
                wd.disarm()
        except failsafe.ActionTimeout:
            got.append("skipped")

    t = threading.Thread(target=work)
    t.start()
    time.sleep(0.4)
    asked = failsafe.request_skip(runs)
    t.join(5.0)
    assert got == ["skipped"] and wd.last_why == "skip"
    ans = failsafe.read_skip_result(runs, asked)
    assert ans and ans["status"] == "skipped" and "bomb_shooter" in ans["label"], ans


@test
def the_skip_flag_with_nothing_running_answers_idle_and_is_used_up():
    import tempfile
    runs = tempfile.mkdtemp()
    wd = failsafe.Watchdog(limit_s=0, poll_s=0.1)
    wd.watch(runs)
    asked = failsafe.request_skip(runs)
    deadline = time.time() + 3
    ans = None
    while time.time() < deadline and not ans:
        time.sleep(0.1)
        ans = failsafe.read_skip_result(runs, asked)
    assert ans and ans["status"] == "idle", ans
    assert wd.fired == 0
    assert not os.path.exists(os.path.join(runs, "_ui", failsafe.SKIP_FLAG))      # the request is not kept for later
    assert failsafe.read_skip_result(runs, asked + 5) is None                       # an older answer is not mistaken for a new one


@test
def pressing_skip_during_a_hung_buy_starts_the_round_in_a_real_episode():
    import tempfile, types
    import train
    runs = tempfile.mkdtemp()
    cfg, env, agent = _env_and_agent(3)
    cfg["failsafe"] = {"enabled": True, "action_timeout_s": 300}      # the 5 minute timer is nowhere near: the button does it
    env.feed = types.SimpleNamespace(runs=runs, commands_due=lambda: False, paused=lambda: False,
                                     note_decision=lambda *a, **k: None, note_status=lambda *a, **k: None)
    failsafe.get().poll_s = 0.1
    log = []
    real_step = env.step
    state = {"hung": 0}

    def step(a):
        log.append(int(a))
        if a != 0 and not state["hung"]:
            state["hung"] = 1
            threading.Timer(0.8, failsafe.request_skip, args=(runs,)).start()      # Evan presses the button
            while True:
                try:
                    time.sleep(0.05)
                except Exception:
                    pass
        return real_step(a)

    env.step = step
    env.game = type("G", (), {"cancel_placement": lambda s: None, "ensure_closed": lambda s: None})()
    t0 = time.time()
    train.run_episode(env, agent, cfg, threading.Event())
    assert state["hung"] == 1 and time.time() - t0 < 60
    i = next(n for n, a in enumerate(log) if a != 0)
    assert log[i + 1] == 0, log[: i + 3]


print("\n%d passed, %d failed" % (len(PASSED), len(FAILED)))
sys.exit(1 if FAILED else 0)

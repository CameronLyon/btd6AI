"""Failsafe for a build action (buy, upgrade, merge, target) that never finishes.

The trainer arms a timer when a build action starts and disarms it when the action returns. If one action takes longer
than `failsafe.action_timeout_s` (default 300 s = 5 minutes), a watchdog thread:

  1. writes the stack of the stuck thread to the log (so the real cause can be found later),
  2. raises ActionTimeout inside the training thread. It is a BaseException on purpose: the `except Exception:` blocks
     scattered through the game code must not swallow it,
  3. the trainer gives that action up (drops a tower stuck on the cursor, closes the panel) and the NEXT action is
     forced to be START ROUND.

A button can do the same by hand: the Discord panel's "Skip action" writes runs/_ui/skip_action.flag, and this watchdog
gives up whatever build action is running at that moment (the answer goes to runs/_ui/skip_action_result.json).

Starting a round, and waiting for it to finish, is never timed here: a round has its own timeout.
If the thread is stuck inside a native call that never returns, the exception can only land once the call returns;
the watchdog keeps logging the stack every `action_timeout_s` so it is visible.
"""
import ctypes
import json
import logging
import os
import sys
import threading
import time
import traceback

log = logging.getLogger("failsafe")


class ActionTimeout(BaseException):
    """A build action ran past the limit. Not an Exception subclass, so `except Exception` does not catch it."""


SKIP_FLAG = "skip_action.flag"
SKIP_RESULT = "skip_action_result.json"


def _ui_path(runs_dir, name):
    return os.path.join(runs_dir, "_ui", name)


def request_skip(runs_dir):
    """Ask the trainer to give up the build action it is running. Returns the request's time stamp."""
    ts = time.time()
    folder = os.path.join(runs_dir, "_ui")
    os.makedirs(folder, exist_ok=True)
    path = _ui_path(runs_dir, SKIP_FLAG)
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as fh:
        json.dump({"ts": ts}, fh)
    os.replace(tmp, path)
    return ts


def read_skip_result(runs_dir, since_ts):
    """The trainer's answer to the request made at since_ts: {"status": "skipped"|"idle", "label": ...}, or None yet."""
    try:
        with open(_ui_path(runs_dir, SKIP_RESULT), encoding="utf-8") as fh:
            data = json.load(fh)
    except (OSError, ValueError):
        return None
    if isinstance(data, dict) and float(data.get("for_ts", 0)) >= float(since_ts) - 1e-6:
        return data
    return None


class Watchdog:
    def __init__(self, limit_s=300.0, poll_s=1.0):
        self.limit_s = float(limit_s)
        self.poll_s = float(poll_s)
        self._lock = threading.Lock()
        self._armed = False
        self._t0 = 0.0
        self._tid = 0
        self._label = ""
        self._fired_at = 0.0
        self._thread = None
        self.fired = 0                     # how many actions were given up on, since the program started
        self.last_why = ""                 # "timeout" or "skip": what gave the last action up
        self.runs_dir = ""                 # where the skip button's flag file is looked for ("" = no button)
        self.hold_automation = False       # pause or kill latch: the watchdog must not start the round on its own

    # -- the training thread --------------------------------------------------------------------------------------
    def arm(self, label):
        with self._lock:
            self._armed = True
            self._t0 = time.time()
            self._tid = threading.get_ident()
            self._label = str(label)
            self._fired_at = 0.0
        self._start()

    def disarm(self):
        with self._lock:
            self._armed = False

    def watch(self, runs_dir):
        """Start looking for the skip button's flag file in this runs folder (and start the watchdog thread)."""
        self.runs_dir = str(runs_dir or "")
        if self.runs_dir:
            self._start()

    # -- the watchdog thread --------------------------------------------------------------------------------------
    def _start(self):
        if self._thread is not None and self._thread.is_alive():
            return
        self._thread = threading.Thread(target=self._loop, name="btd6-failsafe", daemon=True)
        self._thread.start()

    def _loop(self):
        while True:
            time.sleep(self.poll_s)
            try:
                self._check()
            except Exception as exc:       # the watchdog itself must never die
                log.error("failsafe check failed: %r", exc)

    def _check(self):
        # A pause or a kill latch owns the trainer. Timing out, or the skip flag, must not push a round through it.
        if self.hold_automation:
            return
        skip_ts = self._take_skip()
        with self._lock:
            now = time.time()
            if skip_ts is not None:
                if self._armed:
                    self._fired_at = now
                    self.fired += 1
                    self.last_why = "skip"
                    self._interrupt("SKIP pressed (Discord): '%s' was running for %.0f s - giving the action up and "
                                    "starting the round." % (self._label, now - self._t0), now - self._t0)
                    self._answer(skip_ts, "skipped", self._label)
                else:
                    self._answer(skip_ts, "idle", "")
                return
            if not self._armed or self.limit_s <= 0:
                return
            since = self._fired_at or self._t0
            if now - since < self.limit_s:
                return
            self._fired_at = now
            self.fired += 1
            self.last_why = "timeout"
            self._interrupt("FAILSAFE: '%s' has not finished after %.0f s - giving the action up and starting the round."
                            % (self._label, now - self._t0), now - self._t0)

    def _interrupt(self, headline, waited):
        tid = self._tid
        frame = sys._current_frames().get(tid)
        stack = "".join(traceback.format_stack(frame)[-12:]) if frame is not None else "(thread not found)"
        log.error("%s Where the thread is stuck:\n%s", headline, stack)
        ctypes.pythonapi.PyThreadState_SetAsyncExc(ctypes.c_ulong(tid), ctypes.py_object(ActionTimeout))

    def _take_skip(self):
        """The time stamp of a waiting skip request (its flag file is removed), or None."""
        if not self.runs_dir:
            return None
        path = _ui_path(self.runs_dir, SKIP_FLAG)
        if not os.path.isfile(path):
            return None
        try:
            with open(path, encoding="utf-8") as fh:
                ts = float(json.load(fh).get("ts", time.time()))
        except (OSError, ValueError, AttributeError):
            ts = time.time()
        try:
            os.remove(path)
        except OSError:
            pass
        return ts

    def _answer(self, for_ts, status, label):
        path = _ui_path(self.runs_dir, SKIP_RESULT)
        try:
            tmp = path + ".tmp"
            with open(tmp, "w", encoding="utf-8") as fh:
                json.dump({"for_ts": for_ts, "status": status, "label": label, "ts": time.time()}, fh)
            os.replace(tmp, path)
        except OSError as exc:
            log.warning("could not write the skip answer: %r", exc)


_WD = None


def get(limit_s=300.0):
    """The one watchdog of this process. The limit of the first call is kept unless it is changed with set_limit."""
    global _WD
    if _WD is None:
        _WD = Watchdog(limit_s)
    return _WD


def set_limit(limit_s):
    get(limit_s).limit_s = float(limit_s)


def recover(env):
    """After a given-up action: drop a tower stuck to the cursor, close an open tower panel, keep the count of actions
    this build phase honest. Every step is best effort: the screen may be in any state."""
    g = getattr(env, "game", None)
    for name in ("cancel_placement", "ensure_closed"):
        fn = getattr(g, name, None) if g is not None else None
        if fn is None:
            continue
        try:
            fn()
        except Exception as exc:
            log.warning("failsafe recovery: %s failed (%r)", name, exc)
    m = getattr(env, "model", None)
    if m is not None:
        try:
            m.actions_since_start += 1
        except Exception:
            pass

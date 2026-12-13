"""A short log of the bot's own mouse and keyboard actions, for the trainer window.

The trainer and the window share a process, so this list is read straight from memory.
A purpose set with `doing` names every click, key and move until the block ends.
"""
import threading
from collections import deque
from contextlib import contextmanager

_lock = threading.Lock()
_lines = deque(maxlen=80)
_local = threading.local()


def current():
    return getattr(_local, "name", None)


@contextmanager
def doing(name):
    prev = getattr(_local, "name", None)
    _local.name = name
    try:
        yield
    finally:
        _local.name = prev


def record(text):
    with _lock:
        _lines.append(str(text))


def note(fallback, detail):
    """One line: the purpose, then the coordinates or the key."""
    name = current() or fallback
    record("%s  %s" % (name, detail))


def recent(n=16):
    with _lock:
        items = list(_lines)
    return items[-int(n):]


def clear():
    with _lock:
        _lines.clear()


def labeled(name):
    """Name every click, key and move made while the function runs."""
    def deco(fn):
        def wrap(*args, **kwargs):
            with doing(name):
                return fn(*args, **kwargs)
        wrap.__name__ = fn.__name__
        wrap.__doc__ = fn.__doc__
        return wrap
    return deco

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


def key_label(k):
    """The key as it should read in the actions list: the letter, or a name for a key that is easy to miss."""
    s = str(k)
    names = {
        " ": "space",
        "space": "space",
        ",": "comma (,)",
        ".": "period (.)",
        "/": "slash (/)",
        "tab": "tab",
        "enter": "enter",
        "return": "enter",
        "backspace": "backspace",
    }
    return names.get(s, names.get(s.lower(), s))


def note(fallback, detail):
    """One line: the purpose, then the coordinates or the key that was pressed."""
    name = current() or fallback
    if name == detail:
        record(name)
    else:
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

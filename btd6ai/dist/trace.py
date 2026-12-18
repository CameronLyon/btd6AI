"""Optional event sink. Standalone play leaves it empty, so the calls cost nothing."""

_sink = None


def set_sink(fn):
    global _sink
    _sink = fn


def note(kind, **payload):
    fn = _sink
    if fn is None:
        return
    try:
        fn(str(kind), payload)
    except Exception:
        return

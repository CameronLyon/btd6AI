"""Mirror everything printed to the console into a log file (so it can be read without looking at the window)."""
import sys


class _Tee:
    def __init__(self, stream, fh):
        self.stream, self.fh = stream, fh

    def write(self, s):
        try:
            self.stream.write(s)
            self.stream.flush()
        except Exception:
            pass
        try:
            self.fh.write(s)
            self.fh.flush()
        except Exception:
            pass
        return len(s)

    def flush(self):
        try:
            self.stream.flush()
            self.fh.flush()
        except Exception:
            pass

    def __getattr__(self, name):
        return getattr(self.stream, name)


def install(path):
    fh = open(path, "w", encoding="utf-8", errors="replace")
    sys.stdout = _Tee(sys.__stdout__, fh)
    sys.stderr = _Tee(sys.__stderr__, fh)

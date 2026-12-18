"""Upload queue. A game stays here until the server's receipt names its hash.

A failed write leaves the previous file in place. Nothing is deleted because a reply was lost.
"""
import json
import os

from btd6ai.dist.httpapi import DiskGuard


def _load(path):
    rows = []
    if not os.path.isfile(path):
        return rows
    try:
        with open(path, encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                try:
                    item = json.loads(line)
                except ValueError:
                    continue
                if isinstance(item, dict) and item.get("game_id"):
                    rows.append(item)
    except OSError:
        return rows
    return rows


def _save(path, rows):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = path + ".tmp"
    try:
        with open(tmp, "w", encoding="utf-8") as fh:
            for row in rows:
                fh.write(json.dumps(row, sort_keys=True) + "\n")
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp, path)
    except OSError as exc:
        try:
            os.remove(tmp)
        except OSError:
            pass
        raise DiskGuard(str(exc))


class Journal:
    def __init__(self, path):
        self.path = path
        self.rows = _load(path)
        self.memory_only = False

    def _persist(self):
        try:
            _save(self.path, self.rows)
            self.memory_only = False
        except DiskGuard:
            self.memory_only = True
            raise

    def upsert(self, row):
        found = False
        for i, old in enumerate(self.rows):
            if old.get("game_id") == row.get("game_id") and old.get("map_id") == row.get("map_id"):
                self.rows[i] = row
                found = True
                break
        if not found:
            self.rows.append(row)
        self._persist()

    def get(self, map_id, game_id):
        for row in self.rows:
            if row.get("map_id") == map_id and row.get("game_id") == game_id:
                return row
        return None

    def unfinished(self, map_id=None):
        """Games that are not stored, in conflict, or invalid. Includes ones waiting out a backoff."""
        out = []
        for row in self.rows:
            if map_id and row.get("map_id") != map_id:
                continue
            if row.get("status") in ("stored", "conflict", "invalid"):
                continue
            out.append(row)
        return out

    def pending(self, map_id=None):
        """Unfinished games whose retry time has arrived."""
        import time
        now = time.time()
        out = []
        for row in self.unfinished(map_id):
            nxt = row.get("next_try")
            if nxt and float(nxt) > now:
                continue
            out.append(row)
        return out

    def outstanding(self):
        return len(self.unfinished())

    def by_map(self):
        """game id -> hash, grouped by map, for the inventory."""
        grouped = {}
        for row in self.rows:
            bucket = grouped.setdefault(row.get("map_id") or "", [])
            bucket.append({
                "game_id": row.get("game_id"),
                "sha256": row.get("sha256") or "",
                "uploaded": row.get("status") == "stored",
                "status": row.get("status") or "pending",
                "bytes": int(row.get("bytes") or 0),
            })
        return grouped

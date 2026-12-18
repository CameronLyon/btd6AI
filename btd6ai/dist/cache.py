"""Per-map cache. Downloads land in pending/, and only a verified file replaces the active one."""
import json
import os

from btd6ai.dist.httpapi import DiskGuard
from btd6ai.dist.paths import cache_dir
from btd6ai.dist.protocol import sha256_bytes


def _atomic_bytes(path, data):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = path + ".tmp"
    try:
        with open(tmp, "wb") as fh:
            fh.write(data)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp, path)
    except OSError as exc:
        try:
            os.remove(tmp)
        except OSError:
            pass
        raise DiskGuard(str(exc))


def _atomic_json(path, obj):
    _atomic_bytes(path, (json.dumps(obj, indent=2, sort_keys=True) + "\n").encode("utf-8"))


class MapCache:
    """The active model, knowledge and geometry for one map. The standalone run is not touched."""

    def __init__(self, runs, map_id):
        self.runs = runs
        self.map_id = map_id

    def _dir(self, kind):
        return cache_dir(self.runs, self.map_id, kind)

    def active_model_path(self):
        return os.path.join(self._dir("model"), "model.npz")

    def active_manifest_path(self):
        return os.path.join(self._dir("model"), "manifest.json")

    def knowledge_path(self):
        return os.path.join(self._dir("knowledge"), "knowledge.json")

    def geometry_path(self):
        return os.path.join(self._dir("geometry"), "geometry.json")

    def read_manifest(self):
        try:
            with open(self.active_manifest_path(), encoding="utf-8") as fh:
                data = json.load(fh)
            return data if isinstance(data, dict) else None
        except (OSError, ValueError):
            return None

    def read_geometry(self):
        try:
            with open(self.geometry_path(), encoding="utf-8") as fh:
                data = json.load(fh)
            return data if isinstance(data, dict) else None
        except (OSError, ValueError):
            return None

    def model_sha(self):
        path = self.active_model_path()
        if not os.path.isfile(path):
            return ""
        try:
            with open(path, "rb") as fh:
                return sha256_bytes(fh.read())
        except OSError:
            return ""

    def stage(self, kind, name, data, expected_sha):
        """Write a download beside the active file. Returns (ok, path, error).

        A hash mismatch leaves the active file where it is.
        """
        got = sha256_bytes(data)
        if expected_sha and got != expected_sha:
            return False, "", "sha256 mismatch: expected %s, got %s" % (expected_sha, got)
        path = os.path.join(self._dir("pending"), kind + "_" + name)
        try:
            _atomic_bytes(path, data)
        except DiskGuard as exc:
            return False, "", "disk full: %s" % exc
        return True, path, ""

    def activate_model(self, pending_path, manifest):
        """Replace the active weights only after the pending bytes still match the manifest."""
        try:
            with open(pending_path, "rb") as fh:
                data = fh.read()
        except OSError as exc:
            return False, "could not read the staged model: %s" % exc
        want = str((manifest or {}).get("sha256") or "")
        got = sha256_bytes(data)
        if want and got != want:
            return False, "staged model hash %s does not match %s; the previous model stays active" % (got, want)
        current = self.model_sha()
        if current and current == got:
            try:
                _atomic_json(self.active_manifest_path(), manifest)
            except DiskGuard as exc:
                return False, "disk full while recording the manifest: %s" % exc
            return True, ""
        try:
            _atomic_bytes(self.active_model_path(), data)
            _atomic_json(self.active_manifest_path(), manifest)
        except DiskGuard as exc:
            return False, "disk full; the previous model was kept: %s" % exc
        return True, ""

    def activate_json(self, kind, pending_path, expected_sha):
        dest = self.knowledge_path() if kind == "knowledge" else self.geometry_path()
        try:
            with open(pending_path, "rb") as fh:
                data = fh.read()
        except OSError as exc:
            return False, str(exc)
        got = sha256_bytes(data)
        if expected_sha and got != expected_sha:
            return False, "hash mismatch for %s" % kind
        try:
            _atomic_bytes(dest, data)
        except DiskGuard as exc:
            return False, "disk full; the previous %s was kept: %s" % (kind, exc)
        return True, ""

    def has_verified_model(self):
        manifest = self.read_manifest()
        if not manifest:
            return False
        return bool(self.model_sha()) and self.model_sha() == str(manifest.get("sha256") or "")

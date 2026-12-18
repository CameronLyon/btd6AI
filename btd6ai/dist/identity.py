"""Persistent device identity. The token is written to disk before it is sent, so a lost reply can be retried."""
import json
import os
import socket
import uuid

from btd6ai.dist.paths import identity_path


def _write(path, data):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as fh:
        json.dump(data, fh, indent=2)
        fh.write("\n")
        fh.flush()
        os.fsync(fh.fileno())
    os.replace(tmp, path)


def load_or_create(runs, display_name=""):
    path = identity_path(runs)
    data = {}
    if os.path.isfile(path):
        try:
            with open(path, encoding="utf-8") as fh:
                loaded = json.load(fh)
            if isinstance(loaded, dict):
                data = loaded
        except (OSError, ValueError):
            data = {}
    changed = False
    if not data.get("device_id"):
        data["device_id"] = str(uuid.uuid4())
        changed = True
    if not data.get("trainer_token"):
        data["trainer_token"] = uuid.uuid4().hex + uuid.uuid4().hex
        changed = True
    name = (display_name or data.get("display_name") or socket.gethostname() or "trainer").strip()
    if data.get("display_name") != name:
        data["display_name"] = name
        changed = True
    if changed:
        _write(path, data)
    return {
        "device_id": str(data["device_id"]),
        "trainer_token": str(data["trainer_token"]),
        "display_name": str(data["display_name"]),
        "path": path,
    }

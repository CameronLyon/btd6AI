"""Connects one trainer to the server-owned brain and keeps that brain frozen during a game."""
import json
import os
import threading
import time
import uuid
from datetime import datetime, timezone

from btd6ai.dist import CLIENT_VERSION, PROTOCOL_VERSION
from btd6ai.dist.archive import (
    build_zip, episode_arrays, knowledge_delta, snapshot_knowledge, write_zip)
from btd6ai.dist.cache import MapCache
from btd6ai.dist.controls import (
    ACTIONS, clear_latch, command_expired, load_latch, release_inputs, round_is_idle,
    validate_exploration, write_latch)
from btd6ai.dist.geometry import alignment_problems, field_for_screen
from btd6ai.dist.httpapi import ApiError, DiskGuard, header_value, public_error
from btd6ai.dist.httpapi import Client as HttpClient
from btd6ai.dist.identity import load_or_create
from btd6ai.dist.journal import Journal
from btd6ai.dist.paths import cache_dir, inbox_dir, safe_id, status_path
from btd6ai.dist.protocol import API, compatibility_errors, fingerprint, sha256_bytes, utc_now
from btd6ai.dist.recorder import GameRecorder
from btd6ai.dist import trace

LIMITATION = ("A remote kill cannot reach this PC while it is offline. "
              "The last heartbeat is the last moment the server could have been heard.")
CONNECTION_LABELS = {
    "connected": "connected",
    "pending_approval": "pending approval",
    "syncing": "syncing",
    "stale_session": "stale session",
    "offline_cache": "offline cached",
    "auth_failed": "auth failed",
    "incompatible": "incompatible profile",
    "identity_conflict": "identity conflict — restore the backed-up identity file",
    "stopped": "stopped",
    "waiting": "waiting for the server",
    "disconnected": "disconnected",
}
# The live server rejects JSON bodies over 1 MiB and game zips over 32 MiB.
JSON_BODY_LIMIT = 900_000
MAX_UPLOAD_BYTES = 32 * 1024 * 1024


def pack_inventory(body, limit=JSON_BODY_LIMIT):
    """Split an inventory so each POST stays under the server's JSON body limit.

    A single game is sent even when that one entry is over the limit.
    The local `_unknown` bucket is omitted so an unnamed run is not assigned to a map.
    """
    header = {key: value for key, value in body.items() if key != "maps"}
    pieces = []
    for item in body.get("maps") or []:
        map_id = str(item.get("map_id") or "")
        if not map_id or map_id == "_unknown":
            continue
        games = list(item.get("games") or [])
        unsent = {}
        for packet in item.get("unsent_packets") or []:
            unsent[str(packet.get("game_id") or "")] = packet
        base = {key: value for key, value in item.items() if key not in ("games", "unsent_packets")}

        def emit(rows, base=base, unsent=unsent):
            packets = [unsent[str(game.get("game_id"))] for game in rows if str(game.get("game_id")) in unsent]
            pieces.append(dict(base, games=list(rows), unsent_packets=packets))

        if not games:
            emit([])
            continue
        chunk = []
        for game in games:
            trial = chunk + [game]
            envelope = dict(header, maps=[dict(base, games=trial, unsent_packets=[])])
            if chunk and len(json.dumps(envelope).encode("utf-8")) > limit:
                emit(chunk)
                chunk = [game]
            else:
                chunk = trial
        if chunk:
            emit(chunk)
    if not pieces:
        return [dict(header, maps=[])]
    batches = []
    current = []
    for piece in pieces:
        trial = current + [piece]
        if current and len(json.dumps(dict(header, maps=trial)).encode("utf-8")) > limit:
            batches.append(dict(header, maps=current))
            current = [piece]
        else:
            current = trial
    if current:
        batches.append(dict(header, maps=current))
    return batches


def _unique_specs(rows):
    seen = set()
    out = []
    for spec in rows:
        if not isinstance(spec, dict):
            continue
        key = (str(spec.get("map_id") or ""), str(spec.get("model_id") or spec.get("id") or ""), str(spec.get("sha256") or ""))
        if key in seen:
            continue
        seen.add(key)
        out.append(spec)
    return out


def receipt_matches(reply, game_id, digest, map_id):
    """A delivery counts only when the receipt names this exact packet."""
    if not isinstance(reply, dict) or reply.get("stored") is not True:
        return False
    if str(reply.get("game_id") or "") != str(game_id):
        return False
    if str(reply.get("sha256") or "").lower() != str(digest or "").lower():
        return False
    got_map = reply.get("map_id")
    if got_map not in (None, "") and str(got_map) != str(map_id):
        return False
    return True


def normalize_command(msg):
    """Accept a flat command or one nested under `command`. Flat fields win when both are set."""
    if not isinstance(msg, dict):
        return None
    nested = msg.get("command") if isinstance(msg.get("command"), dict) else {}
    out = dict(nested)
    for key in ("id", "action", "op", "device_id", "expires_at", "params", "session_id", "action_id"):
        if key in msg and msg.get(key) not in (None, ""):
            out[key] = msg[key]
    if not out.get("id"):
        out["id"] = str(out.get("action_id") or "")
    if not out.get("action") and not out.get("op"):
        return None
    return out


def _archived_identity(blob):
    """Map, game, fingerprint and model id stored inside the zip. Empty when the zip cannot be read."""
    import io
    import zipfile
    try:
        with zipfile.ZipFile(io.BytesIO(blob)) as zf:
            meta = json.loads(zf.read("metadata.json").decode("utf-8"))
            try:
                manifest = json.loads(zf.read("manifest.json").decode("utf-8"))
            except Exception:
                manifest = {}
    except Exception:
        return {}
    if not isinstance(meta, dict):
        meta = {}
    if not isinstance(manifest, dict):
        manifest = {}
    return {
        "map_id": str(meta.get("map_id") or manifest.get("map_id") or ""),
        "game_id": str(meta.get("game_id") or manifest.get("game_id") or ""),
        "fingerprint": str(meta.get("fingerprint") or manifest.get("fingerprint") or ""),
        "model_id": str(meta.get("model_id") or manifest.get("model_id") or ""),
    }


def apply_server_hero(cfg, hero_id):
    """Put the server's hero on the tower list. Returns False when the name is unknown."""
    from btd6ai.heroes import hero_by_id, tower_spec
    hero = hero_by_id(hero_id)
    if hero is None:
        return False
    spec = tower_spec(hero, True)
    cfg["towers"] = [t for t in (cfg.get("towers") or []) if not t.get("hero")]
    cfg["towers"].append(spec)
    prev = cfg.get("hero") if isinstance(cfg.get("hero"), dict) else {}
    cfg["hero"] = {
        "name": spec["name"],
        "hotkey": "u",
        "cost": int(hero["hard"]),
        "enabled": True,
        "as_tower": True,
        "save_from_round": int(prev.get("save_from_round", 8)),
    }
    return True


def _slot_positions(geometry, n_slots):
    rows = list((geometry or {}).get("slots") or [])
    by_index = {}
    for row in rows:
        if isinstance(row, dict) and row.get("i") is not None:
            try:
                by_index[int(row["i"])] = (float(row.get("u") or 0.0), float(row.get("v") or 0.0))
            except (TypeError, ValueError):
                continue
    if len(by_index) == n_slots and all(i in by_index for i in range(n_slots)):
        return [by_index[i] for i in range(n_slots)]
    # No geometry yet: the hash still depends on the slot count and the index order.
    denom = max(1, n_slots)
    return [(i / denom, 0.0) for i in range(n_slots)]


def _local_field(cfg, geometry):
    screen = cfg.get("screen") or {}
    width = int(screen.get("w") or 1920)
    height = int(screen.get("h") or 1080)
    if not geometry or not geometry.get("field"):
        return {"left": 0, "top": 0, "width": width, "height": height}
    ref = geometry.get("reference_screen") or {}
    base = (int(ref.get("w") or width), int(ref.get("h") or height))
    return field_for_screen((width, height), geometry["field"], base)


class DistSession:
    def __init__(self, args, cfg, stop, log, local_dir):
        self.args = args
        self.cfg = cfg
        self.stop = stop
        self.log = log
        self.local_dir = local_dir
        dist = cfg.get("distributed") or {}
        self.map_id = safe_id(dist.get("map_id") or "skull_tweak", "map id")
        self.mode = str(dist.get("mode") or "test")
        self.hero = str(dist.get("hero") or "")
        self.allow_offline = bool(dist.get("allow_offline_cache", True))
        self.heartbeat_s = float(dist.get("heartbeat_s") or 5.0)
        self.base_url = str(dist.get("base_url") or "http://127.0.0.1:8765").rstrip("/")
        self.background = dist.get("background", True) is not False
        self.runs = args.runs
        self.identity = load_or_create(self.runs, dist.get("display_name") or "")
        retry_sleep = (lambda _seconds: None) if dist.get("fast_retry") else time.sleep
        self.http = HttpClient(
            self.base_url, self.identity["trainer_token"], log=log, sleep=retry_sleep,
            max_attempts=int(dist.get("max_attempts") or 6))
        self.cache = MapCache(self.runs, self.map_id)
        self.journal = Journal(os.path.join(cache_dir(self.runs, self.map_id, "queue"), "journal.jsonl"))
        self.trainer_id = ""
        self.session_id = ""
        self.revision = 0
        self.fingerprint = ""
        self.connected = False
        self.connection = "disconnected"
        self.paused = False
        self.killed = load_latch(self.runs) is not None
        self.in_game = False
        self.ready = False
        self.installed = False
        self.block_reason = ""
        self.corrupt_block = False
        self.last_sync = ""
        self.last_heartbeat = ""
        self.last_error = ""
        self.archive_note = ""
        self.legacy_receipts = []
        self.legacy_problems = []
        self._enroll_attempt = 0
        self._next_enroll = 0.0
        self._net = threading.RLock()
        self._wake = threading.Event()
        self.active = {}
        self.staged_model = None
        self.staged_files = {}
        self.review = {}
        self.commands = []
        self._seen = set()
        self._ws_queue = []
        self._explore_pending = None
        self.explore_percent = None
        self.skip_armed = False
        self.sync_requested = False
        self.recorder = None
        self.game_id = ""
        self.game_started = 0.0
        self.frozen = {}
        self.knowledge_before = {}
        self._lock = threading.Lock()
        self._threads = []
        self._closed = False
        self.hud = {"round": 0, "lives": 0, "money": 0, "task": "starting"}
        if self.killed:
            self.paused = True
            self.hud["task"] = "kill latched"

    # ---------------------------------------------------------------- connection
    def _ws_url(self):
        base = self.base_url
        if base.startswith("https://"):
            base = "wss://" + base[len("https://"):]
        elif base.startswith("http://"):
            base = "ws://" + base[len("http://"):]
        return base + API + "/live"

    def _tower_names(self):
        return [str(t.get("name")) for t in (self.cfg.get("towers") or [])]

    def _n_slots(self):
        return len(self.cfg.get("slots") or [])

    def recompute_fingerprint(self):
        geometry = self.cache.read_geometry() or {}
        self.revision = int(geometry.get("revision") or self.revision or 0)
        agent_cfg = self.cfg.get("agent") or {}
        positions = _slot_positions(geometry, self._n_slots())
        self.fingerprint = fingerprint(
            self.map_id, self.revision, self.mode, self.hero, self._tower_names(), positions,
            float(agent_cfg.get("gamma", 0.98)), int(agent_cfg.get("n_step", 8)))
        return self.fingerprint

    def _approval_due(self):
        return time.monotonic() >= self._next_enroll

    def _schedule_enroll(self):
        """Wait at least two heartbeat intervals, then back off, so approval is not polled in a tight loop."""
        self._enroll_attempt += 1
        step = min(4, max(0, self._enroll_attempt - 1))
        delay = min(30.0, max(2.0 * self.heartbeat_s, self.heartbeat_s * (2 ** step)))
        self._next_enroll = time.monotonic() + delay

    def _session_live_locked(self):
        return bool(self.connected and self.session_id and self.connection == "connected" and not self._closed)

    def _note_handshake_error(self, exc, stage):
        """Record one handshake failure. Does not mint an identity or a session id."""
        if self._closed:
            return
        detail = public_error(getattr(exc, "body", None), self.identity.get("trainer_token") or "")
        self.last_error = ("HTTP %s %s" % (exc.status, detail)).strip()
        self.connected = False
        if exc.status == 401 and stage == "register":
            self.http.auth_blocked = True
            self.session_id = ""
            self.connection = "auth_failed"
            self.block_reason = detail or (
                "credentials were rejected. Retries are stopped. "
                "Restore the backed-up identity.json. A new identity will not be created.")
            self.log.warning("Authentication failed: %s", self.block_reason)
        elif exc.status == 401:
            self.session_id = ""
            self.connection = "stale_session"
            self.block_reason = detail or "the session expired; reconnecting with the saved identity"
        elif exc.status == 403:
            self.http.auth_blocked = False
            self.session_id = ""
            self.connection = "pending_approval"
            self.block_reason = detail or "waiting for the host to approve this trainer"
            self._schedule_enroll()
        elif exc.status == 409 and stage == "register":
            self.connection = "identity_conflict"
            self.block_reason = detail or "this device id is already registered with a different token"
            if "identity.json" not in self.block_reason:
                self.block_reason += ". Restore the backed-up identity.json. A new identity will not be created."
            self.log.warning("%s", self.block_reason)
        elif exc.status in (400, 409, 422):
            self.connection = "incompatible"
            self.block_reason = detail or "the server rejected this map, mode, or profile"
            self.log.warning("%s", self.block_reason)
        elif exc.status == 0:
            self._consider_offline(self.last_error or "could not reach the server")
        else:
            self._consider_offline(self.last_error or "could not reach the server")
        self.publish_status()

    def _ensure_session_locked(self):
        """Register and connect once. A live session is reused. Pending approval waits out its backoff."""
        if self._closed or self.connection in ("auth_failed", "identity_conflict"):
            return False
        if self._session_live_locked():
            return True
        if self.connection == "pending_approval" and not self._approval_due():
            return False
        try:
            self._register_and_connect_locked()
        except ApiError:
            return False
        return self._session_live_locked()

    def bootstrap(self):
        """Register, sync, and apply the server hero. Does not start a game."""
        self.recompute_fingerprint()
        try:
            self.full_sync()
        except Exception as exc:
            if not self._closed and self.connection not in (
                    "pending_approval", "auth_failed", "identity_conflict", "incompatible",
                    "offline_cache", "waiting", "stale_session"):
                self.last_error = public_error(str(exc), self.identity.get("trainer_token") or "")
                self._consider_offline("%s: %s" % (type(exc).__name__, self.last_error))
        self._apply_cached_hero()
        self.publish_status()
        if self.background and not self._closed:
            self._start_threads()
        return self.connection

    def _consider_offline(self, reason):
        self.connected = False
        manifest = self.cache.read_manifest() if self.cache.has_verified_model() else None
        if self.allow_offline and manifest and not self.corrupt_block:
            self.connection = "offline_cache"
            self.block_reason = ""
            self.log.info("Server unreachable. Using the last verified cache for %s. %s", self.map_id, LIMITATION)
        else:
            self.connection = "waiting"
            self.block_reason = reason or "waiting for a server model"
            self.log.info("No verified server model is available yet. This PC will not start from its own brain.")

    def _register_and_connect(self):
        with self._net:
            self._register_and_connect_locked()

    def _register_and_connect_locked(self):
        """Caller holds the handshake lock. A connect without a session id is not a success."""
        if self.connection == "auth_failed" or (self.http.auth_blocked and self.connection == "auth_failed"):
            raise ApiError(401, {"error": "credentials were rejected"}, False)
        body = {
            "device_id": self.identity["device_id"],
            "trainer_token": self.identity["trainer_token"],
            "display_name": self.identity["display_name"],
            "requested_at": utc_now(),
            "client_version": CLIENT_VERSION,
            "protocol_version": PROTOCOL_VERSION,
        }
        try:
            _status, reply, _hdr = self.http.call("POST", API + "/trainers/register", body=body)
        except ApiError as exc:
            self._note_handshake_error(exc, "register")
            raise
        if isinstance(reply, dict) and reply.get("trainer_id"):
            self.trainer_id = str(reply["trainer_id"])
        connect = {
            "device_id": self.identity["device_id"],
            "display_name": self.identity["display_name"],
            "requested_at": utc_now(),
            "client_version": CLIENT_VERSION,
            "protocol_version": PROTOCOL_VERSION,
            "map_id": self.map_id,
            "mode": self.mode,
            "hero": self.hero,
            "fingerprint": self.fingerprint,
            "session_id": self.session_id,
        }
        try:
            _status, reply, _hdr = self.http.call("POST", API + "/trainers/connect", body=connect)
        except ApiError as exc:
            self.connected = False
            self.session_id = ""
            self._note_handshake_error(exc, "connect")
            raise
        session_id = ""
        if isinstance(reply, dict):
            session_id = str(reply.get("session_id") or "").strip()
        if not session_id:
            self.connected = False
            self.session_id = ""
            self.connection = "waiting"
            self.block_reason = "server connect did not return a session id"
            self.last_error = self.block_reason
            self.publish_status()
            raise ApiError(0, {"error": self.block_reason}, False)
        self.session_id = session_id
        self.http.auth_blocked = False
        self.http.invalid = False
        self.connected = True
        self.connection = "connected"
        self.last_error = ""
        self.block_reason = ""
        self._enroll_attempt = 0
        if isinstance(reply, dict):
            server_hero = str(reply.get("hero") or "")
            if server_hero and server_hero != self.hero:
                self.hero = server_hero
                if not apply_server_hero(self.cfg, server_hero):
                    self.block_reason = "server selected an unknown hero %s" % server_hero
                    self.ready = False
                self.recompute_fingerprint()
            if reply.get("map_revision") is not None:
                self.revision = int(reply.get("map_revision") or 0)
        self.log.info("Connected as %s (%s) for %s / %s / hero %s",
                      self.identity["display_name"], self.identity["device_id"], self.map_id, self.mode, self.hero or "(server)")

    def _apply_cached_hero(self):
        manifest = self.cache.read_manifest() or {}
        hero = self.hero or str(manifest.get("hero") or "")
        if hero:
            self.hero = hero
            apply_server_hero(self.cfg, hero)
            self.recompute_fingerprint()

    def full_sync(self):
        """Inventory, uploads the server asked for, then the server's current artifacts.

        When a session is already live, that session is reused. Otherwise the handshake
        runs first. Nothing that needs a session is sent while approval is still pending.
        """
        with self._net:
            if self._closed:
                return
            if self.connection in ("auth_failed", "identity_conflict"):
                self.publish_status()
                return
            if not self._session_live_locked():
                if not self._ensure_session_locked():
                    self.publish_status()
                    return
            try:
                self._full_sync_locked()
            except ApiError as exc:
                if self._closed:
                    return
                if exc.status == 401:
                    self.session_id = ""
                    self.connected = False
                    self.connection = "stale_session"
                if exc.status == 401 and self._ensure_session_locked():
                    try:
                        self._full_sync_locked()
                        return
                    except ApiError as again:
                        self._note_handshake_error(again, "sync")
                        return
                self._note_handshake_error(exc, "sync")

    def _full_sync_locked(self):
        """Caller holds the handshake lock and a live session. Does not open another session."""
        if not self._session_live_locked():
            return
        prior = self.connection
        self.connection = "syncing"
        self.publish_status()
        merged = {"already_stored": [], "conflicts": [], "upload": [], "models": [], "knowledge": [], "geometry": []}
        try:
            self._full_sync_body(merged)
        except BaseException:
            if not self._closed and self.connection == "syncing":
                self.connected = False
                self.connection = prior if prior not in ("syncing", "connected") else "stale_session"
            raise
        self.last_sync = utc_now()
        self.sync_requested = False
        if not self._closed:
            self.connected = True
            self.connection = "connected"
            self.last_error = ""
        self.publish_status()

    def _full_sync_body(self, merged):
        for body in pack_inventory(self.inventory_body()):
            _status, reply, _hdr = self.http.call("POST", API + "/sync/inventory", body=body)
            if not isinstance(reply, dict):
                continue
            for key in merged:
                merged[key].extend(reply.get(key) or [])
            # `known` is the older name for the conflicts list.
            merged["conflicts"].extend(reply.get("known") or [])
        for item in merged["already_stored"]:
            self._apply_server_record(item)
        for item in merged["conflicts"]:
            self._apply_server_record(item)
        for item in merged["upload"]:
            if item.get("kind") != "game":
                self._send_requested(item)
        for spec in _unique_specs(merged["geometry"]):
            if spec.get("map_id") not in (None, "", self.map_id):
                continue
            self._fetch_bytes("geometry", spec)
        self.recompute_fingerprint()
        pinned_model = ""
        for spec in _unique_specs(merged["models"]):
            if spec.get("map_id") not in (None, "", self.map_id):
                continue
            if spec.get("fingerprint") and spec.get("fingerprint") != self.fingerprint:
                continue
            self._fetch_model(spec)
            pinned_model = str(spec.get("model_id") or spec.get("id") or pinned_model)
        for spec in _unique_specs(merged["knowledge"]):
            if spec.get("map_id") not in (None, "", self.map_id):
                continue
            if spec.get("fingerprint") and spec.get("fingerprint") != self.fingerprint:
                continue
            self._fetch_bytes("knowledge", spec, model_id=pinned_model)
        self._fetch_reference()
        self._upload_pending_all()
        self.publish_status()

    def inventory_body(self):
        """Every local map the cache knows about, plus legacy run files. No credentials."""
        maps = {}
        root = os.path.join(self.runs, "_distributed", "maps")
        if os.path.isdir(root):
            for name in sorted(os.listdir(root)):
                maps[name] = {"map_id": name, "games": [], "unsent_packets": [], "legacy": {}, "model": {}}
        maps.setdefault(self.map_id, {"map_id": self.map_id, "games": [], "unsent_packets": [], "legacy": {}, "model": {}})
        for _name, journal in self._journals():
            for map_id, rows in journal.by_map().items():
                bucket = maps.setdefault(map_id, {"map_id": map_id, "games": [], "unsent_packets": [], "legacy": {}, "model": {}})
                for row in rows:
                    bucket["games"].append({"game_id": row["game_id"], "sha256": row["sha256"], "uploaded": row["uploaded"]})
                    if not row["uploaded"]:
                        bucket["unsent_packets"].append({
                            "game_id": row["game_id"], "sha256": row["sha256"], "bytes": row["bytes"]})
        self._add_legacy(maps)
        return {
            "device_id": self.identity["device_id"],
            "session_id": self.session_id,
            "requested_at": utc_now(),
            "maps": list(maps.values()),
        }

    def _known_profiles(self):
        """Exact (map, mode) folders this trainer may offer. Other names are not guessed onto a map."""
        profiles = {(self.map_id, self.mode)}
        extra = (self.cfg.get("distributed") or {}).get("profiles") or []
        if isinstance(extra, list):
            for row in extra:
                if isinstance(row, dict) and row.get("map_id") and row.get("mode"):
                    profiles.add((safe_id(str(row["map_id"]), "map id"), str(row["mode"])))
        return profiles

    def _canonical_run(self, map_id, mode):
        return "%s__%s" % (map_id, mode)

    def _retired_run(self, name):
        low = name.lower()
        return name.count("__") != 1 or "retired" in low or "backup" in low

    def _add_legacy(self, maps):
        """Offer only the exact configured run folder for each known profile.

        A retired or backup folder must not replace that entry, even when its name sorts later.
        Folders that do not match a known profile stay out of the map inventory.
        """
        self.legacy_problems = []
        if not os.path.isdir(self.runs):
            return
        profiles = self._known_profiles()
        chosen = {}
        for name in sorted(os.listdir(self.runs)):
            if name.startswith("_"):
                continue
            folder = os.path.join(self.runs, name)
            if not os.path.isdir(folder):
                continue
            if self._retired_run(name):
                continue
            map_id, mode = name.split("__", 1)
            if (map_id, mode) not in profiles:
                continue
            if map_id in chosen:
                continue
            legacy = self._legacy_folder(folder, name)
            legacy["unknown_ancestry"] = False
            legacy["run"] = name
            chosen[map_id] = legacy
        for map_id, legacy in chosen.items():
            bucket = maps.setdefault(map_id, {"map_id": map_id, "games": [], "unsent_packets": [], "legacy": {}, "model": {}})
            bucket["legacy"] = legacy
            if legacy.get("model"):
                # Hash only. Local weights are never uploaded.
                bucket["model"] = dict(legacy["model"])

    def _legacy_folder(self, folder, name):
        legacy = {}
        for label, filename in (("replay", "replay.npz"), ("knowledge", "knowledge.json"), ("model", "model.npz")):
            path = os.path.join(folder, filename)
            if not os.path.isfile(path):
                continue
            try:
                size = os.path.getsize(path)
                with open(path, "rb") as fh:
                    digest = sha256_bytes(fh.read())
            except OSError as exc:
                note = "runs/%s/%s could not be read (%s) and was left in place" % (name, filename, type(exc).__name__)
                self.legacy_problems.append(note)
                self.log.warning("%s", note)
                continue
            entry = {
                "present": True,
                "sha256": digest,
                "bytes": int(size),
                "path_label": "runs/%s/%s" % (name, filename),
                "informational": label == "model",
            }
            if label != "model" and size > MAX_UPLOAD_BYTES:
                entry["oversized"] = True
                note = "runs/%s/%s is %d bytes, over the %d byte upload limit, and was left in place" % (
                    name, filename, size, MAX_UPLOAD_BYTES)
                self.legacy_problems.append(note)
                self.log.warning("%s", note)
            legacy[label] = entry
        return legacy

    def _run_inside(self, folder):
        """A single run-folder name inside runs/, or None when the path is not safe to read."""
        if not folder or folder in (".", "..") or os.path.basename(folder) != folder:
            return None
        if any(ch in folder for ch in "/\\:"):
            return None
        root = os.path.realpath(self.runs)
        path = os.path.realpath(os.path.join(self.runs, folder))
        try:
            if os.path.commonpath([root, path]) != root:
                return None
        except ValueError:
            return None
        if path == root or not os.path.isdir(path):
            return None
        return path

    def _journals(self):
        """One journal per map, so a pending game keeps the map it was played on."""
        found = []
        root = os.path.join(self.runs, "_distributed", "maps")
        if os.path.isdir(root):
            for name in sorted(os.listdir(root)):
                path = os.path.join(root, name, "queue", "journal.jsonl")
                if not os.path.isfile(path):
                    continue
                found.append((name, self.journal if name == self.map_id else Journal(path)))
        if not any(name == self.map_id for name, _journal in found):
            found.append((self.map_id, self.journal))
        return found

    def _upload_pending_all(self):
        for map_id, journal in self._journals():
            for row in journal.pending():
                # Upload through the journal that owns the row so its status is the one that gets saved.
                owner = self.journal if map_id == self.map_id else journal
                saved = self.journal
                self.journal = owner
                try:
                    self._upload_game(row.get("map_id") or map_id, row.get("game_id") or "")
                finally:
                    self.journal = saved

    def _apply_server_record(self, item):
        """Reconcile one inventory or status record. A hash mismatch is never marked delivered."""
        if not isinstance(item, dict):
            return
        map_id = str(item.get("map_id") or "")
        game_id = str(item.get("game_id") or "")
        server_sha = str(item.get("sha256") or "")
        if not map_id or not game_id or not server_sha:
            return
        for _name, journal in self._journals():
            row = journal.get(map_id, game_id)
            if row is None:
                continue
            local = str(row.get("sha256") or "")
            if local.lower() != server_sha.lower():
                row["status"] = "conflict"
                row["last_error"] = "server has different bytes for this game id"
            elif item.get("stored") is True:
                row["status"] = "stored"
                row["review_state"] = str(item.get("review_state") or row.get("review_state") or "")
                row["training"] = str(item.get("training") or row.get("training") or "")
                row["duplicate"] = bool(item.get("duplicate"))
            else:
                return
            try:
                journal.upsert(row)
            except DiskGuard:
                self.log.error("could not record an existing receipt; the local zip is kept")
            return

    def _send_requested(self, item):
        kind = str(item.get("kind") or "game")
        map_id = str(item.get("map_id") or self.map_id)
        if kind == "model":
            self.log.info("Refusing to upload local weights. A model hash is informational only.")
            return
        if kind == "game":
            self._upload_game(map_id, str(item.get("game_id") or ""), forced=True)
            return
        if kind in ("legacy_replay", "legacy_knowledge"):
            self._upload_legacy(item)

    def _upload_legacy(self, item):
        label = "replay.npz" if item.get("kind") == "legacy_replay" else "knowledge.json"
        # The server names the run folder. We only read a canonical profile folder inside runs/.
        folder = str(item.get("run") or "")
        path_dir = self._run_inside(folder)
        map_id = str(item.get("map_id") or "")
        mode = str(item.get("mode") or "")
        if not mode and folder.count("__") == 1:
            named_map, named_mode = folder.split("__", 1)
            if named_map == map_id:
                mode = named_mode
        expected = self._canonical_run(map_id, mode) if map_id and mode else ""
        if path_dir is None or not expected or folder != expected or (map_id, mode) not in self._known_profiles() or self._retired_run(folder):
            note = "legacy import skipped: %s is not the canonical %s run" % (folder or "(missing)", map_id or "map")
            self.legacy_problems.append(note)
            self.log.warning("%s", note)
            return
        if item.get("unknown_ancestry"):
            self.log.warning("legacy import skipped: %s has unknown ancestry", folder)
            return
        path = os.path.join(path_dir, label)
        if not os.path.isfile(path):
            note = "legacy import skipped: %s is missing and was not replaced" % path
            self.legacy_problems.append(note)
            self.log.warning("%s", note)
            return
        try:
            size = os.path.getsize(path)
        except OSError as exc:
            note = "legacy import skipped: %s could not be read (%s) and was left in place" % (path, type(exc).__name__)
            self.legacy_problems.append(note)
            self.log.warning("%s", note)
            return
        if size > MAX_UPLOAD_BYTES:
            note = "legacy import skipped: %s is %d bytes, over the %d byte limit, and was left in place" % (
                path, size, MAX_UPLOAD_BYTES)
            self.legacy_problems.append(note)
            self.log.warning("%s", note)
            return
        try:
            with open(path, "rb") as fh:
                data = fh.read()
        except OSError as exc:
            note = "legacy import skipped: %s could not be read (%s) and was left in place" % (path, type(exc).__name__)
            self.legacy_problems.append(note)
            self.log.warning("%s", note)
            return
        digest = sha256_bytes(data)
        want = str(item.get("sha256") or "")
        if want and want.lower() != digest.lower():
            note = "legacy import skipped: %s no longer matches the hash that was offered" % folder
            self.legacy_problems.append(note)
            self.log.warning("%s", note)
            return
        headers = {
            "X-Map-Id": map_id,
            "X-Kind": str(item.get("kind")),
            "X-Sha256": digest,
            "X-Filename": label,
            "X-Unknown-Ancestry": "0",
            "Content-Type": "application/octet-stream",
        }
        _status, reply, _hdr = self.http.call("POST", API + "/sync/import", raw=data, headers=headers, timeout=120.0)
        self._remember_legacy(item, reply, digest, len(data))

    def _remember_legacy(self, item, reply, digest, size):
        """A historical file is an archive for the server to inspect, not a new training job."""
        body = reply if isinstance(reply, dict) else {}
        review = str(body.get("review_state") or "held")
        training = str(body.get("training") or "not_promised")
        row = {
            "map_id": str(item.get("map_id") or ""),
            "kind": str(item.get("kind") or ""),
            "sha256": digest,
            "bytes": int(size),
            "review_state": review,
            "training": training,
            "stored": body.get("stored") is True,
            "duplicate": bool(body.get("duplicate")),
        }
        self.legacy_receipts = [old for old in self.legacy_receipts
                                if not (old.get("map_id") == row["map_id"] and old.get("kind") == row["kind"]
                                        and old.get("sha256") == digest)]
        self.legacy_receipts.append(row)
        self.log.info("Historical %s for %s stored as %s (%s). It is not a new training job.",
                      row["kind"], row["map_id"], review, training)

    def _fetch_model(self, spec):
        model_id = str(spec.get("model_id") or spec.get("id") or "")
        want = str(spec.get("sha256") or "")
        if want and want == self.cache.model_sha() and not self.corrupt_block:
            self.active = dict(spec)
            self.log.info("Server model %s is already the verified cache. Bytes reused.", model_id or want[:12])
            return
        query = {"map_id": self.map_id, "fingerprint": self.fingerprint}
        path = API + "/models/" + model_id if model_id else API + "/models/latest"
        try:
            _status, data, hdrs = self.http.call("GET", path, query=query, accept_raw=True, timeout=120.0)
        except ApiError as exc:
            if exc.status == 404:
                self.block_reason = "server has no compatible model for this map yet"
                self.ready = False
                return
            raise
        if isinstance(data, dict):
            self.block_reason = str(data.get("error") or data.get("reason") or "model was not a weight file")
            return
        announced = header_value(hdrs, "X-Sha256") or want
        ok, staged, err = self.cache.stage("model", model_id or "latest", data, announced or want)
        if not ok:
            self.corrupt_block = True
            self.block_reason = err or "corrupt model download"
            self.ready = False
            self.log.error("Model download rejected. The previous cache is unchanged. %s", self.block_reason)
            return
        manifest = {
            "model_id": model_id,
            "version": spec.get("version"),
            "sha256": announced or sha256_bytes(data),
            "schema": spec.get("schema") or "btd6ai-npz-1",
            "hero": self.hero,
            "map_id": self.map_id,
            "fingerprint": self.fingerprint,
            "mode": self.mode,
        }
        # A higher number already on disk does not win. The server's file is the brain.
        if self.in_game:
            self.staged_model = {"path": staged, "manifest": manifest}
            self.log.info("A new model arrived during a game. It stays staged until this game ends.")
            return
        self._activate_staged(staged, manifest)

    def _activate_staged(self, path, manifest):
        ok, err = self.cache.activate_model(path, manifest)
        if not ok:
            self.corrupt_block = True
            self.block_reason = err
            self.ready = False
            self.log.error("%s", err)
            return
        self.corrupt_block = False
        self.block_reason = ""
        self.active = dict(manifest)
        self.staged_model = None
        self.installed = False
        self.log.info("Activated server model %s version %s", manifest.get("model_id"), manifest.get("version"))

    def _fetch_bytes(self, kind, spec, model_id=""):
        paths = []
        if kind == "knowledge":
            # The model id pins the knowledge to the weights inventory just selected.
            if model_id:
                paths.append(API + "/models/" + model_id + "/knowledge")
            paths.append(API + "/knowledge/latest")
        else:
            paths.append(API + "/maps/" + str(spec.get("map_id") or self.map_id))
        query_fp = self.fingerprint
        if kind == "geometry" and not self.cache.read_geometry():
            # The fingerprint is computed from this file, so the first request cannot name it yet.
            query_fp = ""
        data = None
        hdrs = {}
        for path in paths:
            try:
                _status, data, hdrs = self.http.call(
                    "GET", path, query={"map_id": spec.get("map_id") or self.map_id, "fingerprint": query_fp},
                    accept_raw=True)
                break
            except ApiError as exc:
                if exc.status == 404 and path != paths[-1]:
                    continue
                if exc.status == 404:
                    return
                raise
        if not isinstance(data, (bytes, bytearray)):
            self.corrupt_block = True
            self.block_reason = "corrupt %s download; the body was not raw bytes" % kind
            self.ready = False
            self.log.error(self.block_reason)
            return
        blob = bytes(data)
        want = str(spec.get("sha256") or header_value(hdrs, "X-Sha256") or "")
        if want and sha256_bytes(blob) != want:
            self.corrupt_block = True
            self.block_reason = "corrupt %s download; the previous copy is unchanged" % kind
            self.ready = False
            self.log.error(self.block_reason)
            return
        ok, staged, err = self.cache.stage(kind, "latest", blob, sha256_bytes(blob))
        if not ok:
            self.block_reason = err
            return
        if self.in_game:
            self.staged_files[kind] = staged
            return
        self.cache.activate_json(kind, staged, sha256_bytes(blob))
        if kind == "geometry":
            self.recompute_fingerprint()

    def _fetch_reference(self):
        """Optional calibration image. A missing route leaves local calibration as it is."""
        try:
            _status, data, _hdrs = self.http.call(
                "GET", API + "/maps/" + self.map_id + "/reference", accept_raw=True, timeout=60.0)
        except ApiError:
            return
        if not isinstance(data, (bytes, bytearray)) or not data:
            return
        dest = os.path.join(cache_dir(self.runs, self.map_id, "geometry"), "reference.jpg")
        try:
            os.makedirs(os.path.dirname(dest), exist_ok=True)
            tmp = dest + ".tmp"
            with open(tmp, "wb") as fh:
                fh.write(data)
                fh.flush()
                os.fsync(fh.fileno())
            os.replace(tmp, dest)
        except OSError:
            self.log.info("the map reference image could not be saved; calibration is unchanged")

    # ---------------------------------------------------------------- weights
    def attach(self, agent, env):
        """Load the verified server weights into memory. Never writes them back."""
        agent.distributed = True
        errors, _hidden = compatibility_errors(env.model)
        if errors:
            self.ready = False
            self.block_reason = "; ".join(errors)
            self.hud["task"] = "incompatible brain"
            self.log.error("Distributed play is blocked: %s", self.block_reason)
            self.publish_status()
            return False
        if self.corrupt_block:
            self.ready = False
            self.publish_status()
            return False
        if str(self.block_reason).startswith("server selected an unknown hero"):
            self.ready = False
            self.publish_status()
            return False
        if self.connection in ("pending_approval", "auth_failed", "identity_conflict"):
            self.ready = False
            self.publish_status()
            return False
        if not self.cache.has_verified_model():
            self.ready = False
            if self.connection == "offline_cache":
                self.block_reason = "offline cache failed verification"
            elif not self.block_reason:
                self.block_reason = "waiting for the server to publish a compatible model"
            self.hud["task"] = "waiting for model"
            self.log.info(self.block_reason)
            self.publish_status()
            return False
        if self.connection == "waiting" and not self.allow_offline:
            self.ready = False
            self.publish_status()
            return False
        try:
            agent.install_published(self.cache.active_model_path())
        except Exception as exc:
            self.ready = False
            self.corrupt_block = True
            self.block_reason = "could not activate the server model: %s" % exc
            self.log.error(self.block_reason)
            self.publish_status()
            return False
        self.installed = True
        self.block_reason = ""
        self.ready = self.connection in ("connected", "offline_cache") and not self.corrupt_block
        if not self.active:
            self.active = self.cache.read_manifest() or {}
        self.hud["task"] = "ready"
        self.publish_status()
        return self.ready

    def ready_for_game(self):
        if self.killed or self.corrupt_block or self.block_reason:
            return False
        if not self.installed or not self.ready:
            return False
        return self.connection in ("connected", "offline_cache")

    def promote_pending(self, agent, env):
        """Between games: a staged server model becomes the one the next game uses."""
        if self.staged_model:
            staged = self.staged_model
            self.staged_model = None
            self._activate_staged(staged["path"], staged["manifest"])
        for kind, path in list(self.staged_files.items()):
            try:
                with open(path, "rb") as fh:
                    blob = fh.read()
            except OSError:
                continue
            self.cache.activate_json(kind, path, sha256_bytes(blob))
        self.staged_files = {}
        if self.cache.read_geometry():
            self.recompute_fingerprint()
        self.attach(agent, env)

    # ---------------------------------------------------------------- play
    def begin_game(self, env, agent):
        self.promote_pending(agent, env)
        if not self.ready_for_game():
            return False
        self.game_id = str(uuid.uuid4())
        self.game_started = time.time()
        self.in_game = True
        self.frozen = {
            "model_id": str((self.active or {}).get("model_id") or ""),
            "model_sha256": str((self.active or {}).get("sha256") or self.cache.model_sha()),
            "version": (self.active or {}).get("version"),
            "map_revision": int(self.revision),
            "fingerprint": self.fingerprint,
            "hero": self.hero,
            "mode": self.mode,
            "map_id": self.map_id,
        }
        try:
            self.knowledge_before = snapshot_knowledge(env.model.k)
        except Exception:
            self.knowledge_before = {}
        self.recorder = GameRecorder(_local_field(self.cfg, self.cache.read_geometry()))
        trace.set_sink(self.recorder.on_trace)
        trace.note("hero_reset", hero=self.hero, as_tower=True, phase="game_start")
        self.hud["task"] = "in game"
        started = {
            "game_id": self.game_id,
            "device_id": self.identity["device_id"],
            "session_id": self.session_id,
            "map_id": self.map_id,
            "map_revision": self.frozen["map_revision"],
            "mode": self.mode,
            "hero": self.hero,
            "fingerprint": self.fingerprint,
            "model_id": self.frozen["model_id"],
            "started_at": utc_now(),
            "exploration": self.explore_percent,
        }
        if self.connected and self.session_id and self.connection == "connected" and not self.http.auth_blocked:
            try:
                self.http.call("POST", API + "/games/start", body=started)
            except ApiError as exc:
                # A missing live start is allowed. The upload still uses the same game id.
                detail = public_error(exc.body, self.identity.get("trainer_token") or "")
                self.log.warning("game start was not acknowledged (%s %s). The game will still upload.", exc.status, detail)
                if self._closed:
                    pass
                elif exc.status == 401:
                    self.connected = False
                    self.session_id = ""
                    self.connection = "stale_session"
                    self.last_error = ("HTTP 401 %s" % detail).strip()
                elif exc.status == 403:
                    self.connected = False
                    self.http.auth_blocked = False
                    self.session_id = ""
                    self.connection = "pending_approval"
                    self.block_reason = detail or "waiting for the host to approve this trainer"
                    self._schedule_enroll()
        self.publish_status()
        return True

    def note_step(self, env, obs, mask, action, reason, info):
        if self.recorder is None:
            return
        self.recorder.note_step(env, obs, mask, action, reason, info)
        self.hud["round"] = int(getattr(env, "rounds_done", 0) or 0)
        self.hud["lives"] = int(getattr(env, "lives", 0) or 0)
        self.hud["money"] = int(getattr(env, "money", 0) or 0)

    def finish(self, env, agent, outcome, result=None):
        """Seal rewards, write the zip, and upload. Outcome is never rewritten into a defeat."""
        trace.set_sink(None)
        self.in_game = False
        if outcome not in ("victory", "defeat", "abort", "crash", "tracking_loss", "timeout"):
            outcome = "abort"
        arrays = episode_arrays(agent)
        recorder = self.recorder or GameRecorder()
        if getattr(env, "model", None) is not None:
            for tw in env.model.towers:
                if tw.pops is None:
                    recorder.pops.append({
                        "at": utc_now(), "tower": env.model.name(tw.t), "slot": int(tw.slot),
                        "pops": None, "state": "unknown"})
                else:
                    recorder.pops.append({
                        "at": utc_now(), "tower": env.model.name(tw.t), "slot": int(tw.slot),
                        "pops": int(tw.pops), "state": "read"})
        try:
            after = snapshot_knowledge(env.model.k)
            keys = tuple(getattr(env.model.k, "KEYS", ()) or ())
        except Exception:
            after, keys = {}, ()
        delta = knowledge_delta(self.knowledge_before, after, keys)
        ledger = getattr(env, "ledger", None)
        rewards = {
            "steps": recorder.rewards,
            "final": ledger.as_dict() if ledger is not None else {},
            "adjustments_finalized": True,
            "defeat_penalty_applied": outcome == "defeat",
            "scoring_unchanged": True,
        }
        partial = outcome not in ("victory", "defeat") or bool(arrays.get("partial"))
        meta = {
            "schema": "btd6ai.gamezip.v1",
            "game_id": self.game_id or str(uuid.uuid4()),
            "trainer_id": self.trainer_id,
            "device_id": self.identity["device_id"],
            "display_name": self.identity["display_name"],
            "map_id": self.frozen.get("map_id") or self.map_id,
            "map_revision": self.frozen.get("map_revision", self.revision),
            "fingerprint": self.frozen.get("fingerprint") or self.fingerprint,
            "mode": self.frozen.get("mode") or self.mode,
            "hero": self.frozen.get("hero") or self.hero,
            "model_id": self.frozen.get("model_id") or "",
            "model_sha256": self.frozen.get("model_sha256") or "",
            "started_at": utc_now() if not self.game_started else datetime.fromtimestamp(self.game_started, timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "ended_at": utc_now(),
            "exploration": self.explore_percent,
            "exploration_changes": recorder.exploration_changes,
            "client_version": CLIENT_VERSION,
            "protocol_version": PROTOCOL_VERSION,
            "monkey_knowledge": False,
        }
        result_body = {
            "outcome": outcome,
            "last_round": int(getattr(env, "rounds_done", 0) or 0),
            "partial": partial,
            "technical_failure": outcome in ("abort", "crash", "tracking_loss", "timeout"),
            "summary": result or {},
        }
        diagnostics = recorder.diagnostics(outcome)
        try:
            blob, manifest = build_zip(
                meta, recorder.actions, {"events": recorder.towers}, recorder.pops, rewards,
                delta, result_body, diagnostics, arrays)
            dest = os.path.join(cache_dir(self.runs, meta["map_id"], "games"), meta["game_id"] + ".zip")
            write_zip(dest, blob)
        except DiskGuard as exc:
            self.last_error = "disk full; the game is kept in memory and was not deleted: %s" % exc
            self.log.error(self.last_error)
            self.publish_status()
            return None
        digest = sha256_bytes(blob)
        row = {
            "game_id": meta["game_id"],
            "map_id": meta["map_id"],
            "sha256": digest,
            "fingerprint": meta.get("fingerprint") or "",
            "model_id": meta.get("model_id") or "",
            "path": dest,
            "bytes": len(blob),
            "status": "pending",
            "review_state": "",
            "created_at": utc_now(),
            "attempts": 0,
        }
        try:
            self.journal.upsert(row)
        except DiskGuard:
            self.log.error("could not update the upload journal; the zip at %s is kept", dest)
        self._upload_game(meta["map_id"], meta["game_id"])
        self._note_archive(outcome, partial)
        self.game_id = ""
        self.recorder = None
        self.hud["task"] = "between games"
        self.publish_status()
        return digest

    def _note_archive(self, outcome, partial):
        """A stored packet is not the same thing as a game the server trained on."""
        review = self.review if isinstance(self.review, dict) else {}
        state = str(review.get("review_state") or "")
        training = str(review.get("training") or "")
        reason = public_error({"reason": review.get("reason")} if review.get("reason") else {},
                              self.identity.get("trainer_token") or "")
        if outcome not in ("victory", "defeat") or partial or training in ("not_promised", "archived", "held"):
            text = "Archived without training (%s" % outcome
            if state or training:
                text += ", %s" % " / ".join(part for part in (state, training) if part)
            text += "). A stored packet is not a trained game. The model stays frozen until the next game."
            if reason:
                text += " " + reason
            self.archive_note = text
        elif training:
            self.archive_note = "Server training status: %s." % training
        else:
            self.archive_note = ""

    def _defer_upload(self, row, reason):
        """Keep the zip pending. A 2xx without a matching receipt is not delivery."""
        attempts = int(row.get("attempts") or 1)
        delay = min(30.0, 0.5 * (2 ** max(0, attempts - 1)))
        row["status"] = "pending"
        row["last_error"] = reason
        row["next_try"] = time.time() + delay
        try:
            self.journal.upsert(row)
        except DiskGuard:
            pass
        self.log.warning("upload of %s not confirmed (%s). The zip is kept.", row.get("game_id"), reason)

    def _remember_receipt(self, row, reply, blob):
        review = str((reply or {}).get("review_state") or "")
        row["status"] = "stored"
        row["review_state"] = review
        row["training"] = str((reply or {}).get("training") or "")
        row["duplicate"] = bool((reply or {}).get("duplicate"))
        row["last_error"] = ""
        self.review = reply if isinstance(reply, dict) else {}
        if review in ("held", "rejected"):
            held = os.path.join(cache_dir(self.runs, row.get("map_id") or self.map_id, "held"), row["game_id"] + ".zip")
            try:
                write_zip(held, blob)
            except DiskGuard:
                pass
            self.log.info("Server %s game %s. The zip stays available for review and is not used for training.", review, row["game_id"])
        try:
            self.journal.upsert(row)
        except DiskGuard:
            self.log.error("receipt could not be journaled; the zip is kept and will be offered again")

    def _reconcile_upload(self, row, game_id, digest, map_id, blob):
        """A lost receipt can be closed from the status route without posting the zip again."""
        try:
            _status, reply, _hdr = self.http.call("GET", API + "/games/" + game_id + "/status")
        except ApiError as exc:
            if exc.status == 404:
                return False
            return False
        if not isinstance(reply, dict):
            return False
        server_sha = str(reply.get("sha256") or "")
        if server_sha and server_sha.lower() != str(digest).lower():
            row["status"] = "conflict"
            row["last_error"] = "server has different bytes for this game id"
            try:
                self.journal.upsert(row)
            except DiskGuard:
                pass
            return True
        if receipt_matches(reply, game_id, digest, map_id):
            self._remember_receipt(row, reply, blob)
            return True
        return False

    def _upload_game(self, map_id, game_id, forced=False):
        row = self.journal.get(map_id, game_id)
        if row is None or not row.get("path"):
            return None
        if row.get("status") == "stored" and not forced:
            return row
        if row.get("status") in ("conflict", "invalid"):
            return row
        nxt = row.get("next_try")
        if nxt and float(nxt) > time.time() and not forced:
            return None
        try:
            with open(row["path"], "rb") as fh:
                blob = fh.read()
        except OSError as exc:
            self.log.warning("upload skipped, file missing: %s", exc)
            return None
        if len(blob) > MAX_UPLOAD_BYTES:
            row["status"] = "invalid"
            row["last_error"] = "zip exceeds 32 MiB; it was kept locally and not sent"
            try:
                self.journal.upsert(row)
            except DiskGuard:
                pass
            self.log.error(row["last_error"])
            return None
        digest = sha256_bytes(blob)
        archived = _archived_identity(blob)
        # The journal row keeps the map and game id it was created with.
        # The headers follow the zip, so a later map switch cannot relabel the packet.
        send_map = archived.get("map_id") or str(row.get("map_id") or map_id)
        send_game = archived.get("game_id") or str(row.get("game_id") or game_id)
        send_fp = archived.get("fingerprint") or str(row.get("fingerprint") or "")
        send_model = archived.get("model_id") or str(row.get("model_id") or "")
        if self._reconcile_upload(row, send_game, digest, send_map, blob):
            return row
        headers = {
            "Content-Type": "application/zip",
            "X-Game-Id": send_game,
            "X-Map-Id": send_map,
            "X-Sha256": digest,
        }
        if send_fp:
            headers["X-Fingerprint"] = send_fp
        if send_model:
            headers["X-Model-Id"] = send_model
        row["attempts"] = int(row.get("attempts") or 0) + 1
        try:
            _status, reply, _hdr = self.http.call("POST", API + "/games/upload", raw=blob, headers=headers, timeout=120.0)
        except ApiError as exc:
            row["last_error"] = "HTTP %s" % exc.status
            if exc.status == 409:
                row["status"] = "conflict"
            elif exc.status in (400, 422):
                row["status"] = "invalid"
            else:
                self._defer_upload(row, "HTTP %s" % exc.status)
                return None
            try:
                self.journal.upsert(row)
            except DiskGuard:
                pass
            self.log.warning("upload of %s not confirmed (%s). The zip is kept.", send_game, exc.status)
            return None
        except DiskGuard:
            return None
        if not receipt_matches(reply, send_game, digest, send_map):
            self._defer_upload(row, "receipt did not match this game")
            return None
        self._remember_receipt(row, reply, blob)
        return reply

    # ---------------------------------------------------------------- controls
    def poll(self, env, agent):
        self._drain_inbox(env, agent)
        with self._lock:
            queued = list(self._ws_queue)
            self._ws_queue.clear()
        for cmd in queued:
            self.handle_command(cmd, env, agent, source="remote")
        self._apply_exploration(agent)
        self.enforce_hold(env)
        self._live_alignment(env)
        if self.sync_requested and not self.in_game:
            self._consume_sync()
        self.publish_status()

    def _apply_exploration(self, agent):
        if agent is None or self._explore_pending is None:
            return
        percent = self._explore_pending
        self._explore_pending = None
        agent.explore_override = float(percent) / 100.0
        self.explore_percent = float(percent)
        index = len(self.recorder.actions) if self.recorder is not None else 0
        if self.recorder is not None:
            self.recorder.note_exploration(percent, index)
        self.log.info("Exploration is now %.1f%% (from the next decision)", percent)

    def automation_held(self):
        return bool(self.paused or self.killed)

    def enforce_hold(self, env=None):
        from btd6ai import failsafe, livefeed
        held = self.automation_held()
        try:
            failsafe.get().hold_automation = held
        except Exception:
            pass
        if not held:
            return
        path = livefeed.pause_path(self.runs)
        os.makedirs(os.path.dirname(path), exist_ok=True)
        if not os.path.isfile(path):
            try:
                with open(path, "w", encoding="utf-8") as fh:
                    fh.write("killed" if self.killed else "paused")
            except OSError:
                pass
        if env is not None and self.killed:
            release_inputs(env)

    def _live_alignment(self, env):
        if env is None or getattr(env, "game", None) is None or self.killed:
            return
        problems = self.alignment_problems()
        if problems and not self.paused:
            self.paused = True
            self.hud["task"] = "paused: " + ",".join(problems)
            release_inputs(env)
            self.log.info("Input suspended (%s). Automation resumes only after a check passes.", ", ".join(problems))

    def alignment_problems(self):
        from btd6ai import winutil
        expected = self.cfg.get("screen") or {}
        expected_screen = (int(expected.get("w") or 0), int(expected.get("h") or 0))
        actual = _measured_screen()
        if actual == (0, 0):
            actual = None
            expected_screen = None
        focused = None
        if getattr(self, "_check_focus", True):
            try:
                focused = winutil.foreground_state()
            except Exception:
                focused = None
        if getattr(self.args, "sim", False):
            focused = None
        return alignment_problems(expected_screen, actual, self.cfg.get("dpi"), _measured_dpi(), focused)

    def take_skip(self):
        armed = self.skip_armed
        self.skip_armed = False
        return armed

    def _queue_command(self, cmd):
        cmd = normalize_command(cmd)
        if not cmd:
            return
        cid = str(cmd.get("id") or "")
        if cid and cid in self._seen:
            return
        with self._lock:
            if cid and any(str(item.get("id") or "") == cid for item in self._ws_queue):
                return
            self._ws_queue.append(cmd)

    def handle_command(self, cmd, env=None, agent=None, source="remote"):
        cmd = normalize_command(cmd)
        if not isinstance(cmd, dict):
            return {"result": "rejected", "reason": "empty command"}
        action = str(cmd.get("action") or cmd.get("op") or "")
        cid = str(cmd.get("id") or "")
        now = datetime.now(timezone.utc)
        if action == "clear_kill":
            if source != "local":
                return self._finish_ack(cmd, "rejected", "only a local operator can clear the kill latch")
            clear_latch(self.runs)
            self.killed = False
            self.hud["task"] = "kill cleared"
            self.log.info("Kill latch cleared locally. Automation stays paused until Resume.")
            return self._finish_ack(cmd, "applied", "latch cleared; still paused")
        if cid and cid in self._seen:
            # One acknowledgement per action id, including when the socket and the heartbeat both deliver it.
            return {"id": cid, "action": action, "result": "rejected", "reason": "duplicate"}
        if command_expired(cmd, now):
            if cid:
                self._seen.add(cid)
            return self._finish_ack(cmd, "timed_out", "expired")
        target = str(cmd.get("device_id") or "")
        if target and target != self.identity["device_id"]:
            return self._finish_ack(cmd, "rejected", "different trainer")
        if action not in ACTIONS:
            if cid:
                self._seen.add(cid)
            return self._finish_ack(cmd, "rejected", "unknown action")
        if cid:
            self._seen.add(cid)
        if source == "remote" and not self.connected and action != "stop":
            # Stop can still be pressed on this PC. A remote command only arrives when we are connected,
            # except a command that was queued and we then lost the link: still apply ones already in hand.
            pass
        if action == "stop":
            self.paused = True
            self.skip_armed = False
            if env is not None:
                release_inputs(env)
            self.hud["task"] = "paused"
            self.enforce_hold(env)
            return self._finish_ack(cmd, "applied", "paused")
        if action == "resume":
            if self.killed:
                return self._finish_ack(cmd, "rejected", "kill latch is set; only a local operator can clear it")
            problems = self.alignment_problems() if env is not None and getattr(env, "game", None) is not None else []
            if problems:
                return self._finish_ack(cmd, "rejected", "not resuming: " + ", ".join(problems))
            self.paused = False
            self._clear_pause_file()
            self.hud["task"] = "in game" if self.in_game else "ready"
            self.enforce_hold(env)
            return self._finish_ack(cmd, "applied", "resumed")
        if action == "skip_round":
            if self.killed or self.paused:
                return self._finish_ack(cmd, "rejected", "no action taken: automation is held")
            if env is None or not round_is_idle(env):
                return self._finish_ack(cmd, "rejected", "no action taken: wave active or state uncertain")
            if env is not None:
                release_inputs(env)
            self.skip_armed = True
            return self._finish_ack(cmd, "applied", "start round once")
        if action == "kill":
            write_latch(self.runs, source)
            self.killed = True
            self.paused = True
            self.skip_armed = False
            if env is not None:
                release_inputs(env)
            self.hud["task"] = "killed"
            self.enforce_hold(env)
            self.log.info("Kill switch latched. The game is left as it is. Only a local clear can release it.")
            return self._finish_ack(cmd, "applied", "latched")
        if action == "sync":
            if self.in_game:
                self.sync_requested = True
                return self._finish_ack(cmd, "applied", "staged until the next game")
            # Ack on this session before any reconnect. A new session expires commands that were not acked.
            acked = self._finish_ack(cmd, "applied", "sync started")
            self.sync_requested = True
            self._consume_sync()
            return acked
        if action == "exploration":
            percent, reason = validate_exploration(cmd.get("params") or {})
            if percent is None:
                return self._finish_ack(cmd, "rejected", reason)
            self._explore_pending = percent
            return self._finish_ack(cmd, "applied", "exploration %.1f%% at the next decision" % percent)
        return self._finish_ack(cmd, "rejected", "not handled")

    def _clear_pause_file(self):
        from btd6ai import livefeed
        path = livefeed.pause_path(self.runs)
        try:
            os.remove(path)
        except OSError:
            pass

    def _finish_ack(self, cmd, result, reason):
        row = {
            "id": str(cmd.get("id") or ""),
            "action": str(cmd.get("action") or cmd.get("op") or ""),
            "result": result,
            "reason": reason,
            "at": utc_now(),
        }
        self.commands.append(row)
        self.commands = self.commands[-20:]
        if row["id"] and self.connected:
            body = {
                "device_id": self.identity["device_id"],
                "session_id": self.session_id,
                "action_id": row["id"],
                "result": result,
                "reason": reason,
                "applied_at": row["at"],
            }
            try:
                self.http.call("POST", API + "/commands/" + row["id"] + "/ack", body=body)
            except ApiError:
                pass
        self.publish_status()
        return row

    def _drain_inbox(self, env, agent):
        folder = inbox_dir(self.runs)
        if not os.path.isdir(folder):
            return
        for name in sorted(os.listdir(folder)):
            if not name.endswith(".json"):
                continue
            path = os.path.join(folder, name)
            try:
                with open(path, encoding="utf-8") as fh:
                    item = json.load(fh)
                os.remove(path)
            except (OSError, ValueError):
                continue
            if not isinstance(item, dict):
                continue
            if item.get("op") == "clear_kill":
                self.handle_command({"action": "clear_kill", "id": item.get("id") or uuid.uuid4().hex}, env, agent, source="local")
                continue
            cmd = item.get("command") if isinstance(item.get("command"), dict) else item
            self.handle_command(cmd, env, agent, source=str(item.get("source") or "local"))

    # ---------------------------------------------------------------- background
    def _start_threads(self):
        if self._threads:
            return
        beat = threading.Thread(target=self._heartbeat_loop, name="btd6-dist-heartbeat", daemon=True)
        live = threading.Thread(target=self._ws_loop, name="btd6-dist-live", daemon=True)
        beat.start()
        live.start()
        self._threads = [beat, live]

    def _consume_sync(self):
        """Run one inventory sync. Simultaneous callers share the handshake and do not open two sessions."""
        with self._net:
            if self._closed:
                self.sync_requested = False
                return
            if not self.sync_requested or self.in_game:
                return
            self.sync_requested = False
            if self.connection in ("auth_failed", "identity_conflict"):
                self.publish_status()
                return
            if not self._session_live_locked():
                if not self._ensure_session_locked():
                    self.publish_status()
                    return
            try:
                self._full_sync_locked()
            except ApiError as exc:
                if self._closed:
                    return
                if exc.status == 401:
                    self.session_id = ""
                    self.connected = False
                    self.connection = "stale_session"
                if exc.status == 401 and self._ensure_session_locked():
                    try:
                        self._full_sync_locked()
                        return
                    except ApiError as again:
                        self._note_handshake_error(again, "sync")
                        return
                self._note_handshake_error(exc, "sync")

    def _heartbeat_loop(self):
        while not self._closed and not self.stop.is_set():
            self.send_heartbeat()
            if self._closed or self.stop.is_set():
                break
            self._wake.wait(self.heartbeat_s)
            self._wake.clear()

    def send_heartbeat(self):
        if self._closed:
            return
        with self._net:
            if self._closed:
                return
            if self.connection in ("auth_failed", "identity_conflict"):
                self.connected = False
                self.publish_status()
                return
            if not self._session_live_locked():
                if not self._ensure_session_locked():
                    self.publish_status()
                    return
                try:
                    self._full_sync_locked()
                except ApiError as exc:
                    if not self._closed:
                        self._note_handshake_error(exc, "sync")
                    return
            self._post_heartbeat_locked(True)

    def _post_heartbeat_locked(self, renew):
        if self._closed or not self.session_id:
            return
        body = {
            "device_id": self.identity["device_id"],
            "session_id": self.session_id,
            "requested_at": utc_now(),
            "state": self.hud.get("task") or "",
            "map_id": self.map_id,
            "mode": self.mode,
            "hero": self.hero,
            "round": self.hud.get("round"),
            "lives": self.hud.get("lives"),
            "money": self.hud.get("money"),
            "task": self.hud.get("task"),
            "game_id": self.game_id or None,
            "exploration": self.explore_percent,
            "active_model_id": (self.active or {}).get("model_id"),
            "outstanding_uploads": self.journal.outstanding(),
            "kill_latched": self.killed,
            "kill_reachable": bool(self.connected and self.session_id),
            "paused": self.paused,
            "pending_model_id": (self.staged_model or {}).get("manifest", {}).get("model_id"),
        }
        try:
            _status, reply, _hdr = self.http.call("POST", API + "/trainers/heartbeat", body=body, timeout=8.0)
        except ApiError as exc:
            if self._closed:
                return
            if exc.status == 401 and renew:
                self.connected = False
                self.session_id = ""
                self.connection = "stale_session"
                detail = public_error(exc.body, self.identity.get("trainer_token") or "")
                self.last_error = ("HTTP 401 %s" % detail).strip()
                if self._ensure_session_locked():
                    try:
                        self._full_sync_locked()
                    except ApiError as again:
                        self._note_handshake_error(again, "sync")
                        return
                    self._post_heartbeat_locked(False)
                return
            self._note_handshake_error(exc, "heartbeat")
            return
        if self._closed:
            return
        self.connected = True
        self.connection = "connected"
        self.last_heartbeat = utc_now()
        self.last_error = ""
        if isinstance(reply, dict):
            for cmd in reply.get("pending_commands") or []:
                self._queue_command(cmd)
        self.publish_status()

    def _ws_loop(self):
        from btd6ai.dist.ws import client_connect
        delay = 1.0
        while not self._closed and not self.stop.is_set():
            if not self.session_id or self.connection in ("pending_approval", "auth_failed", "identity_conflict", "incompatible"):
                self._wake.wait(self.heartbeat_s)
                self._wake.clear()
                continue
            try:
                ws = client_connect(self._ws_url(), timeout=5.0)
                hello = json.dumps({
                    "type": "hello",
                    "device_id": self.identity["device_id"],
                    "trainer_token": self.identity["trainer_token"],
                    "session_id": self.session_id,
                })
                ws.send_text(hello)
                delay = 1.0
                while not self._closed and not self.stop.is_set():
                    text = ws.recv_text(timeout=self.heartbeat_s + 2)
                    if text is None:
                        break
                    try:
                        msg = json.loads(text)
                    except ValueError:
                        continue
                    if isinstance(msg, dict) and msg.get("type") == "commands":
                        for item in msg.get("commands") or []:
                            self._queue_command(item)
                    elif isinstance(msg, dict):
                        self._queue_command(msg)
            except Exception:
                if self._closed or self.stop.is_set():
                    break
                self._wake.wait(min(30.0, delay))
                self._wake.clear()
                delay = min(30.0, delay * 2)
                continue
            try:
                ws.close()
            except Exception:
                pass

    def _upload_counts(self):
        stored = 0
        for _name, journal in self._journals():
            for row in journal.rows:
                if row.get("status") == "stored":
                    stored += 1
        return stored

    def publish_status(self):
        if self._closed:
            self.connection = "stopped"
            self.connected = False
        explore = self.explore_percent
        if explore is None:
            explore = None
        heartbeat_ok = bool(
            not self._closed and self.last_heartbeat and self.connected and self.session_id
            and self.connection == "connected" and not self.http.auth_blocked)
        payload = {
            "trainer_name": self.identity["display_name"],
            "device_id": self.identity["device_id"],
            "connection": self.connection,
            "connection_label": CONNECTION_LABELS.get(self.connection, self.connection),
            "connected": self.connected,
            "map_id": self.map_id,
            "mode": self.mode,
            "hero": self.hero,
            "round": self.hud.get("round"),
            "lives": self.hud.get("lives"),
            "money": self.hud.get("money"),
            "task": self.hud.get("task"),
            "game_time_s": round(time.time() - self.game_started, 1) if self.in_game and self.game_started else 0,
            "exploration_percent": explore,
            "active_model_id": (self.active or {}).get("model_id"),
            "active_model_version": (self.active or {}).get("version"),
            "pending_model_id": (self.staged_model or {}).get("manifest", {}).get("model_id"),
            "pending_model_version": (self.staged_model or {}).get("manifest", {}).get("version"),
            "last_sync": self.last_sync,
            "last_heartbeat": self.last_heartbeat,
            "last_error": self.last_error,
            "outstanding_uploads": self.journal.outstanding(),
            "stored_games": self._upload_counts(),
            "held_imports": len(self.legacy_receipts),
            "archive_note": self.archive_note,
            "legacy_problems": list(self.legacy_problems[-4:]),
            "kill_latched": self.killed,
            "paused": self.paused,
            "ready": bool(self.ready_for_game()) if not self._closed else False,
            "block_reason": self.block_reason,
            "limitation": LIMITATION,
            "controls_enabled": heartbeat_ok,
            "last_command": self.commands[-1] if self.commands else {},
            "recent_commands": self.commands[-8:],
            "review": self.review,
            "fingerprint": self.fingerprint,
            "distributed": True,
        }
        path = status_path(self.runs)
        try:
            os.makedirs(os.path.dirname(path), exist_ok=True)
            tmp = path + ".tmp"
            with open(tmp, "w", encoding="utf-8") as fh:
                json.dump(payload, fh, indent=2)
            os.replace(tmp, path)
        except OSError:
            pass
        return payload

    def close(self):
        self._closed = True
        self._wake.set()
        trace.set_sink(None)
        threads = list(self._threads)
        self._threads = []
        for thread in threads:
            thread.join(timeout=max(2.0, self.heartbeat_s + 3.0))
        had_session = bool(self.session_id) and self.connection not in ("auth_failed", "pending_approval")
        if had_session:
            try:
                self.http.call("POST", API + "/trainers/disconnect", body={
                    "device_id": self.identity["device_id"],
                    "session_id": self.session_id,
                    "requested_at": utc_now(),
                }, timeout=5.0)
            except ApiError:
                pass
        self.connected = False
        self.connection = "stopped"
        self.block_reason = ""
        self.publish_status()


def _measured_screen():
    try:
        import ctypes
        user = ctypes.windll.user32
        return int(user.GetSystemMetrics(0)), int(user.GetSystemMetrics(1))
    except Exception:
        return 0, 0


def _measured_dpi():
    try:
        import ctypes
        return float(ctypes.windll.user32.GetDpiForSystem()) / 96.0
    except Exception:
        return None

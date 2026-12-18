"""Acceptance checks for the distributed trainer. No game window and no network beyond 127.0.0.1.

    python selftest_distributed.py
"""
import base64
import copy
import io
import json
import os
import shutil
import tempfile
import threading
import zipfile

import numpy as np

from btd6ai.buildmodel import BuildModel, Knowledge
from btd6ai.campaign import TOWER_LIST
from btd6ai.config import DEFAULT_CONFIG
from btd6ai.dist.archive import MAX_REPLAY_ROWS, build_zip, episode_arrays, knowledge_delta, write_zip
from btd6ai.dist.cache import MapCache
from btd6ai.dist.controls import validate_exploration
from btd6ai.dist.geometry import alignment_problems, click_rounded, field_for_screen, map_uv
from btd6ai.dist.protocol import CONTRACT, compatibility_errors, fingerprint
from btd6ai.dist.recorder import GameRecorder
from btd6ai.dqn import DQNAgent
from btd6ai.heroes import hero_by_id, tower_spec
from mock_server import MockServer


def check(cond, text):
    if not cond:
        raise AssertionError(text)


def names():
    return [t["name"] for t in TOWER_LIST] + ["silas"]


def geometry():
    slots = [{"i": i, "u": round(i / 32.0, 6), "v": 0.25} for i in range(32)]
    body = {
        "map_id": "skull_tweak",
        "revision": 1,
        "field": {"left": 100, "top": 50, "width": 1600, "height": 900},
        "reference_screen": {"w": 1920, "h": 1080},
        "slots": slots,
        "land": [], "water": [], "paths": [], "obstacles": [], "boundaries": [], "restrictions": [],
    }
    return json.loads(json.dumps(body))


def positions(geo):
    return [(float(row["u"]), float(row["v"])) for row in geo["slots"]]


def contract_fingerprint(geo):
    return fingerprint("skull_tweak", 1, "test", "silas", names(), positions(geo), 0.98, 8)


def contract_cfg(base_url, runs_name="skull_tweak__test"):
    cfg = copy.deepcopy(DEFAULT_CONFIG)
    cfg["towers"] = [dict(t) for t in TOWER_LIST]
    cfg["towers"].append(tower_spec(hero_by_id("silas"), True))
    cfg["slots"] = [[20 + i * 10, 40] for i in range(32)]
    cfg["screen"] = {"w": 1920, "h": 1080}
    cfg["run_name"] = runs_name
    cfg["game"]["mode_id"] = "test"
    cfg["game"]["test"] = True
    cfg["distributed"] = {
        "enabled": True,
        "base_url": base_url,
        "map_id": "skull_tweak",
        "mode": "test",
        "hero": "",
        "display_name": "same-name",
        "allow_offline_cache": True,
        "background": False,
        "fast_retry": True,
        "max_attempts": 2,
        "heartbeat_s": 5,
    }
    return cfg


def make_brain(cfg, path):
    model = BuildModel(cfg, Knowledge(None), np.random.default_rng(0))
    check(model.obs_dim == CONTRACT["obs_dim"], "obs %s" % model.obs_dim)
    check(model.n_actions == CONTRACT["n_actions"], "actions %s" % model.n_actions)
    check(model.T == 28 and model.n_slots == 32, "shape %s %s" % (model.T, model.n_slots))
    agent = DQNAgent(model.obs_dim, model.n_actions, cfg["agent"], np.random.default_rng(1))
    replay = path + ".replay.npz"
    agent.save(path, replay)
    with open(path, "rb") as fh:
        blob = fh.read()
    return model, agent, blob


class Tiny:
    def __init__(self, model):
        self.model = model
        self.money = 650
        self.lives = 200
        self.rounds_done = 4
        self.game = None
        self.ledger = type("L", (), {"as_dict": lambda self: {"total": 4.0, "won": False, "lost": False}})()


def publish(server, cfg, geo, blob, version=None, hero="silas"):
    body = {
        "map_id": "skull_tweak",
        "fingerprint": contract_fingerprint(geo),
        "hero": hero,
        "mode": "test",
        "revision": 1,
        "model_b64": base64.b64encode(blob).decode("ascii"),
        "knowledge": {"place_cost": {"dart_monkey": 215}},
        "geometry": geo,
    }
    if version is not None:
        body["version"] = version
    status, reply, _hdr = _post(server, "/api/v1/admin/publish", body)
    check(status == 200, reply)
    return reply


def _post(server, path, body):
    from btd6ai.dist.httpapi import Client
    client = Client(server.url(), "", sleep=lambda _s: None, max_attempts=1)
    try:
        status, reply, hdr = client.request("POST", path, body=body)
        return status, reply, hdr
    except Exception as exc:
        return getattr(exc, "status", 0), getattr(exc, "body", str(exc)), {}


def new_session(server, root, cfg=None):
    from btd6ai.dist.session import DistSession
    import logging
    cfg = cfg or contract_cfg(server.url())
    args = type("A", (), {"runs": root, "sim": True, "distributed": True, "standalone": False})()
    os.makedirs(root, exist_ok=True)
    log = logging.getLogger("dist-test")
    session = DistSession(args, cfg, threading.Event(), log, os.path.join(root, "local"))
    return session


def test_shapes_and_calibration():
    cfg = contract_cfg("http://127.0.0.1:9")
    model = BuildModel(cfg, Knowledge(None), np.random.default_rng(0))
    errors, _hidden = compatibility_errors(model)
    check(errors == [], errors)
    short = copy.deepcopy(cfg)
    short["slots"] = short["slots"][:26]
    short_model = BuildModel(short, Knowledge(None), np.random.default_rng(0))
    errors, _hidden = compatibility_errors(short_model)
    check(any("26-slot" in e for e in errors), errors)
    swapped = names()
    swapped[0], swapped[1] = swapped[1], swapped[0]
    geo = geometry()
    a = contract_fingerprint(geo)
    b = fingerprint("skull_tweak", 1, "test", "silas", swapped, positions(geo), 0.98, 8)
    moved = positions(geo)
    moved[0], moved[1] = moved[1], moved[0]
    c = fingerprint("skull_tweak", 1, "test", "silas", names(), moved, 0.98, 8)
    check(a != b and a != c, "reordered towers or slots must change the fingerprint")
    base = {"left": 0, "top": 0, "width": 1920, "height": 1080}
    u, v = map_uv(960, 270, base)
    check(abs(u - 0.5) < 1e-9 and abs(v - 0.25) < 1e-9, (u, v))
    for screen, expect in (((1920, 1080), (960, 270)), ((2880, 1800), (1440, 450)), ((1920, 800), (960, 200))):
        field = field_for_screen(screen, base, (1920, 1080))
        got = click_rounded(0.5, 0.25, field)
        check(got == expect, (screen, got, expect))
    check(alignment_problems((1920, 1080), (1920, 800), 1.0, 1.5, False) == ["resolution", "dpi", "focus"], "alignment")
    check(alignment_problems((1920, 1080), (1920, 1080), 1.0, 1.0, None) == [], "aligned")
    percent, reason = validate_exploration({"percent": 0})
    check(percent == 0 and reason == "", reason)
    percent, reason = validate_exploration({"percent": 100})
    check(percent == 100, reason)
    percent, reason = validate_exploration({"percent": 101})
    check(percent is None and reason, reason)
    percent, reason = validate_exploration({"percent": "nope"})
    check(percent is None, "letters must be rejected")


def test_learning_bypass():
    cfg = contract_cfg("http://127.0.0.1:9")
    model = BuildModel(cfg, Knowledge(None), np.random.default_rng(0))
    agent = DQNAgent(model.obs_dim, model.n_actions, cfg["agent"], np.random.default_rng(2))
    obs = np.zeros(model.obs_dim, np.float32)
    mask = np.ones(model.n_actions, bool)
    agent.begin_episode()
    agent.remember(obs, 0, 1.0, obs, mask, 0.0)
    agent.flush()
    before = agent.net.W[0].copy()
    agent.distributed = True
    check(agent.learn() is None, "learn must not step")
    check(agent.shove(0, 1.0) is False, "shove must not edit weights")
    check(np.array_equal(agent.net.W[0], before), "weights moved")
    path = tempfile.mktemp(suffix=".npz")
    check(agent.save(path, path + ".replay.npz") is False, "save must refuse")
    check(not os.path.exists(path), "distributed save wrote a checkpoint")
    arrays = episode_arrays(agent)
    check(int(arrays["n"]) == 1 and arrays["a"][0] == 0, "replay for this game is kept")
    agent.explore_override = 0.25
    check(abs(agent.epsilon() - 0.25) < 1e-9, "exploration pin")


def test_server_roundtrip():
    server = MockServer("127.0.0.1", 0).start()
    root = tempfile.mkdtemp(prefix="btd6dist-")
    other = tempfile.mkdtemp(prefix="btd6dist-b-")
    try:
        cfg = contract_cfg(server.url())
        geo = geometry()
        brain_path = os.path.join(root, "published.npz")
        model, server_agent, blob = make_brain(cfg, brain_path)
        first = publish(server, cfg, geo, blob, version=1)
        session = new_session(server, root, cfg)
        session.bootstrap()
        check(session.connection == "connected", session.connection + " " + session.block_reason)
        check(session.hero == "silas", session.hero)
        env = Tiny(model)
        check(session.attach(server_agent, env) or session.attach(
            DQNAgent(model.obs_dim, model.n_actions, cfg["agent"], np.random.default_rng(3)), env), session.block_reason)
        # attach above may have used server_agent. Build a fresh one and install.
        local = DQNAgent(model.obs_dim, model.n_actions, cfg["agent"], np.random.default_rng(4))
        local.net.W[0].fill(0)
        check(session.attach(local, env), session.block_reason)
        check(session.ready_for_game(), session.block_reason)
        check(np.allclose(local.net.W[0], server_agent.net.W[0]), "server weights did not win")
        # A newer-looking local manifest must not beat the server.
        manifest = session.cache.read_manifest()
        manifest["version"] = 50
        with open(session.cache.active_manifest_path(), "w", encoding="utf-8") as fh:
            json.dump(manifest, fh)
        second_agent = DQNAgent(model.obs_dim, model.n_actions, cfg["agent"], np.random.default_rng(9))
        second_path = os.path.join(root, "v2.npz")
        second_agent.save(second_path, second_path + ".replay.npz")
        with open(second_path, "rb") as fh:
            second_blob = fh.read()
        publish(server, cfg, geo, second_blob, version=2)
        session.full_sync()
        check(int(session.active.get("version")) == 2, session.active)
        check(session.cache.read_manifest()["version"] == 2, "local version 50 was kept")
        fresh = DQNAgent(model.obs_dim, model.n_actions, cfg["agent"], np.random.default_rng(5))
        check(session.attach(fresh, env), session.block_reason)
        check(np.allclose(fresh.net.W[0], second_agent.net.W[0]), "rollback/newer server file was not activated")
        # Corrupt download leaves the good file in place. A new publish forces the download;
        # the mock then lies about the hash.
        good = session.cache.model_sha()
        poison = DQNAgent(model.obs_dim, model.n_actions, cfg["agent"], np.random.default_rng(11))
        poison_path = os.path.join(root, "poison.npz")
        poison.save(poison_path, poison_path + ".replay.npz")
        with open(poison_path, "rb") as fh:
            publish(server, cfg, geo, fh.read(), version=4)
        server.store.lie_sha = True
        session.full_sync()
        check(session.corrupt_block, "a bad hash was activated")
        check(session.cache.model_sha() == good, "corrupt download replaced the cache")
        check(session.ready_for_game() is False, "play continued after a bad download")
        session.corrupt_block = False
        session.block_reason = ""
        session.full_sync()
        session.attach(fresh, env)
        # Two devices, one display name.
        other_cfg = contract_cfg(server.url())
        other_session = new_session(server, other, other_cfg)
        other_session.bootstrap()
        check(other_session.identity["device_id"] != session.identity["device_id"], "devices collided")
        check(other_session.identity["display_name"] == session.identity["display_name"], "name")
        check(len(server.store.trainers) == 2, server.store.trainers)
        # One game, a lost receipt, a second sync, then a conflicting body.
        player = DQNAgent(model.obs_dim, model.n_actions, cfg["agent"], np.random.default_rng(6))
        player.install_published(session.cache.active_model_path())
        player.begin_episode()
        obs = np.zeros(model.obs_dim, np.float32)
        mask = np.ones(model.n_actions, bool)
        player.remember(obs, 3, 1.1, obs, mask, 1.0)
        player.flush()
        check(session.begin_game(env, player), session.block_reason)
        frozen = player.net.W[0].copy()
        # Mid-game publish must only stage.
        third = DQNAgent(model.obs_dim, model.n_actions, cfg["agent"], np.random.default_rng(7))
        third_path = os.path.join(root, "v3.npz")
        third.save(third_path, third_path + ".replay.npz")
        with open(third_path, "rb") as fh:
            third_blob = fh.read()
        publish(server, cfg, geo, third_blob, version=3)
        session.full_sync()
        check(np.array_equal(player.net.W[0], frozen), "weights changed during the game")
        check(session.staged_model, "new weights were not staged")
        digest = session.finish(env, player, "victory", {"rounds_done": 4})
        check(digest, "no upload")
        check(len(server.store.games) == 1, server.store.games)
        game_id = next(iter(server.store.games))[1]
        row = session.journal.get("skull_tweak", game_id)
        check(row["status"] == "stored", row)
        row["status"] = "pending"
        session.journal.upsert(row)
        session._upload_game("skull_tweak", game_id)
        check(len(server.store.games) == 1, "retry stored a second game")
        check(session.journal.get("skull_tweak", game_id)["status"] == "stored", "lost receipt was not recovered")
        session.full_sync()
        session.full_sync()
        check(len(server.store.games) == 1, "sync twice duplicated the game")
        # A delayed upload keeps the archived game's fingerprint, even if the live session has moved on.
        saved_fp = session.journal.get("skull_tweak", game_id).get("fingerprint")
        check(saved_fp, "game did not record its fingerprint")
        server.store.games.pop(("skull_tweak", game_id))
        row = session.journal.get("skull_tweak", game_id)
        row["status"] = "pending"
        session.journal.upsert(row)
        old_fp, old_map, old_frozen = session.fingerprint, session.map_id, dict(session.frozen)
        session.fingerprint = "current-map-fingerprint"
        session.map_id = "other_map"
        session.frozen = dict(session.frozen, fingerprint="current-map-fingerprint", map_id="other_map")
        try:
            session._upload_game("skull_tweak", game_id)
            hdrs = server.store.last_upload_headers
            check(hdrs.get("x-fingerprint") == saved_fp, hdrs.get("x-fingerprint"))
            check(hdrs.get("x-map-id") == "skull_tweak", hdrs.get("x-map-id"))
            check(session.journal.get("skull_tweak", game_id)["map_id"] == "skull_tweak", "journal map was relabeled")
            check(session.journal.get("skull_tweak", game_id)["status"] == "stored", "delayed upload was not stored")
        finally:
            session.fingerprint, session.map_id, session.frozen = old_fp, old_map, old_frozen
        # Same id, different bytes.
        row = session.journal.get("skull_tweak", game_id)
        with open(row["path"], "rb") as fh:
            original = fh.read()
        with open(row["path"], "wb") as fh:
            fh.write(original + b"nope")
        row["status"] = "pending"
        row["sha256"] = "deadbeef"
        session.journal.upsert(row)
        session._upload_game("skull_tweak", game_id)
        check(session.journal.get("skull_tweak", game_id)["status"] == "conflict", "conflict was not raised")
        with open(row["path"], "wb") as fh:
            fh.write(original)
        # Map routing: a pending archive for another map is not relabeled.
        from btd6ai.dist.journal import Journal
        from btd6ai.dist.paths import cache_dir
        other_map = cache_dir(root, "monkey_meadow", "games")
        os.makedirs(other_map, exist_ok=True)
        foreign = os.path.join(other_map, "foreign.zip")
        with open(foreign, "wb") as fh:
            fh.write(b"PK foreign")
        meadow = Journal(os.path.join(cache_dir(root, "monkey_meadow", "queue"), "journal.jsonl"))
        meadow.upsert({"game_id": "foreign", "map_id": "monkey_meadow", "sha256": "abc", "path": foreign,
                       "bytes": 9, "status": "pending", "review_state": "", "created_at": "t", "attempts": 0})
        session.full_sync()
        stored_maps = {key[0] for key in server.store.games}
        check("skull_tweak" in stored_maps, stored_maps)
        check(all(key[0] != "monkey_meadow" or key[1] == "foreign" for key in server.store.games), server.store.games)
        if ("monkey_meadow", "foreign") in server.store.games:
            check(server.store.games[("monkey_meadow", "foreign")]["map_id"] == "monkey_meadow", "routed onto the wrong map")
        # Held evidence never enters the training queue.
        player.begin_episode()
        player.remember(obs, 1, 0.0, obs, mask, 1.0)
        player.flush()
        session.corrupt_block = False
        session.block_reason = ""
        session.ready = True
        session.installed = True
        session.connection = "connected"
        check(session.begin_game(env, player), session.block_reason)
        session.recorder.ocr_low = 4
        session.recorder._repeat = 8
        session.recorder._last_hash = "abc"
        before_train = list(server.store.training)
        session.finish(env, player, "tracking_loss")
        held_ids = [gid for (_m, gid), row in server.store.games.items() if row["review_state"] == "held"]
        check(held_ids, "broken OCR was not held")
        check(server.store.training == before_train, "held game reached training")
        check(os.path.isfile(os.path.join(cache_dir(root, "skull_tweak", "held"), held_ids[-1] + ".zip")), "held zip was deleted")
        # Controls.
        stop = session.handle_command({"id": "c1", "action": "stop", "device_id": session.identity["device_id"]}, env, player)
        check(stop["result"] == "applied" and session.paused, stop)
        acks_before = len(server.store.acks)
        again = session.handle_command({"id": "c1", "action": "stop", "device_id": session.identity["device_id"]}, env, player)
        check(again["reason"] == "duplicate", again)
        check(len(server.store.acks) == acks_before, "a repeated action was acknowledged twice")
        session.paused = False
        nested = session.handle_command({
            "type": "command",
            "command": {"id": "nest", "action": "stop", "device_id": session.identity["device_id"]},
        }, env, player)
        check(nested["result"] == "applied" and session.paused, nested)
        skip = session.handle_command({"id": "c2", "action": "skip_round"}, env, player)
        check(skip["result"] == "rejected", skip)
        session.paused = False
        env.game = type("G", (), {"state": lambda self: "other", "cancel_placement": lambda self: None})()
        skip = session.handle_command({"id": "c3", "action": "skip_round"}, env, player)
        check("no action" in skip["reason"], skip)
        env.game = None
        skip = session.handle_command({"id": "c4", "action": "skip_round"}, env, player)
        check(skip["result"] == "applied" and session.skip_armed, skip)
        bad = session.handle_command({"id": "c5", "action": "exploration", "params": {"percent": -1}}, env, player)
        check(bad["result"] == "rejected", bad)
        good = session.handle_command({"id": "c6", "action": "exploration", "params": {"percent": 15}}, env, player)
        check(good["result"] == "applied", good)
        session.poll(env, player)
        check(abs(player.epsilon() - 0.15) < 1e-9, player.epsilon())
        late = session.handle_command({"id": "c7", "action": "stop", "expires_at": "2000-01-01T00:00:00Z"}, env, player)
        check(late["result"] == "timed_out", late)
        again = session.handle_command({"id": "c1", "action": "stop"}, env, player)
        check(again["result"] == "rejected" and again["reason"] == "duplicate", again)
        killed = session.handle_command({"id": "c8", "action": "kill"}, env, player)
        check(killed["result"] == "applied" and session.killed, killed)
        resumed = session.handle_command({"id": "c9", "action": "resume"}, env, player)
        check(resumed["result"] == "rejected", resumed)
        # Reconnect keeps the latch. F10's stop event is a different switch.
        stop_event = threading.Event()
        stop_event.set()
        re = new_session(server, root, cfg)
        re.stop = stop_event
        check(re.killed, "latch did not survive")
        check(stop_event.is_set(), "reconnect cleared the local stop")
        cleared = re.handle_command({"id": "c10", "action": "clear_kill"}, env, player, source="local")
        check(cleared["result"] == "applied" and not re.killed, cleared)
        remote_clear = session.handle_command({"id": "c11", "action": "clear_kill"}, env, player, source="remote")
        check(remote_clear["result"] == "rejected", remote_clear)
        # Repeated strategy is not treated as corruption. Repeated observation bytes are evidence only.
        rec = GameRecorder()
        rec.note_step(env, obs, mask, 4, "network", {"event": "place_ok", "reward": 0})
        obs2 = obs.copy()
        obs2[0] = 1
        rec.note_step(env, obs2, mask, 4, "network", {"event": "place_ok", "reward": 0})
        check("repeated_observation_hash" not in rec.diagnostics("victory")["flags"], rec.diagnostics("victory"))
        # Offline: a PC that has synced can play. A fresh one waits.
        cached = session.cache.has_verified_model()
        check(cached, "no cache to go offline with")
        server.stop()
        offline = new_session(server, root, cfg)
        offline.http.max_attempts = 1
        offline.bootstrap()
        check(offline.connection == "offline_cache", offline.connection + " " + offline.block_reason)
        off_agent = DQNAgent(model.obs_dim, model.n_actions, cfg["agent"], np.random.default_rng(8))
        check(offline.attach(off_agent, env), offline.block_reason)
        check(offline.ready_for_game(), "verified offline cache was refused")
        fresh_root = tempfile.mkdtemp(prefix="btd6dist-new-")
        try:
            newbie = new_session(server, fresh_root, cfg)
            newbie.http.max_attempts = 1
            newbie.bootstrap()
            check(newbie.connection == "waiting", newbie.connection)
            check(newbie.attach(off_agent, env) is False, "a fresh offline install started from its own brain")
            check("own brain" in (newbie.block_reason + newbie.connection) or newbie.connection == "waiting", newbie.block_reason)
        finally:
            shutil.rmtree(fresh_root, ignore_errors=True)
        print("published", first["model_id"], "version", first["version"])
    finally:
        server.stop()
        shutil.rmtree(root, ignore_errors=True)
        shutil.rmtree(other, ignore_errors=True)


def test_disk_and_archive():
    folder = tempfile.mkdtemp(prefix="btd6zip-")
    try:
        meta = {"game_id": "g", "map_id": "skull_tweak", "device_id": "d", "trainer_id": "t",
                "fingerprint": "f", "mode": "test", "hero": "silas", "model_id": "m", "map_revision": 1}
        arrays = {"s": np.zeros((1, 2), np.float32), "a": np.zeros(1, np.int32), "r": np.ones(1, np.float32),
                  "s2": np.zeros((1, 2), np.float32), "m2": np.ones((1, 2), bool), "d": np.ones(1, np.float32),
                  "g": np.ones(1, np.float32), "n": np.int64(1), "i": np.int64(1), "partial": False}
        blob, manifest = build_zip(meta, [{"i": 0}], {"events": []}, [], {"steps": []}, {"keys": {}},
                                   {"outcome": "abort", "partial": True}, {"flags": []}, arrays)
        path = os.path.join(folder, "g.zip")
        write_zip(path, blob)
        with open(path, "rb") as fh:
            kept = fh.read()
        real_replace = os.replace

        def boom(*_a, **_k):
            raise OSError(28, "No space left on device")

        os.replace = boom
        try:
            try:
                write_zip(path, b"new")
                raised = False
            except Exception:
                raised = True
            check(raised, "disk full did not fail the write")
            with open(path, "rb") as fh:
                check(fh.read() == kept, "disk full replaced the pending zip")
        finally:
            os.replace = real_replace
        with zipfile.ZipFile(io.BytesIO(blob)) as zf:
            names = set(zf.namelist())
        for required in ("manifest.json", "metadata.json", "replay.npz", "actions.jsonl", "rewards.json",
                         "knowledge_delta.json", "result.json", "diagnostics.json", "pops.jsonl", "towers.json"):
            check(required in names, required)
        check("screenshot" not in names, names)
        # More replay rows than the server will train: the replay is left out and the game is partial.
        class _Replay:
            cap = 9000
            s = np.zeros((1, 2), np.float32)
            a = np.zeros(1, np.int32)
            r = np.zeros(1, np.float32)
            s2 = np.zeros((1, 2), np.float32)
            m2 = np.ones((1, 2), bool)
            d = np.ones(1, np.float32)
            g = np.ones(1, np.float32)
        huge = type("A", (), {"_ep_steps": MAX_REPLAY_ROWS + 1, "_ep_i": 0, "replay": _Replay()})()
        partial_rows = episode_arrays(huge)
        check(partial_rows.get("partial") is True, partial_rows)
        delta = knowledge_delta({"place_cost": {"a": 1}, "games": {"n": 3}},
                                {"place_cost": {"a": 1, "b": 2}, "games": {"n": 4}},
                                ("place_cost", "games"))
        check(delta["semantics"] == "replace_changed_keys", delta)
        check(delta["keys"]["place_cost"]["set"] == {"b": 2}, delta)
        check("a" not in delta["keys"]["place_cost"]["set"], "unchanged price was repeated")
        # Write the sample the other developer can load.
        out = os.path.join(os.path.dirname(os.path.abspath(__file__)), "protocol", "v1")
        os.makedirs(out, exist_ok=True)
        with open(os.path.join(out, "sample_game.zip"), "wb") as fh:
            fh.write(blob)
        with open(os.path.join(out, "sample_manifest.json"), "w", encoding="utf-8") as fh:
            json.dump(manifest, fh, indent=2)
            fh.write("\n")
    finally:
        shutil.rmtree(folder, ignore_errors=True)


def test_contract_fixes():
    """Receipts, raw JSON bytes, approval, and inventory batching from the server confirmation."""
    from btd6ai.dist.httpapi import Client
    from btd6ai.dist.session import pack_inventory, receipt_matches
    check(receipt_matches({"stored": True, "game_id": "g", "sha256": "aa", "map_id": "skull_tweak"}, "g", "aa", "skull_tweak"), "good receipt")
    check(not receipt_matches({"stored": True, "game_id": "g", "sha256": "bb"}, "g", "aa", "skull_tweak"), "wrong hash was accepted")
    check(not receipt_matches({"game_id": "g", "sha256": "aa", "stored": False}, "g", "aa", "skull_tweak"), "stored false was accepted")
    body = {"device_id": "d", "maps": [{
        "map_id": "skull_tweak",
        "games": [{"game_id": str(i), "sha256": "ab" * 32, "uploaded": False} for i in range(30)],
        "unsent_packets": [],
    }, {"map_id": "_unknown", "games": [{"game_id": "x", "sha256": "cd" * 32}], "unsent_packets": []}]}
    batches = pack_inventory(body, limit=400)
    check(len(batches) > 1, batches)
    flat = [game["game_id"] for batch in batches for item in batch["maps"] for game in item["games"]]
    check(flat == [str(i) for i in range(30)], flat)
    check(all(item["map_id"] != "_unknown" for batch in batches for item in batch["maps"]), "unknown map was sent")
    server = MockServer("127.0.0.1", 0).start()
    try:
        server.store.fail_next = {"status": 403, "error": "awaiting approval"}
        root = tempfile.mkdtemp(prefix="btd6dist-approve-")
        try:
            waiting = new_session(server, root)
            waiting.http.max_attempts = 1
            waiting.bootstrap()
            check(waiting.connection == "pending_approval", waiting.connection + " " + waiting.block_reason)
            check(waiting.http.auth_blocked is False, "approval wait was treated as a revoked token")
            check(waiting.ready_for_game() is False, "an unapproved trainer started a game")
        finally:
            shutil.rmtree(root, ignore_errors=True)
        # A 2xx whose receipt names a different hash stays pending.
        cfg = contract_cfg(server.url())
        brain_dir = tempfile.mkdtemp(prefix="btd6dist-w-")
        model, _agent, blob = make_brain(cfg, os.path.join(brain_dir, "m.npz"))
        geo = geometry()
        publish(server, cfg, geo, blob, version=1)
        root = tempfile.mkdtemp(prefix="btd6dist-receipt-")
        try:
            session = new_session(server, root, cfg)
            session.bootstrap()
            server.store.geometry_as_json = True
            client = Client(server.url(), session.identity["trainer_token"], sleep=lambda _s: None, max_attempts=1)
            _status, payload, _hdr = client.request(
                "GET", "/api/v1/maps/skull_tweak", query={"map_id": "skull_tweak", "fingerprint": ""}, accept_raw=True)
            check(isinstance(payload, (bytes, bytearray)), type(payload))
            check(payload[:1] == b"{", payload[:20])
            server.store.geometry_as_json = False
            env = Tiny(model)
            player = DQNAgent(model.obs_dim, model.n_actions, cfg["agent"], np.random.default_rng(3))
            player.install_published(session.cache.active_model_path())
            player.begin_episode()
            obs = np.zeros(model.obs_dim, np.float32)
            player.remember(obs, 1, 0.0, obs, np.ones(model.n_actions, bool), 1.0)
            player.flush()
            server.store.lie_receipt = True
            check(session.begin_game(env, player), session.block_reason)
            session.finish(env, player, "victory", {"rounds_done": 1})
            rows = [row for row in session.journal.rows if row.get("status") != "stored"]
            check(rows and rows[-1]["status"] == "pending", rows[-1] if rows else None)
            check("receipt" in (rows[-1].get("last_error") or ""), rows[-1])
        finally:
            shutil.rmtree(root, ignore_errors=True)
            shutil.rmtree(brain_dir, ignore_errors=True)
    finally:
        server.stop()


def test_watchdog_respects_hold():
    from btd6ai import failsafe
    wd = failsafe.get()
    wd.hold_automation = True
    wd.limit_s = 0.01
    wd.poll_s = 0.01
    wd.arm("held")
    import time
    time.sleep(0.08)
    fired = wd.fired
    time.sleep(0.08)
    check(wd.fired == fired, "watchdog fired while held")
    wd.hold_automation = False
    wd.disarm()


def _paths(server, since):
    with server.store.lock:
        return list(server.store.calls[since:])


def _session_paths(calls):
    blocked = ("/heartbeat", "/sync/", "/models/", "/maps/", "/games/", "/commands/")
    return [item for item in calls if any(part in item[1] for part in blocked)]


def test_auth_recovery():
    """Approval, a stale session, a revoked token, and shutdown, without restarting the trainer."""
    import time
    from btd6ai.dist.paths import status_path
    server = MockServer("127.0.0.1", 0).start()
    try:
        cfg = contract_cfg(server.url())
        cfg["distributed"]["heartbeat_s"] = 0.05
        geo = geometry()
        brain_dir = tempfile.mkdtemp(prefix="btd6dist-auth-")
        model, _agent, blob = make_brain(cfg, os.path.join(brain_dir, "m.npz"))
        publish(server, cfg, geo, blob, version=1)
        server.store.require_approval = True
        root = tempfile.mkdtemp(prefix="btd6dist-live-")
        try:
            session = new_session(server, root, cfg)
            identity_path = session.identity["path"]
            with open(identity_path, "rb") as fh:
                identity_bytes = fh.read()
            device_id = session.identity["device_id"]
            token = session.identity["trainer_token"]
            since = len(server.store.calls)
            check(session.bootstrap() == "pending_approval", session.connection + " " + session.block_reason)
            check(session.http.auth_blocked is False, "approval was stored as a revoked token")
            check(session.session_id == "", session.session_id)
            check(session.ready_for_game() is False, "an unapproved trainer was ready to play")
            first = _paths(server, since)
            registers = [item for item in first if item[1].endswith("/register")]
            check(len(registers) == 1, first)
            check(_session_paths(first) == [], first)
            session.send_heartbeat()
            session.send_heartbeat()
            check(_paths(server, since) == first, _paths(server, since))
            time.sleep(0.12)
            session.send_heartbeat()
            polled = _paths(server, since)
            registers = [item for item in polled if item[1].endswith("/register")]
            check(len(registers) == 2, polled)
            check(_session_paths(polled) == [], polled)
            check(session.connection == "pending_approval", session.connection)
            # The host approves this same identity while the process is still running.
            server.store.approved.add(device_id)
            session._next_enroll = 0
            session.http.auth_blocked = True
            session.send_heartbeat()
            check(session.connection == "connected", session.connection + " " + session.block_reason)
            check(session.session_id, "approval did not return a session")
            check(session.http.auth_blocked is False, "a successful connect left the old auth failure set")
            check(session.last_heartbeat, "heartbeat did not update after approval")
            check(session.last_sync, "inventory did not run after approval")
            status = session.publish_status()
            check(status["controls_enabled"] is True, status["connection"])
            check(session.active.get("model_id"), session.active)
            env = Tiny(model)
            player = DQNAgent(model.obs_dim, model.n_actions, cfg["agent"], np.random.default_rng(3))
            check(session.attach(player, env), session.block_reason)
            with open(identity_path, "rb") as fh:
                check(fh.read() == identity_bytes, "approval rewrote the identity file")
            # A stale session 401 must reconnect and clear the sticky flag.
            old_session = session.session_id
            session.killed = True
            session.http.auth_blocked = True
            server.store.stale_once = True
            since = len(server.store.calls)
            session.send_heartbeat()
            check(session.http.auth_blocked is False, "reconnect left auth_blocked set")
            check(session.connection == "connected", session.connection + " " + session.last_error)
            check(session.session_id and session.session_id != old_session, "stale reconnect reused the dead session")
            check(session.last_heartbeat, "heartbeat did not recover")
            check(session.killed is True, "reconnect cleared the kill latch")
            renewed = [item for item in _paths(server, since) if item[1].endswith("/connect")]
            check(len(renewed) == 1, _paths(server, since))
            # Sync and heartbeat together renew the session once, and a repeated command is not applied twice.
            session.connected = False
            session.session_id = ""
            session.connection = "stale_session"
            session.sync_requested = True
            since = len(server.store.calls)
            gate = threading.Barrier(2)

            def run_sync():
                gate.wait(5)
                session._consume_sync()

            def run_beat():
                gate.wait(5)
                session.send_heartbeat()

            left = threading.Thread(target=run_sync)
            right = threading.Thread(target=run_beat)
            left.start()
            right.start()
            left.join()
            right.join()
            connects = [item for item in _paths(server, since) if item[1].endswith("/connect")]
            check(len(connects) == 1, _paths(server, since))
            check(session.connection == "connected", session.connection)
            check(session.sync_requested is False, "sync stayed queued")
            acks = len(server.store.acks)
            session.handle_command({"id": "once", "action": "stop", "device_id": device_id})
            session.handle_command({"id": "once", "action": "stop", "device_id": device_id})
            check(len(server.store.acks) == acks + 1, "one command was acknowledged twice")
            # Revoking the token stops retries and does not mint another identity.
            server.store.revoked.add(token)
            session.send_heartbeat()
            check(session.connection == "auth_failed", session.connection + " " + session.block_reason)
            check(session.http.auth_blocked is True, "a revoked token was left retryable")
            check(session.session_id == "", session.session_id)
            check(token not in session.block_reason and token not in session.last_error, "token was shown in the error")
            since = len(server.store.calls)
            session.send_heartbeat()
            check(_paths(server, since) == [], _paths(server, since))
            with open(identity_path, "rb") as fh:
                check(fh.read() == identity_bytes, "a rejected token was replaced")
            check(session.identity["device_id"] == device_id, "device id changed")
        finally:
            shutil.rmtree(root, ignore_errors=True)
            shutil.rmtree(brain_dir, ignore_errors=True)
        # Clean shutdown reports stopped, including when the heartbeat thread is running.
        server.store.require_approval = False
        cfg = contract_cfg(server.url())
        cfg["distributed"]["background"] = True
        cfg["distributed"]["heartbeat_s"] = 0.05
        root = tempfile.mkdtemp(prefix="btd6dist-stop-")
        try:
            running = new_session(server, root, cfg)
            check(running.bootstrap() == "connected", running.connection + " " + running.block_reason)
            running.close()
            check(running.connection == "stopped", running.connection)
            with open(status_path(root), encoding="utf-8") as fh:
                saved = json.load(fh)
            check(saved["connection"] == "stopped", saved["connection"])
            check(saved["connected"] is False, saved)
            check(saved["controls_enabled"] is False, saved)
        finally:
            shutil.rmtree(root, ignore_errors=True)
        # A verified cache is the offline brain. It is not retrained on this PC.
        cfg = contract_cfg(server.url())
        geo = geometry()
        brain_dir = tempfile.mkdtemp(prefix="btd6dist-off-")
        root = tempfile.mkdtemp(prefix="btd6dist-offrun-")
        try:
            model, server_agent, blob = make_brain(cfg, os.path.join(brain_dir, "m.npz"))
            publish(server, cfg, geo, blob, version=1)
            offline = new_session(server, root, cfg)
            offline.bootstrap()
            env = Tiny(model)
            player = DQNAgent(model.obs_dim, model.n_actions, cfg["agent"], np.random.default_rng(8))
            player.net.W[0].fill(0)
            check(offline.attach(player, env), offline.block_reason)
            held = player.net.W[0].copy()
            check(np.allclose(held, server_agent.net.W[0]), "offline setup did not install the server brain")
            offline.http.base = "http://127.0.0.1:9"
            offline.http.max_attempts = 1
            offline.send_heartbeat()
            check(offline.connection == "offline_cache", offline.connection + " " + offline.last_error)
            check(offline.http.auth_blocked is False, "a dead link was called an auth failure")
            check(offline.ready_for_game(), offline.block_reason)
            player.learn()
            check(np.allclose(player.net.W[0], held), "offline play updated the weights")
        finally:
            shutil.rmtree(root, ignore_errors=True)
            shutil.rmtree(brain_dir, ignore_errors=True)
    finally:
        server.stop()


def test_legacy_and_errors():
    """The canonical run wins over retired folders, and 409/422 keep their own meanings."""
    from btd6ai.dist.protocol import sha256_bytes
    from btd6ai.dist import session as session_mod

    def write_run(root, name, replay, knowledge):
        folder = os.path.join(root, name)
        os.makedirs(folder, exist_ok=True)
        for filename, data in (("replay.npz", replay), ("knowledge.json", knowledge), ("model.npz", b"local-weights")):
            with open(os.path.join(folder, filename), "wb") as fh:
                fh.write(data)

    root = tempfile.mkdtemp(prefix="btd6dist-legacy-")
    try:
        canon_replay = b"CANON-REPLAY"
        canon_knowledge = b"CANON-KNOWLEDGE"
        write_run(root, "skull_tweak__test", canon_replay, canon_knowledge)
        write_run(root, "skull_tweak__test_retired", b"R" * 80, b"OLD-KNOWLEDGE")
        write_run(root, "skull_tweak__test__retired_9", b"later", b"later-k")
        write_run(root, "other_map__easy", b"OTHER", b"OTHER-K")
        write_run(root, "mystery", b"UNK", b"UNK-K")
        server = MockServer("127.0.0.1", 0).start()
        try:
            cfg = contract_cfg(server.url())
            session = new_session(server, root, cfg)
            body = session.inventory_body()
            listed = {item["map_id"]: item for item in body["maps"]}
            check("other_map" not in listed, listed.keys())
            check("_unknown" not in listed, listed.keys())
            legacy = listed["skull_tweak"]["legacy"]
            check(legacy.get("unknown_ancestry") is False, legacy)
            check(legacy["replay"]["path_label"] == "runs/skull_tweak__test/replay.npz", legacy["replay"])
            check(legacy["knowledge"]["path_label"] == "runs/skull_tweak__test/knowledge.json", legacy["knowledge"])
            check(legacy["replay"]["sha256"] == sha256_bytes(canon_replay), "canonical replay hash was not offered")
            check(legacy["knowledge"]["sha256"] == sha256_bytes(canon_knowledge), "canonical knowledge hash was not offered")
            check(legacy["model"]["informational"] is True, legacy["model"])
            session.bootstrap()
            imported = {(row["kind"], row["sha256"], row["bytes"]) for row in server.store.legacy}
            check(("legacy_replay", sha256_bytes(canon_replay), len(canon_replay)) in imported, server.store.legacy)
            check(("legacy_knowledge", sha256_bytes(canon_knowledge), len(canon_knowledge)) in imported, server.store.legacy)
            check(len(server.store.legacy) == 2, server.store.legacy)
            check(all(row["kind"] in ("legacy_replay", "legacy_knowledge") for row in server.store.legacy), server.store.legacy)
            check(session.legacy_receipts, "historical receipt was not recorded")
            check(all(row["review_state"] == "held" and row["training"] == "not_promised" for row in session.legacy_receipts),
                  session.legacy_receipts)
            imports = [item for item in server.store.calls if item[1].endswith("/sync/import")]
            session.full_sync()
            again = [item for item in server.store.calls if item[1].endswith("/sync/import")]
            check(again == imports, again)
            before = len(server.store.legacy)
            session._upload_legacy({
                "kind": "legacy_replay", "map_id": "skull_tweak", "run": "skull_tweak__test_retired",
                "sha256": sha256_bytes(b"R" * 80),
            })
            check(len(server.store.legacy) == before, "a retired run was uploaded")
            check(os.path.getsize(os.path.join(root, "skull_tweak__test_retired", "replay.npz")) == 80, "retired file was changed")
            old_limit = session_mod.MAX_UPLOAD_BYTES
            session_mod.MAX_UPLOAD_BYTES = 4
            try:
                session._upload_legacy({
                    "kind": "legacy_replay", "map_id": "skull_tweak", "mode": "test",
                    "run": "skull_tweak__test", "sha256": sha256_bytes(canon_replay),
                })
            finally:
                session_mod.MAX_UPLOAD_BYTES = old_limit
            check(len(server.store.legacy) == before, "an oversized historical file was uploaded")
            check(os.path.getsize(os.path.join(root, "skull_tweak__test", "replay.npz")) == len(canon_replay), "canonical file was changed")
            check(any("left in place" in note for note in session.legacy_problems), session.legacy_problems)
        finally:
            server.stop()
        # No canonical folder: a retired run is not a substitute.
        bare = tempfile.mkdtemp(prefix="btd6dist-bare-")
        try:
            write_run(bare, "skull_tweak__test_retired", b"ONLY-RETIRED", b"ONLY-K")
            bare_server = MockServer("127.0.0.1", 0).start()
            try:
                bare_session = new_session(bare_server, bare, contract_cfg(bare_server.url()))
                listed = {item["map_id"]: item for item in bare_session.inventory_body()["maps"]}
                check(listed["skull_tweak"]["legacy"] == {}, listed["skull_tweak"])
            finally:
                bare_server.stop()
        finally:
            shutil.rmtree(bare, ignore_errors=True)
        # 409 on register, 409 on connect, 422, and a missing session id stay distinct.
        err_server = MockServer("127.0.0.1", 0).start()
        err_root = tempfile.mkdtemp(prefix="btd6dist-err-")
        try:
            err = new_session(err_server, err_root, contract_cfg(err_server.url()))
            with open(err.identity["path"], "rb") as fh:
                saved_identity = fh.read()
            err_server.store.trainers[err.identity["device_id"]] = {
                "device_id": err.identity["device_id"], "token": "different-token",
                "display_name": "other", "trainer_id": "t", "session_id": "",
            }
            check(err.bootstrap() == "identity_conflict", err.connection + " " + err.block_reason)
            check("identity.json" in err.block_reason, err.block_reason)
            check(err.session_id == "", err.session_id)
            profile = new_session(err_server, err_root + "b", contract_cfg(err_server.url()))
            err_server.store.connect_error = {"status": 409, "error": "incompatible map revision"}
            check(profile.bootstrap() == "incompatible", profile.connection + " " + profile.block_reason)
            check("incompatible map revision" in profile.block_reason, profile.block_reason)
            check(profile.connection != "identity_conflict", profile.connection)
            check(profile.session_id == "", profile.session_id)
            err_server.store.connect_error = None
            bad = new_session(err_server, err_root + "c", contract_cfg(err_server.url()))
            err_server.store.register_error = {"status": 422, "error": "bad device id"}
            check(bad.bootstrap() == "incompatible", bad.connection + " " + bad.block_reason)
            check("bad device id" in bad.block_reason, bad.block_reason)
            leaked = new_session(err_server, err_root + "d", contract_cfg(err_server.url()))
            leaked_token = leaked.identity["trainer_token"]
            err_server.store.register_error = {"status": 401, "error": "rejected " + leaked_token}
            check(leaked.bootstrap() == "auth_failed", leaked.connection + " " + leaked.block_reason)
            check(leaked_token not in leaked.block_reason and leaked_token not in leaked.last_error, leaked.block_reason)
            check("[redacted]" in leaked.block_reason, leaked.block_reason)
            check(leaked.session_id == "", leaked.session_id)
            since = len(err_server.store.calls)
            leaked.send_heartbeat()
            check(_paths(err_server, since) == [], "auth failure kept calling the server")
            err_server.store.register_error = None
            blank = new_session(err_server, err_root + "e", contract_cfg(err_server.url()))
            err_server.store.omit_session = True
            check(blank.bootstrap() == "waiting", blank.connection + " " + blank.block_reason)
            check(blank.session_id == "", blank.session_id)
            check("session id" in blank.block_reason, blank.block_reason)
            with open(err.identity["path"], "rb") as fh:
                check(fh.read() == saved_identity, "an error replaced the saved identity")
            noted = new_session(err_server, err_root + "f", contract_cfg(err_server.url()))
            noted.review = {"review_state": "archived", "training": "archived", "reason": "ended before play"}
            noted._note_archive("abort", True)
            check("without training" in noted.archive_note and "abort" in noted.archive_note, noted.archive_note)
            noted.review = {"review_state": "rejected", "training": "not_promised", "reason": "non-gameplay outcome"}
            noted._note_archive("abort", True)
            check("rejected" in noted.archive_note and "not_promised" in noted.archive_note, noted.archive_note)
            check(noted.publish_status()["archive_note"] == noted.archive_note, "status hid the archive reason")
        finally:
            err_server.stop()
            shutil.rmtree(err_root, ignore_errors=True)
            for extra in ("b", "c", "d", "e", "f"):
                shutil.rmtree(err_root + extra, ignore_errors=True)
    finally:
        shutil.rmtree(root, ignore_errors=True)


def main():
    test_shapes_and_calibration()
    test_learning_bypass()
    test_disk_and_archive()
    test_contract_fixes()
    test_watchdog_respects_hold()
    test_server_roundtrip()
    test_auth_recovery()
    test_legacy_and_errors()
    print("distributed acceptance checks passed")


if __name__ == "__main__":
    main()

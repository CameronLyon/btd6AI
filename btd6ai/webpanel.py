"""A phone page on this PC's Wi-Fi for the trainer controls.

The page is served only while the desktop panel is open. It is bound to every local
address so a phone on the same network can open it. It is not reachable from the
internet unless the router is told to forward the port, which it should not be.

A password is required. It is created once in runs/_ui/web_password.txt and shown
in the desktop panel.
"""
import json
import os
import secrets
import socket
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs

PORT_FIRST = 8765
PORT_LAST = 8774


def lan_ip():
    """The address other devices on this network use to reach this PC."""
    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        sock.connect(("8.8.8.8", 80))
        return sock.getsockname()[0]
    except OSError:
        return "127.0.0.1"
    finally:
        sock.close()


def load_password(runs_dir):
    folder = os.path.join(runs_dir, "_ui")
    os.makedirs(folder, exist_ok=True)
    path = os.path.join(folder, "web_password.txt")
    if os.path.isfile(path):
        with open(path, encoding="utf-8") as f:
            saved = f.read().strip()
        if saved:
            return saved
    password = secrets.token_urlsafe(6)
    with open(path, "w", encoding="utf-8") as f:
        f.write(password + "\n")
    return password


def _read_json(path):
    try:
        with open(path, encoding="utf-8") as f:
            data = json.load(f)
    except (OSError, ValueError):
        return None
    return data if isinstance(data, dict) else None


def _tail(path, limit=12000):
    try:
        size = os.path.getsize(path)
    except OSError:
        return ""
    try:
        with open(path, "r", encoding="utf-8", errors="replace") as f:
            if size > limit:
                f.seek(size - limit)
                f.readline()
            return f.read()
    except OSError:
        return ""


def _tail_from(path, start, limit=12000):
    """The part of a log written after `start` bytes, capped at the last `limit` bytes."""
    try:
        size = os.path.getsize(path)
    except OSError:
        return ""
    start = max(0, min(int(start or 0), size))
    begin = max(start, size - limit)
    try:
        with open(path, "r", encoding="utf-8", errors="replace") as f:
            f.seek(begin)
            if begin > start:
                f.readline()
            return f.read()
    except OSError:
        return ""


def _choices():
    from btd6ai import mapswitch
    maps, modes = mapswitch.catalog()
    return maps, modes


def _note_jpeg(text):
    import cv2
    import numpy as np
    img = np.zeros((200, 720, 3), np.uint8)
    img[:] = (28, 22, 20)
    cv2.putText(img, (text or "Waiting.")[:90], (16, 110), cv2.FONT_HERSHEY_SIMPLEX, 0.55,
                (214, 226, 231), 1, cv2.LINE_AA)
    ok, buf = cv2.imencode(".jpg", img, [int(cv2.IMWRITE_JPEG_QUALITY), 70])
    return buf.tobytes() if ok else b""


_grab_lock = threading.Lock()
_grabber = {"screen": None, "jpeg": b"", "at": 0.0}
_net_cache = {"at": 0.0, "jpeg": b"", "stamp": None}


def game_jpeg(max_age=3.0):
    """A JPEG of the primary screen, reused for max_age seconds. The bytes stay in memory.

    A new capture is opened on the thread that asks for it and closed afterwards. Reusing one handle
    across the phone server's threads is what made BitBlt fail after the first few pictures."""
    now = time.time()
    with _grab_lock:
        if _grabber["jpeg"] and now - _grabber["at"] < max_age:
            return _grabber["jpeg"]
        try:
            import cv2
            from btd6ai.game_io import Screen
            screen = Screen()
            try:
                frame = screen.grab()
            finally:
                screen.close()
            height, width = frame.shape[:2]
            out_w = 960
            out_h = max(1, int(round(out_w * height / float(width))))
            small = cv2.resize(frame, (out_w, out_h), interpolation=cv2.INTER_AREA)
            ok, buf = cv2.imencode(".jpg", small, [int(cv2.IMWRITE_JPEG_QUALITY), 60])
            if not ok:
                raise RuntimeError("could not encode the screen")
            jpeg = buf.tobytes()
        except Exception as exc:
            return _note_jpeg("No picture: %s" % exc)
        _grabber["jpeg"] = jpeg
        _grabber["at"] = now
        return jpeg


_zone_cache = {"jpeg": b"", "stamp": None}


def _zone_stamp(slug):
    from btd6ai.slotscan import zone_stamp
    return zone_stamp(slug)


def zone_jpeg(runs):
    """The tinted map still. The screen is not captured again while this picture is already saved."""
    from btd6ai.mapswitch import ROOT, current, load_config
    from btd6ai.slotscan import ensure_zone_still
    try:
        cfg = load_config(os.path.join(ROOT, "config.json"))
        slug = current(cfg)[0]
    except (OSError, ValueError):
        slug = None
    path = ensure_zone_still(slug) if slug else None
    if not path:
        return _note_jpeg("No map picture yet. Sweep the map from the Map tab.")
    try:
        stamp = os.path.getmtime(path)
    except OSError:
        return _note_jpeg("No map picture yet. Sweep the map from the Map tab.")
    if _zone_cache["jpeg"] and _zone_cache["stamp"] == stamp:
        return _zone_cache["jpeg"]
    try:
        import cv2
        img = cv2.imread(path)
        if img is None:
            raise RuntimeError("could not read the saved map picture")
        height, width = img.shape[:2]
        out_w = 960
        out_h = max(1, int(round(out_w * height / float(width))))
        small = cv2.resize(img, (out_w, out_h), interpolation=cv2.INTER_AREA)
        ok, buf = cv2.imencode(".jpg", small, [int(cv2.IMWRITE_JPEG_QUALITY), 70])
        if not ok:
            raise RuntimeError("could not encode the map")
        jpeg = buf.tobytes()
    except Exception as exc:
        return _note_jpeg("No map picture: %s" % exc)
    _zone_cache["jpeg"] = jpeg
    _zone_cache["stamp"] = stamp
    return jpeg


def net_jpeg(runs):
    """The node picture, as a JPEG, for the phone's Algorithm tab."""
    now = time.time()
    path = os.path.join(runs, "_ui", "act.npz")
    try:
        stamp = os.path.getmtime(path)
    except OSError:
        stamp = None
    if _net_cache["jpeg"] and _net_cache["stamp"] == stamp and now - _net_cache["at"] < 0.8:
        return _net_cache["jpeg"]
    from btd6ai import livefeed
    live = _read_json(os.path.join(runs, "_ui", "live.json")) or {}
    if stamp is None or not livefeed.live_is_current(live, livefeed.status_floor(runs)):
        jpeg = _note_jpeg("Waiting for a decision.")
    else:
        jpeg = _draw_net(path)
    _net_cache["jpeg"] = jpeg
    _net_cache["at"] = now
    _net_cache["stamp"] = stamp
    return jpeg


def _draw_net(path):
    import cv2
    import numpy as np
    from btd6ai.netdraw import scene
    try:
        with np.load(path) as z:
            acts = []
            i = 0
            while "a%d" % i in z.files:
                acts.append(np.asarray(z["a%d" % i]).astype(np.int16).ravel())
                i += 1
            chosen = int(z["chosen"]) if "chosen" in z.files else -1
    except Exception:
        return _note_jpeg("Waiting for a decision.")
    if not acts:
        return _note_jpeg("Waiting for a decision.")
    drawn = scene(acts, chosen, 960, 780)
    img = np.zeros((780, 960, 3), np.uint8)
    img[:] = _bgr(drawn["bg"])
    for edge in drawn["edges"]:
        g = int(edge["gray"])
        cv2.line(img, (int(edge["x1"]), int(edge["y1"])), (int(edge["x2"]), int(edge["y2"])),
                 (g, g, g), int(edge["width"]), cv2.LINE_AA)
    for node in drawn["nodes"]:
        center = (int(node["x"]), int(node["y"]))
        cv2.circle(img, center, int(node["r"]), _bgr(node["fill"]), -1, cv2.LINE_AA)
        cv2.circle(img, center, int(node["r"]), _bgr(node["outline"]), int(node["width"]), cv2.LINE_AA)
    for arrow in drawn["arrows"]:
        pts = np.array([(int(x), int(y)) for x, y in arrow["pts"]], np.int32)
        cv2.fillConvexPoly(img, pts, _bgr(arrow["fill"]), cv2.LINE_AA)
    for label in drawn["labels"]:
        text = label["text"]
        scale = 0.55 if label["size"] >= 14 else 0.42
        (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, 1)
        org = (int(label["x"] - tw / 2), int(label["y"] + th / 2))
        cv2.putText(img, text, org, cv2.FONT_HERSHEY_SIMPLEX, scale, (40, 40, 40), 1, cv2.LINE_AA)
    ok, buf = cv2.imencode(".jpg", img, [int(cv2.IMWRITE_JPEG_QUALITY), 82])
    return buf.tobytes() if ok else _note_jpeg("Waiting for a decision.")


def _bgr(color):
    h = color.lstrip("#")
    return (int(h[4:6], 16), int(h[2:4], 16), int(h[0:2], 16))


def _newest_log(runs_dir):
    best, stamp = None, -1
    if not os.path.isdir(runs_dir):
        return None
    for name in os.listdir(runs_dir):
        path = os.path.join(runs_dir, name, "train.log")
        if not os.path.isfile(path):
            continue
        try:
            mt = os.path.getmtime(path)
        except OSError:
            continue
        if mt > stamp:
            best, stamp = path, mt
    return best


class _Server(ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = True

    def handle_error(self, request, client_address):
        err = sys.exc_info()[1]
        if isinstance(err, (ConnectionResetError, BrokenPipeError, ConnectionAbortedError, TimeoutError)):
            return
        super().handle_error(request, client_address)

    def __init__(self, address, runs_dir, hooks, password):
        super().__init__(address, _Handler)
        self.runs = runs_dir
        self.hooks = hooks
        self.password = password
        self.sessions = set()


class _Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, fmt, *args):
        return

    def handle_error(self):
        err = sys.exc_info()[1]
        if isinstance(err, (ConnectionResetError, BrokenPipeError, ConnectionAbortedError, TimeoutError)):
            return
        super().handle_error()

    def do_GET(self):
        path = self.path.split("?", 1)[0]
        if path == "/api/status":
            if not self._authed():
                self._json({"ok": False, "error": "sign in"}, 401)
                return
            self._json(self.server_status())
            return
        if path == "/api/frame.jpg":
            self._picture(game_jpeg)
            return
        if path == "/api/zones.jpg":
            self._picture(lambda: zone_jpeg(self.server.runs))
            return
        if path == "/api/net.jpg":
            self._picture(lambda: net_jpeg(self.server.runs))
            return
        if path in ("/", "/login"):
            self._html(PAGE if self._authed() else LOGIN)
            return
        self.send_error(404)

    def do_POST(self):
        path = self.path.split("?", 1)[0]
        length = int(self.headers.get("Content-Length") or 0)
        if length > 8000:
            self._json({"ok": False, "error": "too large"}, 413)
            return
        raw = self.rfile.read(length) if length else b""
        if path == "/login":
            self._login(raw)
            return
        if path == "/api/action":
            if not self._authed():
                self._json({"ok": False, "error": "sign in"}, 401)
                return
            try:
                body = json.loads(raw.decode("utf-8") or "{}")
            except ValueError:
                self._json({"ok": False, "error": "bad json"}, 400)
                return
            if not isinstance(body, dict):
                self._json({"ok": False, "error": "bad json"}, 400)
                return
            self._json(self._action(body))
            return
        self.send_error(404)

    def _login(self, raw):
        fields = parse_qs(raw.decode("utf-8", errors="replace"), keep_blank_values=True)
        given = (fields.get("password") or [""])[0]
        if not secrets.compare_digest(given, self.server.password):
            time.sleep(0.4)
            self._html(LOGIN.replace("<!--err-->", "Wrong password."))
            return
        token = secrets.token_urlsafe(24)
        self.server.sessions.add(token)
        body = b'<meta http-equiv="refresh" content="0; url=/">'
        self.send_response(303)
        self.send_header("Location", "/")
        self.send_header("Set-Cookie", "session=%s; HttpOnly; SameSite=Strict; Path=/" % token)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def _authed(self):
        raw = self.headers.get("Cookie") or ""
        for part in raw.split(";"):
            name, _, value = part.strip().partition("=")
            if name == "session" and value in self.server.sessions:
                return True
        return False

    def _html(self, text):
        data = text.encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(data)

    def _json(self, payload, code=200):
        self._bytes(json.dumps(payload).encode("utf-8"), "application/json", code)

    def _picture(self, loader):
        if not self._authed():
            self.send_error(401)
            return
        self._bytes(loader(), "image/jpeg")

    def _bytes(self, data, content_type, code=200):
        self.send_response(code)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(data)

    def server_status(self):
        from btd6ai import brains, livefeed
        from btd6ai.heroes import HEROES
        from ui import connection_state

        runs = self.server.runs
        live = _read_json(os.path.join(runs, "_ui", "live.json")) or {}
        floor = livefeed.status_floor(runs)
        current = livefeed.live_is_current(live, floor)
        ts = live.get("ts") if current else None
        live_age = None if not ts else max(0.0, time.time() - float(ts))
        presence = livefeed.presence_age(runs)
        worker = False
        try:
            worker = bool(self.server.hooks.running())
        except Exception:
            worker = False
        paused = os.path.isfile(livefeed.pause_path(runs))
        state = connection_state(worker, presence, live_age, paused)
        session = livefeed._read_json(livefeed.session_path(runs)) or {}
        switch = livefeed._read_json(livefeed.switch_path(runs)) or {}
        log_path = (live.get("log") if current else None) or _newest_log(runs)
        if session.get("started"):
            try:
                start_at = int((session.get("logs") or {}).get(log_path, 0) or 0)
            except (TypeError, ValueError):
                start_at = 0
            log_text = _tail_from(log_path, start_at) if log_path else ""
        else:
            log_text = _tail(log_path) if log_path else ""
        maps, modes = _choices()
        slug, mode_id = "", ""
        try:
            from btd6ai import mapswitch
            cfg = mapswitch.load_config(os.path.join(mapswitch.ROOT, "config.json"))
            found = mapswitch.current(cfg)
            slug, mode_id = found[0] or "", found[1] or ""
        except (OSError, ValueError):
            pass
        return {
            "ok": True,
            "state": state,
            "paused": paused,
            "live": live if current else {},
            "brains": brains.list_brains(runs),
            "default": brains.get_default(runs) or "",
            "settings": brains.read_settings(runs),
            "heroes": [{"id": h["id"], "label": h["label"]} for h in HEROES],
            "log": log_text,
            "session": session.get("started") or 0,
            "switch": switch,
            "maps": maps,
            "modes": modes,
            "map": slug,
            "mode": mode_id,
            "zones_ts": _zone_stamp(slug),
        }

    def _action(self, body):
        op = str(body.get("op") or "")
        try:
            if op == "start":
                self.server.hooks.request_start()
                return {"ok": True}
            if op == "stop":
                self.server.hooks.request_stop()
                return {"ok": True}
            if op == "pause":
                return {"ok": True, "paused": _toggle_pause(self.server.runs)}
            if op == "explore":
                return _explore(self.server.runs, body)
            if op == "hero":
                return _hero(self.server.runs, body)
            if op in ("restart_explore", "explore_restart"):
                return _restart_explore(self.server.runs)
            if op == "set_default":
                return _set_default(self.server.runs, body.get("run"))
            if op == "reseed":
                return _reseed(self.server.runs, body.get("src"), body.get("dst"))
            if op == "switch_map":
                return _switch_map(self.server.hooks, body.get("map"), body.get("mode"))
        except Exception as exc:
            return {"ok": False, "error": str(exc)}
        return {"ok": False, "error": "unknown action"}


def _toggle_pause(runs):
    from btd6ai import livefeed
    path = livefeed.pause_path(runs)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    if os.path.isfile(path):
        try:
            os.remove(path)
        except OSError:
            pass
        return False
    with open(path, "w", encoding="utf-8") as f:
        f.write("1")
    return True


def _explore(runs, body):
    from btd6ai import brains, livefeed
    try:
        hold = int(float(body.get("hold")))
        decay = int(float(body.get("decay")))
        start = float(body.get("start")) / 100.0
        floor = float(body.get("floor")) / 100.0
    except (TypeError, ValueError):
        return {"ok": False, "error": "exploration values need to be numbers"}
    if not (0 <= floor <= start <= 1) or decay < 1 or hold < 0:
        return {"ok": False, "error": "start percent should be at least the floor"}
    cmd = {"op": "explore", "eps_hold_episodes": hold, "eps_decay_episodes": decay,
           "eps_start": round(start, 4), "eps_end": round(floor, 4)}
    brains.write_settings(runs, cmd)
    livefeed.send_command(runs, cmd)
    return {"ok": True}


def _hero(runs, body):
    from btd6ai import brains
    from btd6ai.heroes import hero_by_id
    hero = hero_by_id(body.get("name"))
    if hero is None:
        return {"ok": False, "error": "pick a hero from the list"}
    on = body.get("enabled", True)
    if isinstance(on, str):
        on = on.strip().lower() not in ("0", "false", "no", "off")
    brains.write_settings(runs, {"hero_name": hero["id"], "hero_enabled": bool(on)})
    state = "on" if on else "off"
    return {"ok": True, "when": "%s is %s. Applies the next time training starts." % (hero["label"], state)}


def _restart_explore(runs):
    from btd6ai import livefeed
    presence = livefeed.presence_age(runs)
    live = _read_json(os.path.join(runs, "_ui", "live.json")) or {}
    ts = live.get("ts")
    fresh = (presence is not None and presence < 3) or (ts is not None and time.time() - float(ts) < 20)
    if not fresh:
        return {"ok": False, "error": "the trainer is not running"}
    livefeed.send_command(runs, {"op": "restart_explore"})
    return {"ok": True, "when": "after this game"}


def _set_default(runs, name):
    from btd6ai import brains, livefeed
    name = str(name or "").strip()
    known = {b["run"] for b in brains.list_brains(runs)}
    if name not in known:
        return {"ok": False, "error": "pick a saved brain"}
    brains.set_default(runs, name)
    livefeed.send_command(runs, {"op": "set_default", "run": name})
    return {"ok": True}


def _switch_map(hooks, slug, mode_id):
    maps, modes = _choices()
    slug = str(slug or "").strip()
    mode_id = str(mode_id or "").strip()
    known_maps = {m["slug"] for m in maps}
    mode = next((m for m in modes if m["id"] == mode_id), None)
    if slug not in known_maps or mode is None:
        return {"ok": False, "error": "pick a map and a mode"}
    if not mode["supported"]:
        return {"ok": False, "error": "%s is not set up to be played by the bot yet" % mode["name"]}
    hooks.request_switch(slug, mode_id)
    return {"ok": True, "when": "the mouse will open that map"}


def _reseed(runs, src, dst):
    from btd6ai import brains, livefeed
    src = str(src or brains.get_default(runs) or "").strip()
    dst = str(dst or "").strip()
    known = {b["run"] for b in brains.list_brains(runs)}
    if not src or not dst:
        return {"ok": False, "error": "pick a default and the map that should receive it"}
    if src == dst:
        return {"ok": False, "error": "a map cannot be founded on itself"}
    if dst not in known or src not in known:
        return {"ok": False, "error": "pick a saved brain"}
    live = _read_json(os.path.join(runs, "_ui", "live.json")) or {}
    ts = live.get("ts")
    fresh_live = ts is not None and (time.time() - float(ts)) < 20
    presence = livefeed.presence_age(runs)
    running = (presence is not None and presence < 3) or fresh_live
    if running and live.get("run") == dst:
        livefeed.send_command(runs, {"op": "reseed", "run": src})
        return {"ok": True, "when": "after this game"}
    folder = os.path.join(runs, dst)
    os.makedirs(folder, exist_ok=True)
    with open(os.path.join(folder, "reseed.flag"), "w", encoding="utf-8") as f:
        f.write(src)
    return {"ok": True, "when": "next start"}


def serve(runs_dir, hooks, port=PORT_FIRST):
    """Listen on the local network. Returns {url, password, port}. Raises OSError if every port is taken."""
    password = load_password(runs_dir)
    last = None
    httpd = None
    chosen = port
    for chosen in range(port, port + (PORT_LAST - PORT_FIRST) + 1):
        try:
            httpd = _Server(("0.0.0.0", chosen), runs_dir, hooks, password)
            break
        except OSError as exc:
            last = exc
            httpd = None
    if httpd is None:
        raise last
    thread = threading.Thread(target=httpd.serve_forever, name="trainer-web", daemon=True)
    thread.start()
    ip = lan_ip()
    return {"url": "http://%s:%d" % (ip, chosen), "password": password, "port": chosen, "server": httpd}


LOGIN = """<!DOCTYPE html>
<html lang="en"><head>
<meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>BTD6 trainer</title>
<style>
  body { margin: 0; background: #14161c; color: #e7e2d6; font: 16px/1.4 "Segoe UI", sans-serif; }
  main { max-width: 420px; margin: 12vh auto; padding: 24px; }
  h1 { font-size: 22px; margin: 0 0 8px; }
  p { color: #93a0b5; }
  input { width: 100%; box-sizing: border-box; margin: 12px 0; padding: 14px; border: 0; border-radius: 8px;
          background: #1c2230; color: #e7e2d6; font-size: 18px; }
  button { width: 100%; padding: 14px; border: 0; border-radius: 8px; background: #e0a45c; color: #14161c;
           font-size: 18px; font-weight: 700; }
  .err { color: #e07a7a; min-height: 1.2em; }
</style></head><body><main>
<h1>BTD6 trainer</h1>
<p>This page is on your home Wi-Fi. The password is on the trainer window.</p>
<form method="post" action="/login">
  <input type="password" name="password" autofocus autocomplete="current-password" placeholder="Password">
  <div class="err"><!--err--></div>
  <button type="submit">Open</button>
</form>
</main></body></html>
"""


PAGE = r"""<!DOCTYPE html>
<html lang="en"><head>
<meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>BTD6 trainer</title>
<style>
  body { margin: 0; background: #14161c; color: #e7e2d6; font: 16px/1.4 "Segoe UI", sans-serif; }
  header, section { padding: 14px 16px; }
  header { display: flex; justify-content: space-between; align-items: baseline; gap: 12px; }
  h1 { font-size: 20px; margin: 0; }
  #state { font-weight: 700; }
  #map { color: #e0a45c; padding: 0 16px 8px; }
  .grid { display: grid; grid-template-columns: repeat(3, 1fr); gap: 8px; }
  .stat { background: #1c2230; border-radius: 8px; padding: 8px 10px; }
  .stat span { display: block; color: #93a0b5; font-size: 12px; }
  .stat b { font-size: 18px; }
  .card { background: #1c2230; border-radius: 10px; padding: 12px; margin: 10px 16px; }
  .card h2 { margin: 0 0 8px; font-size: 14px; color: #93a0b5; font-weight: 600; }
  pre { white-space: pre-wrap; margin: 0; font: 13px/1.35 Consolas, monospace; }
  .row { display: flex; flex-wrap: wrap; gap: 8px; }
  button { border: 0; border-radius: 8px; padding: 12px 14px; background: #2a3344; color: #e7e2d6; font-size: 16px; }
  button.go { background: #8dceab; color: #142018; font-weight: 700; }
  button.stop { background: #e07a7a; color: #2a1010; font-weight: 700; }
  label { display: flex; flex-direction: column; gap: 4px; color: #93a0b5; font-size: 12px; }
  input, select { background: #14161c; color: #e7e2d6; border: 0; border-radius: 6px; padding: 10px; font-size: 16px; }
  #msg { min-height: 1.2em; color: #e0b15c; padding: 0 16px; }
  .live { color: #8dceab; } .paused { color: #e0b15c; } .off { color: #93a0b5; }
  nav.tabs { display: flex; gap: 8px; padding: 0 16px 8px; overflow-x: auto; }
  button.tab { background: #1c2230; white-space: nowrap; }
  button.tab.on { background: #2c3548; color: #e0a45c; }
  #shot, #net, #zones { width: 100%; height: auto; border-radius: 8px; background: #10131a; display: block; }
  select { width: 100%; box-sizing: border-box; }
  .hint { color: #93a0b5; font-size: 13px; margin: 0 0 8px; }
</style></head><body>
<header><h1>BTD6 trainer</h1><div id="state" class="off">…</div></header>
<nav class="tabs">
  <button class="tab on" data-tab="main" type="button">Main</button>
  <button class="tab" data-tab="algo" type="button">Algorithm</button>
  <button class="tab" data-tab="term" type="button">Terminal</button>
  <button class="tab" data-tab="stream" type="button">Stream</button>
</nav>
<div id="view-main">
<div id="map"></div>
<section class="grid" id="stats"></section>
<div id="msg"></div>
<section class="card"><h2>What it just did</h2><pre id="did">—</pre></section>
<section class="card"><h2>What the network wants</h2><pre id="want">—</pre></section>
<section class="card">
  <div class="row">
    <button class="go" id="start">Start training</button>
    <button class="stop" id="stop">Stop</button>
    <button id="pause">Pause</button>
  </div>
</section>
<section class="card">
  <h2>Map and mode</h2>
  <p class="hint">Stops training, opens that map, and sweeps tower spots when the map changes.</p>
  <label>Map<select id="playMap"></select></label>
  <label style="margin-top:8px">Mode<select id="playMode"></select></label>
  <div class="row" style="margin-top:10px">
    <button id="switchMap">Switch map</button>
  </div>
</section>
<section class="card">
  <h2>Exploration</h2>
  <div class="row">
    <label>Hold<input id="hold" inputmode="numeric" value="120"></label>
    <label>Ease over<input id="decay" inputmode="numeric" value="800"></label>
    <label>Start %<input id="estart" inputmode="numeric" value="90"></label>
    <label>Floor %<input id="efloor" inputmode="numeric" value="22"></label>
  </div>
  <div class="row" style="margin-top:10px">
    <button id="apply">Apply exploration</button>
    <button id="restart">Restart exploration</button>
  </div>
</section>
<section class="card">
  <h2>Hero</h2>
  <p class="hint">One buy, like any other tower. The bot learns that hero's pops and can place only one. Equip the same hero in the game. Applies the next time training starts.</p>
  <label>Hero<select id="hero"></select></label>
  <label style="margin-top:8px"><span>Hero plays</span><input id="heroOn" type="checkbox" checked></label>
  <div class="row" style="margin-top:10px">
    <button id="applyHero">Apply hero</button>
  </div>
</section>
<section class="card">
  <h2>Default algorithm</h2>
  <select id="brains"></select>
  <div class="row" style="margin-top:10px">
    <button id="default">Set as default</button>
    <button id="reseed">Replace this map with the default</button>
  </div>
</section>
</div>
<section id="view-algo" hidden>
  <section class="card">
    <h2>Algorithm</h2>
    <p class="hint">A web of the network. Each circle is a slice of that layer: darker means those nodes are firing. A darker wire means both ends are active, so the picture shifts as the network learns. Gold is the action that was taken.</p>
    <img id="net" alt="Network">
  </section>
</section>
<section id="view-term" hidden>
  <section class="card"><h2>Terminal</h2><pre id="log"></pre></section>
</section>
<section id="view-stream" hidden>
  <section class="card">
    <h2>Stream</h2>
    <p class="hint">The primary screen, refreshed every few seconds.</p>
    <img id="shot" alt="Game">
    <h2 style="margin-top:14px">Map zones</h2>
    <p class="hint">Green is land, blue is water, red is an obstacle. One still of the map from the last sweep. It does not refresh while you watch.</p>
    <img id="zones" alt="Map zones">
  </section>
</section>
<script>
const STATS = [["episode","Episode"],["explore","Exploration"],["round","Round"],["lives","Lives"],
  ["money","Money"],["best","Best"],["avg","Avg 10"],["wins","Wins"],["loss","Loss"]];
const box = document.getElementById("stats");
for (const [k, name] of STATS) {
  const d = document.createElement("div");
  d.className = "stat";
  d.innerHTML = "<span>" + name + "</span><b id='s-" + k + "'>—</b>";
  box.appendChild(d);
}
let seeded = false;
let brainKey = "";
let choiceKey = "";
let heroKey = "";
let switchSeen = 0;
let shotAt = 0;
let zonesStamp = null;
function text(id, value) { document.getElementById(id).textContent = value || "—"; }
function showTab(name) {
  document.querySelectorAll("button.tab").forEach(b => b.classList.toggle("on", b.dataset.tab === name));
  document.getElementById("view-main").hidden = name !== "main";
  document.getElementById("view-algo").hidden = name !== "algo";
  document.getElementById("view-term").hidden = name !== "term";
  document.getElementById("view-stream").hidden = name !== "stream";
  refreshPictures(true);
}
document.querySelectorAll("button.tab").forEach(b => b.onclick = () => showTab(b.dataset.tab));
function refreshPictures(force) {
  const now = Date.now();
  if (!document.getElementById("view-algo").hidden) {
    document.getElementById("net").src = "/api/net.jpg?t=" + now;
  }
  if (!document.getElementById("view-stream").hidden && (force || now - shotAt > 2800)) {
    shotAt = now;
    document.getElementById("shot").src = "/api/frame.jpg?t=" + now;
    loadZones(window._zonesTs || "");
  }
}
function loadZones(stamp) {
  const key = stamp || "";
  if (key === zonesStamp && document.getElementById("zones").getAttribute("src")) return;
  zonesStamp = key;
  document.getElementById("zones").src = "/api/zones.jpg?t=" + (key || "0");
}
function fillSelect(id, items, valueKey, labelKey, preferred) {
  const sel = document.getElementById(id);
  const keep = sel.value || preferred || "";
  sel.innerHTML = "";
  for (const item of items) {
    const o = document.createElement("option");
    o.value = item[valueKey];
    o.textContent = item[labelKey];
    sel.appendChild(o);
  }
  if ([...sel.options].some(o => o.value === keep)) sel.value = keep;
}
async function act(op, extra) {
  document.getElementById("msg").textContent = "";
  const r = await fetch("/api/action", {method:"POST", headers:{"Content-Type":"application/json"},
    body: JSON.stringify(Object.assign({op: op}, extra || {}))});
  if (r.status === 401) { location.reload(); return; }
  const data = await r.json();
  if (!data.ok) document.getElementById("msg").textContent = data.error || "that did not work";
  else if (data.when) document.getElementById("msg").textContent = data.when;
  tick();
}
document.getElementById("start").onclick = () => act("start");
document.getElementById("stop").onclick = () => act("stop");
document.getElementById("pause").onclick = () => act("pause");
document.getElementById("apply").onclick = () => act("explore", {
  hold: document.getElementById("hold").value, decay: document.getElementById("decay").value,
  start: document.getElementById("estart").value, floor: document.getElementById("efloor").value});
document.getElementById("restart").onclick = () => act("explore_restart");
document.getElementById("applyHero").onclick = () => act("hero", {
  name: document.getElementById("hero").value,
  enabled: document.getElementById("heroOn").checked});
document.getElementById("default").onclick = () => act("set_default", {run: document.getElementById("brains").value});
document.getElementById("reseed").onclick = () => {
  const src = document.getElementById("brains").value;
  if (!confirm("Copy " + src + " into the map that is running? Its prices stay. Its memory of past games is cleared.")) return;
  act("reseed", {src: src});
};
document.getElementById("switchMap").onclick = () => {
  const mapName = document.getElementById("playMap").selectedOptions[0];
  const modeName = document.getElementById("playMode").selectedOptions[0];
  const label = (mapName ? mapName.textContent : "this map") + " / " + (modeName ? modeName.textContent : "this mode");
  if (!confirm("Stop training and take the mouse to open " + label + "? A different map is swept for tower spots.")) return;
  act("switch_map", {map: document.getElementById("playMap").value, mode: document.getElementById("playMode").value});
};
async function tick() {
  const r = await fetch("/api/status");
  if (r.status === 401) { location.reload(); return; }
  const s = await r.json();
  const st = document.getElementById("state");
  st.textContent = s.state === "not_running" ? "not running" : s.state;
  st.className = (s.state === "live" || s.state === "running") ? "live" : (s.state === "paused" ? "paused" : "off");
  document.getElementById("pause").textContent = s.paused ? "Resume" : "Pause";
  const live = s.live || {};
  const sw = s.switch || {};
  const title = live.label || live.run || sw.label || (sw.phase === "working" ? sw.message : "") || "No map is running.";
  text("map", [title, live.phase || ""].filter(Boolean).join("   "));
  const eps = live.epsilon;
  const put = {
    episode: live.episode, explore: eps == null ? "—" : Math.round(100 * eps) + "%",
    round: live.round == null ? "—" : (live.max_round ? live.round + "/" + live.max_round : live.round),
    lives: live.lives, money: live.money == null ? "—" : "$" + live.money,
    best: live.best, avg: live.avg10, wins: live.wins, loss: live.loss === "" || live.loss == null ? "—" : live.loss
  };
  for (const k in put) document.getElementById("s-" + k).textContent = put[k] == null ? "—" : put[k];
  text("did", [live.reason, live.detail || live.did].filter(Boolean).join("\n"));
  const want = (live.want || []).map((w, i) => (i + 1) + ".  " + (w.desc || "") + "   " + (w.q ?? ""));
  text("want", want.join("\n"));
  text("log", s.log);
  if (sw.message && sw.ts !== switchSeen) {
    switchSeen = sw.ts;
    document.getElementById("msg").textContent = sw.message;
    if (sw.phase === "done" && s.map) {
      document.getElementById("playMap").value = s.map;
      document.getElementById("playMode").value = s.mode;
    }
  }
  const choice = (s.maps || []).map(m => m.slug).join("|") + "#" + (s.modes || []).map(m => m.id).join("|");
  if (choice !== choiceKey) {
    choiceKey = choice;
    fillSelect("playMap", s.maps || [], "slug", "name", s.map);
    fillSelect("playMode", s.modes || [], "id", "name", s.mode);
  }
  const names = (s.brains || []).map(b => b.run);
  const key = names.join("|");
  if (key !== brainKey) {
    brainKey = key;
    const sel = document.getElementById("brains");
    const prev = sel.value || s.default;
    sel.innerHTML = "";
    for (const n of names) {
      const o = document.createElement("option");
      o.value = n; o.textContent = n;
      sel.appendChild(o);
    }
    if (names.indexOf(prev) >= 0) sel.value = prev;
    else if (s.default) sel.value = s.default;
  }
  if (!seeded && s.settings) {
    seeded = true;
    const g = s.settings;
    if (g.eps_hold_episodes != null) document.getElementById("hold").value = g.eps_hold_episodes;
    if (g.eps_decay_episodes != null) document.getElementById("decay").value = g.eps_decay_episodes;
    if (g.eps_start != null) document.getElementById("estart").value = Math.round(100 * g.eps_start);
    if (g.eps_end != null) document.getElementById("efloor").value = Math.round(100 * g.eps_end);
    document.getElementById("heroOn").checked = g.hero_enabled !== false;
  }
  const heroNames = (s.heroes || []).map(h => h.id).join("|");
  if (heroNames && heroNames !== heroKey) {
    heroKey = heroNames;
    const keep = (s.settings && s.settings.hero_name) || document.getElementById("hero").value || "silas";
    fillSelect("hero", s.heroes, "id", "label", keep);
  }
  window._zonesTs = s.zones_ts || "";
  if (!document.getElementById("view-stream").hidden) loadZones(window._zonesTs);
  refreshPictures(false);
}
tick();
setInterval(tick, 1000);
</script>
</body></html>
"""

#!/usr/bin/env python
"""Discord panel for the trainer.

It starts only from the trainer window's Discord tab (Turn on). Fill in
discord_bot.json first (token, channel id, your user id). The panel message
refreshes a screenshot about every 2 seconds. Buttons in the message start
and stop training, set the exploration percent, and shut the trainer down.
Only the user ids listed in the config can press them. The bot stops itself
when that window closes or the kill switch is confirmed.

chat_channel_id is a second channel. When a person sends a message there, the
bot posts one reply from discord_lines.py and then waits for the next person.

builds_channel_id is a third channel. It shows the last game's score and a
summary of what the network has kept (recent scores, banned placements,
excluded startups). Those messages are replaced when a game ends or when the
saved weights change, so only the newest game is showing.
"""
import asyncio
import ctypes
import io
import json
import math
import os
import random
import sys
import threading
import time

from discord_lines import LINES

ROOT = os.path.dirname(os.path.abspath(__file__))
CONFIG_PATH = os.path.join(ROOT, "discord_bot.json")
RUNS = os.path.join(ROOT, "runs")
NOTE_PATH = os.path.join(ROOT, "saving_for.txt")
PANEL_ID_PATH = os.path.join(RUNS, "_ui", "discord_message_id.txt")
BUILDS_ID_PATH = os.path.join(RUNS, "_ui", "discord_builds_id.txt")
REWARD_ID_PATH = os.path.join(RUNS, "_ui", "discord_reward_id.txt")
REWARD_PATH = os.path.join(RUNS, "_ui", "reward_update.json")
NET_UPDATE_PATH = os.path.join(RUNS, "_ui", "net_update.json")
REFRESH_SECONDS = 2
KILL_WINDOW = 20

_EMPTY_CONFIG = {
    "token": "",
    "channel_id": "",
    "user_ids": [],
    "chat_channel_id": "",
    "builds_channel_id": "",
}


_INCOME = {"banana_farm"}
_PATH = ("top", "middle", "bottom")


def _pretty(name):
    return str(name).replace("_", " ").title()


def _build_rows(book, kind):
    """[(effectiveness, times tried, label)] from build_eff or the older path_eff notebook."""
    rows = []
    if not isinstance(book, dict):
        return rows
    for key, val in book.items():
        if not isinstance(val, (list, tuple)) or len(val) < 2:
            continue
        try:
            eff, n = float(val[0]), int(val[1])
        except (TypeError, ValueError):
            continue
        if n < 1:
            continue
        from btd6ai.rewardlog import reward_for_eff
        eff = reward_for_eff(eff)
        parts = str(key).split("|")
        if len(parts) != 2 or parts[0] in _INCOME:
            continue
        if kind == "build":
            bits = parts[1].split("-")
            if len(bits) != 3 or not all(bit.isdigit() for bit in bits):
                continue
            label = "%s %s" % (_pretty(parts[0]), parts[1])
        else:
            if parts[1] not in ("0", "1", "2"):
                continue
            label = "%s, %s path" % (_pretty(parts[0]), _PATH[int(parts[1])])
        rows.append((eff, n, label))
    rows.sort(key=lambda row: (-row[0], -row[1], row[2]))
    return rows


def _build_line(i, row):
    reward, n, label = row
    from btd6ai.rewardlog import num
    return "%d. %s — %s reward — tried %d" % (i, label, num(reward), n)


def format_best_builds(knowledge, limit=10):
    """The popping builds this run has measured, best first.

    `build_eff` is the exact upgrade (Sniper 4-0-2). Older notebooks only stored which
    path was upgraded, so that list is shown until a finished game writes the exact one.
    A farm's counter is cash, so it is left out of a bloon-popping list.
    """
    knowledge = knowledge or {}
    builds = _build_rows(knowledge.get("build_eff"), "build")
    if builds:
        return "\n".join(_build_line(i, row) for i, row in enumerate(builds[:limit], 1))
    paths = _build_rows(knowledge.get("path_eff"), "path")
    if paths:
        lines = ["Exact crosspaths (such as 4-0-2) start with the next finished game. Until then, which path was upgraded:"]
        lines.extend(_build_line(i, row) for i, row in enumerate(paths[:limit], 1))
        return "\n".join(lines)
    return "None yet. A finished game records the upgrade each tower had, and the reward it was paid."


def popping_chart_rows(knowledge, limit=None):
    """(rows, note). Rows are (reward, times tried, label), highest reward first."""
    knowledge = knowledge or {}
    builds = _build_rows(knowledge.get("build_eff"), "build")
    if builds:
        return (builds[:limit] if limit else builds), ""
    paths = _build_rows(knowledge.get("path_eff"), "path")
    if paths:
        return (paths[:limit] if limit else paths), (
            "Exact crosspaths (such as 4-0-2) start with the next finished game. "
            "Until then, which path was upgraded."
        )
    return [], "None yet. A finished game records the upgrade each tower had, and the reward it was paid."


def _font(size):
    from PIL import ImageFont
    for path in (r"C:\Windows\Fonts\segoeui.ttf", r"C:\Windows\Fonts\arial.ttf"):
        if os.path.isfile(path):
            try:
                return ImageFont.truetype(path, size)
            except OSError:
                continue
    return ImageFont.load_default()


def _axis_limit(peak):
    peak = float(peak)
    if peak <= 0:
        return 1.0
    padded = peak * 1.08
    raw = padded / 5.0
    mag = 10 ** math.floor(math.log10(max(raw, 1e-9)))
    for step in (1, 2, 2.5, 5, 10):
        size = step * mag
        ceiling = math.ceil(padded / size - 1e-9) * size
        if ceiling + 1e-9 >= padded:
            return float(ceiling)
    return float(padded)


def _fit_label(draw, text, font, width):
    if draw.textlength(text, font=font) <= width:
        return text
    while text and draw.textlength(text + "…", font=font) > width:
        text = text[:-1]
    return (text + "…") if text else "…"


_BAR_COLORS = (
    (255, 107, 102),
    (244, 82, 82),
    (232, 64, 72),
    (214, 48, 62),
    (196, 36, 54),
    (176, 30, 48),
    (156, 26, 44),
    (136, 22, 40),
    (118, 18, 36),
    (100, 16, 32),
)


def render_builds_chart(rows):
    """Horizontal bars, strongest at the top with the longest bar. PNG bytes."""
    from PIL import Image, ImageDraw
    rows = list(rows or [])
    if not rows:
        return None
    left, right, top, bottom = 360, 36, 28, 52
    bar_h, gap, plot_w = 26, 18, 560
    n = len(rows)
    width = left + plot_w + right
    height = top + n * bar_h + (n - 1) * gap + bottom
    image = Image.new("RGB", (width, height), (255, 255, 255))
    draw = ImageDraw.Draw(image)
    label_font = _font(16)
    tick_font = _font(13)
    peak = max(float(row[0]) for row in rows)
    limit = _axis_limit(peak)
    plot_top = top
    plot_bottom = top + n * bar_h + (n - 1) * gap
    grid = (226, 232, 240)
    ink = (30, 41, 59)
    mute = (100, 116, 139)
    ticks = 5
    for i in range(ticks + 1):
        value = limit * i / ticks
        x = left + int(round(plot_w * i / ticks))
        draw.line([(x, plot_top - 6), (x, plot_bottom)], fill=grid, width=1)
        caption = "%d" % int(round(value)) if abs(value - round(value)) < 0.05 else "%.1f" % value
        tw = draw.textlength(caption, font=tick_font)
        draw.text((x - tw / 2, plot_bottom + 8), caption, font=tick_font, fill=mute)
    axis = "reward"
    aw = draw.textlength(axis, font=tick_font)
    draw.text((left + (plot_w - aw) / 2, plot_bottom + 26), axis, font=tick_font, fill=mute)
    for i, (eff, tried, label) in enumerate(rows):
        y = top + i * (bar_h + gap)
        span = 0 if limit <= 0 else max(0.0, float(eff)) / limit * plot_w
        if span > 0:
            color = _BAR_COLORS[min(i, len(_BAR_COLORS) - 1)]
            draw.rectangle([left, y, left + span, y + bar_h], fill=color)
        text = _fit_label(draw, "%s   tried %d" % (label, int(tried)), label_font, left - 28)
        tw = draw.textlength(text, font=label_font)
        draw.text((left - 16 - tw, y + (bar_h - 16) / 2), text, font=label_font, fill=ink)
    return _png(image)


def _png(image):
    buf = io.BytesIO()
    image.save(buf, format="PNG")
    return buf.getvalue()


def build_status(live, note, pending, running, kill_armed, builds=None, show_builds=True):
    """The words on the Discord panel. No Discord objects, so it can be checked on its own."""
    live = live or {}
    eps = live.get("epsilon")
    now = "—" if eps is None else "%d%%" % int(round(float(eps) * 100))
    explore = "Now %s" % now
    if pending is not None:
        explore += ". Pending %d%% (press Apply)" % int(pending)
    rnd = live.get("round")
    last = live.get("max_round")
    if rnd is None:
        round_text = "—"
    elif last:
        round_text = "%s / %s" % (rnd, last)
    else:
        round_text = str(rnd)
    money = live.get("money")
    money_text = "—" if money is None else "$%s" % format(int(money), ",")
    episodes = int(live.get("episode") or 0)
    wins = int(live.get("wins") or 0)
    losses = max(0, episodes - wins)
    did = (live.get("did") or "").strip() or "Waiting for a decision."
    reason = (live.get("reason") or "").strip()
    if reason:
        did = "%s — %s" % (reason, did)
    wants = []
    for i, item in enumerate(live.get("want") or [], 1):
        if not isinstance(item, dict):
            continue
        wants.append("%d. %s   %s" % (i, item.get("desc") or "?", item.get("q", "")))
    from btd6ai.notewindow import split_note
    head, body, _colour = split_note(note or "")
    saving = head if not body else head + "\n" + body
    if running:
        title = live.get("label") or "Training"
        phase = live.get("phase") or "in game"
        title = "%s — %s" % (title, phase)
    else:
        title = "Trainer is not running"
    fields = [
        ("Exploration", explore, True),
        ("Round", round_text, True),
        ("Lives", "—" if live.get("lives") is None else str(live.get("lives")), True),
        ("Money", money_text, True),
        ("Best round", "—" if live.get("best") is None else str(live.get("best")), True),
        ("Wins", str(wins), True),
        ("Losses", str(losses), True),
        ("In this round", live.get("threats") or "—", False),
        ("What it just did", did, False),
        ("What the network wants", "\n".join(wants) or "—", False),
    ]
    if show_builds:
        fields.append(("Learned summary", builds or "—", False))
    fields.append(("Saving up for", saving or "—", False))
    footer = ""
    if kill_armed:
        footer = "Press Kill again within %d seconds to shut the trainer down." % KILL_WINDOW
    elif not running:
        footer = "Open the trainer window, then press Start."
    return {"title": title, "fields": fields, "footer": footer, "running": bool(running)}


def _clip(text, limit):
    text = str(text or "").strip() or "—"
    if len(text) <= limit:
        return text
    return text[: limit - 1] + "…"


def _config_user_ids(data):
    """Every id allowed to press buttons. A single user_id still counts."""
    raw = data.get("user_ids")
    if raw is None:
        raw = data.get("user_id")
    if isinstance(raw, (str, int)):
        raw = [raw]
    if not isinstance(raw, list):
        return []
    found = []
    for item in raw:
        text = str(item).strip()
        if text:
            found.append(text)
    return found


def load_config():
    if not os.path.isfile(CONFIG_PATH):
        with open(CONFIG_PATH, "w", encoding="utf-8") as fh:
            json.dump(_EMPTY_CONFIG, fh, indent=2)
            fh.write("\n")
    try:
        with open(CONFIG_PATH, encoding="utf-8") as fh:
            data = json.load(fh)
    except (OSError, ValueError) as exc:
        raise SystemExit("Could not read discord_bot.json: %s" % exc)
    if not isinstance(data, dict):
        raise SystemExit("discord_bot.json needs to be a JSON object.")
    token = str(data.get("token") or "").strip()
    channel = str(data.get("channel_id") or "").strip()
    users = _config_user_ids(data)
    missing = []
    if not token:
        missing.append("token")
    if not channel.isdigit():
        missing.append("channel_id")
    if not users:
        missing.append("user_ids")
    bad = [item for item in users if not item.isdigit()]
    if missing or bad:
        raise SystemExit(
            "Fill in discord_bot.json (%s), then run this again.\n"
            "token: Discord Developer Portal → your application → Bot → Reset Token, and paste it here.\n"
            "channel_id: Discord → Settings → Advanced → Developer Mode, then right-click the channel → Copy Channel ID.\n"
            "user_ids: a list of Discord user ids, each copied with right-click → Copy User ID.\n"
            "Anyone whose id is in that list can press the buttons. Do not send the token to anyone."
            % ", ".join(missing + (["user_ids (digits only)"] if bad else []))
        )
    chat = _optional_channel(data, "chat_channel_id", "chat_channel_id")
    builds = _optional_channel(data, "builds_channel_id", "builds_channel_id")
    return {
        "token": token,
        "channel_id": int(channel),
        "user_ids": {int(item) for item in users},
        "chat_channel_id": chat,
        "builds_channel_id": builds,
    }


def _optional_channel(data, key, label):
    """A channel id, or 0 when the slot is blank. Anything else is a bad config."""
    raw = str((data or {}).get(key) or "").strip()
    if not raw:
        return 0
    if not raw.isdigit():
        raise SystemExit(
            "%s in discord_bot.json needs to be digits, or left blank.\n"
            "Turn on Developer Mode, right-click the channel, and choose Copy Channel ID.\n"
            "Leave it blank to skip that channel." % label
        )
    return int(raw)


def should_chat(chat_channel_id, channel_id, parent_id, author_is_bot, author_id, me_id, plain):
    """True only for a normal message from a person in the chat channel."""
    if not chat_channel_id:
        return False
    here = int(channel_id)
    parent = int(parent_id or 0)
    wanted = int(chat_channel_id)
    if here != wanted and parent != wanted:
        return False
    if author_is_bot:
        return False
    if me_id and int(author_id) == int(me_id):
        return False
    return bool(plain)


def _run_name(live):
    run = str((live or {}).get("run") or "")
    if not run or os.path.basename(run) != run or run.startswith("."):
        return ""
    return run


def _knowledge_path(run):
    return os.path.join(RUNS, run, "knowledge.json") if run else ""


def _has_chart_rows(data):
    data = data or {}
    return bool(_build_rows(data.get("build_eff"), "build") or _build_rows(data.get("path_eff"), "path"))


def _run_knowledge(live):
    """The notebook of the run that is playing. A missing file is an empty notebook."""
    path = _knowledge_path(_run_name(live))
    if not path or not os.path.isfile(path):
        return {}
    return _read_json(path) or {}


def _chart_knowledge(live):
    """(notebook, note). The live run when it has scores, otherwise the newest saved notebook."""
    run = _run_name(live)
    primary = _run_knowledge(live)
    if _has_chart_rows(primary):
        return primary, ""
    best_path, best_m = "", -1.0
    try:
        names = os.listdir(RUNS)
    except OSError:
        names = []
    for name in names:
        if name.startswith("_") or name == run:
            continue
        path = os.path.join(RUNS, name, "knowledge.json")
        if not os.path.isfile(path):
            continue
        try:
            mtime = os.path.getmtime(path)
        except OSError:
            continue
        if mtime > best_m:
            best_m, best_path = mtime, path
    if not best_path:
        return primary, ""
    saved = _read_json(best_path) or {}
    if not _has_chart_rows(saved):
        return primary, ""
    folder = os.path.basename(os.path.dirname(best_path)).replace("__", " ").replace("_", " ")
    return saved, "This session has no finished games yet. Showing the last saved notebook (%s)." % folder


def _model_path(live):
    run = _run_name(live)
    return os.path.join(RUNS, run, "model.npz") if run else ""


def _model_mtime(live):
    path = _model_path(live)
    if not path:
        return 0.0
    try:
        return os.path.getmtime(path)
    except OSError:
        return 0.0


def _finished_report(live):
    from btd6ai.rewardlog import last_pops_report
    run = _run_name(live)
    if not run:
        return ""
    return last_pops_report(os.path.join(RUNS, run, "train.log"))


def _net_update_n():
    stamp = _read_json(NET_UPDATE_PATH) or {}
    try:
        return int(stamp.get("n") or 0)
    except (TypeError, ValueError):
        return 0


def _chart_stamp(live):
    """Redraw when a game ends or the saved weights change. A live update also redraws about twice a minute."""
    paths = []
    run = _run_name(live)
    if run:
        paths.append(_knowledge_path(run))
    try:
        names = os.listdir(RUNS)
    except OSError:
        names = []
    for name in names:
        if name.startswith("_"):
            continue
        path = os.path.join(RUNS, name, "knowledge.json")
        if os.path.isfile(path):
            paths.append(path)
    mtimes = []
    for path in paths:
        try:
            mtimes.append(os.path.getmtime(path))
        except OSError:
            continue
    newest = max(mtimes) if mtimes else 0
    # The bucket lets the bar picture move while a game is being played, without a new
    # upload on every learning step. A finished game or a saved model changes the stamp at once.
    return (_finished_report(live), round(_model_mtime(live), 3), round(newest, 3), int(time.time() // 30))


def reward_view(live):
    """(text, report, stamp). The stamp changes when a game ends, the weights are saved, or the reward file changes."""
    from btd6ai.rewardlog import last_game_text, with_weight_note
    run = _run_name(live)
    log_path = os.path.join(RUNS, run, "train.log") if run else ""
    report = _finished_report(live)
    knowledge = _run_knowledge(live) if run else {}
    filed = _read_json(REWARD_PATH) or {}
    filed_text = str(filed.get("text") or "")
    if "Total" in filed_text or filed_text.startswith("Last game"):
        text = filed_text
    else:
        text = last_game_text(log_path, knowledge)
    text = with_weight_note(text, _model_path(live))
    try:
        file_seq = int((_read_json(REWARD_PATH) or {}).get("seq") or 0)
    except (TypeError, ValueError):
        file_seq = 0
    return text, report, (report, round(_model_mtime(live), 3), file_seq)


def _read_json(path):
    try:
        with open(path, encoding="utf-8") as fh:
            data = json.load(fh)
    except (OSError, ValueError):
        return None
    return data if isinstance(data, dict) else None


def _note_text():
    try:
        with open(NOTE_PATH, encoding="utf-8", errors="replace") as fh:
            return fh.read()
    except OSError:
        return ""


def _ui_open():
    try:
        age = time.time() - os.path.getmtime(os.path.join(RUNS, "_ui", "heartbeat"))
    except OSError:
        return False
    return age < 3


def _process_alive(pid):
    """True while that process is still running. A closed trainer window is not."""
    pid = int(pid or 0)
    if pid <= 0:
        return False
    if os.name != "nt":
        try:
            os.kill(pid, 0)
        except OSError:
            return False
        return True
    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel.OpenProcess.argtypes = [ctypes.c_uint32, ctypes.c_int, ctypes.c_uint32]
    kernel.OpenProcess.restype = ctypes.c_void_p
    kernel.GetExitCodeProcess.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_ulong)]
    kernel.GetExitCodeProcess.restype = ctypes.c_int
    kernel.CloseHandle.argtypes = [ctypes.c_void_p]
    kernel.CloseHandle.restype = ctypes.c_int
    handle = kernel.OpenProcess(0x1000, False, pid)  # PROCESS_QUERY_LIMITED_INFORMATION
    if not handle:
        return False
    code = ctypes.c_ulong()
    ok = kernel.GetExitCodeProcess(handle, ctypes.byref(code))
    kernel.CloseHandle(handle)
    return bool(ok) and int(code.value) == 259  # STILL_ACTIVE


def _ui_gone():
    """Why the bot should stop, or '' while the trainer window that started it is still up."""
    parent = str(os.environ.get("BTD6_UI_PID") or "")
    if parent.isdigit():
        return "" if _process_alive(int(parent)) else "The trainer window closed."
    try:
        age = time.time() - os.path.getmtime(os.path.join(RUNS, "_ui", "heartbeat"))
    except OSError:
        age = 1e9
    if age > 8:
        return "The trainer window is not running."
    return ""


def _watch_ui():
    """Leave on our own once the window that started us is gone."""
    time.sleep(1.0)
    while True:
        why = _ui_gone()
        if why:
            print(why + " Stopping the Discord bot.")
            os._exit(0)
        time.sleep(1.0)


def _require_ui():
    if os.environ.get("BTD6_FROM_UI") != "1":
        raise SystemExit(
            "The Discord bot only starts from the trainer window. Open that window and press Turn on."
        )


def _running():
    from btd6ai import livefeed
    age = livefeed.presence_age(RUNS)
    return age is not None and age < 3


def _apply_explore(percent):
    """Set the hold rate to this percent and start the hold again, so it takes effect now."""
    from btd6ai import brains, livefeed
    live = _read_json(os.path.join(RUNS, "_ui", "live.json")) or {}
    saved = brains.read_settings(RUNS)
    start = max(0.0, min(1.0, float(percent) / 100.0))
    hold = saved.get("eps_hold_episodes", live.get("eps_hold", 120))
    decay = saved.get("eps_decay_episodes", live.get("eps_decay", 800))
    floor = saved.get("eps_end", live.get("eps_end", 0.22))
    try:
        hold = max(0, int(hold))
        decay = max(1, int(decay))
        floor = float(floor)
    except (TypeError, ValueError):
        hold, decay, floor = 120, 800, 0.22
    lowered = False
    if floor > start:
        floor = start
        lowered = True
    if floor < 0:
        floor = 0.0
    cmd = {
        "op": "explore",
        "eps_hold_episodes": hold,
        "eps_decay_episodes": decay,
        "eps_start": round(start, 4),
        "eps_end": round(floor, 4),
    }
    brains.write_settings(RUNS, cmd)
    livefeed.send_command(RUNS, cmd)
    livefeed.send_command(RUNS, {"op": "restart_explore"})
    return int(round(start * 100)), lowered, int(round(floor * 100))


def main():
    cfg = load_config()
    import discord

    class Panel(discord.ui.View):
        def __init__(self, app):
            super().__init__(timeout=None)
            self.app = app

        async def _owner(self, interaction):
            if interaction.user.id in cfg["user_ids"]:
                return True
            await interaction.response.send_message("Only the owner can use these buttons.", ephemeral=True)
            return False

        @discord.ui.button(label="Start", style=discord.ButtonStyle.success, custom_id="btd6:start", row=0)
        async def start_btn(self, interaction, button):
            if not await self._owner(interaction):
                return
            await self.app.press_start(interaction)

        @discord.ui.button(label="Stop", style=discord.ButtonStyle.secondary, custom_id="btd6:stop", row=0)
        async def stop_btn(self, interaction, button):
            if not await self._owner(interaction):
                return
            await self.app.press_stop(interaction)

        @discord.ui.button(label="Skip action", style=discord.ButtonStyle.primary, custom_id="btd6:skip", row=0)
        async def skip_btn(self, interaction, button):
            if not await self._owner(interaction):
                return
            await self.app.press_skip(interaction)

        @discord.ui.button(label="−10%", style=discord.ButtonStyle.secondary, custom_id="btd6:eps-10", row=1)
        async def down10(self, interaction, button):
            if not await self._owner(interaction):
                return
            await self.app.nudge(interaction, -10)

        @discord.ui.button(label="−5%", style=discord.ButtonStyle.secondary, custom_id="btd6:eps-5", row=1)
        async def down5(self, interaction, button):
            if not await self._owner(interaction):
                return
            await self.app.nudge(interaction, -5)

        @discord.ui.button(label="+5%", style=discord.ButtonStyle.secondary, custom_id="btd6:eps+5", row=1)
        async def up5(self, interaction, button):
            if not await self._owner(interaction):
                return
            await self.app.nudge(interaction, 5)

        @discord.ui.button(label="+10%", style=discord.ButtonStyle.secondary, custom_id="btd6:eps+10", row=1)
        async def up10(self, interaction, button):
            if not await self._owner(interaction):
                return
            await self.app.nudge(interaction, 10)

        @discord.ui.button(label="Apply exploration", style=discord.ButtonStyle.primary, custom_id="btd6:apply", row=2)
        async def apply_btn(self, interaction, button):
            if not await self._owner(interaction):
                return
            await self.app.press_apply(interaction)

        @discord.ui.button(label="Kill switch", style=discord.ButtonStyle.danger, custom_id="btd6:kill", row=2)
        async def kill_btn(self, interaction, button):
            if not await self._owner(interaction):
                return
            await self.app.press_kill(interaction)

    class App(discord.Client):
        def __init__(self):
            super().__init__(intents=discord.Intents.default())
            self.pending = None
            self.kill_until = 0.0
            self.kill_armed_at = 0.0
            self.view = None
            self.lock = asyncio.Lock()
            self.panel_message = None
            self.builds_message = None
            self.reward_message = None
            self._builds_seq = None
            self._reward_seq = None
            self._zone_bytes = None
            self._map_attachment = None
            self._refreshing = False
            self.chat_lock = asyncio.Lock()

        async def setup_hook(self):
            self.add_view(Panel(self))

        async def on_ready(self):
            parts = ["Logged in as %s. Panel channel %s." % (self.user, cfg["channel_id"])]
            if cfg.get("chat_channel_id"):
                parts.append("Chat channel %s." % cfg["chat_channel_id"])
            if cfg.get("builds_channel_id"):
                parts.append("Builds chart channel %s." % cfg["builds_channel_id"])
            print(" ".join(parts))
            if not self._refreshing:
                self._refreshing = True
                asyncio.create_task(self._refresh_loop())

        def _view(self):
            if self.view is None:
                self.view = Panel(self)
            return self.view

        async def _channel(self):
            channel = self.get_channel(cfg["channel_id"])
            if channel is None:
                channel = await self.fetch_channel(cfg["channel_id"])
            return channel

        async def _ensure_message(self):
            if self.panel_message is not None:
                return self.panel_message
            channel = await self._channel()
            message_id = ""
            try:
                with open(PANEL_ID_PATH, encoding="utf-8") as fh:
                    message_id = fh.read().strip()
            except OSError:
                message_id = ""
            if message_id.isdigit():
                try:
                    self.panel_message = await channel.fetch_message(int(message_id))
                    return self.panel_message
                except discord.NotFound:
                    self.panel_message = None
            self.panel_message = await channel.send("Starting the trainer panel…", view=self._view())
            os.makedirs(os.path.dirname(PANEL_ID_PATH), exist_ok=True)
            with open(PANEL_ID_PATH, "w", encoding="utf-8") as fh:
                fh.write(str(self.panel_message.id))
            return self.panel_message

        async def refresh(self):
            async with self.lock:
                status, game, zone = await asyncio.to_thread(self._gather)
                keep_map = self._map_attachment if zone is self._zone_bytes and self._map_attachment is not None else None
                if keep_map is None:
                    self._zone_bytes = zone
                embeds, files = self._embeds(status, game, zone, keep_map)
                try:
                    message = await self._ensure_message()
                    edited = await message.edit(content=None, embeds=embeds, attachments=files, view=self._view())
                except discord.NotFound:
                    self.panel_message = None
                    self._map_attachment = None
                    self._zone_bytes = zone
                    embeds, files = self._embeds(status, game, zone, None)
                    message = await self._ensure_message()
                    edited = await message.edit(content=None, embeds=embeds, attachments=files, view=self._view())
                self.panel_message = edited
                self._map_attachment = None
                for item in edited.attachments:
                    if item.filename == "map.jpg":
                        self._map_attachment = item
                        break
                if self._map_attachment is None:
                    self._zone_bytes = None

        def _gather(self):
            from btd6ai.rewardlog import learned_summary
            from btd6ai.shots import game_jpeg, zone_jpeg
            live = _read_json(os.path.join(RUNS, "_ui", "live.json")) or {}
            charting = bool(cfg.get("builds_channel_id"))
            status = build_status(
                live, _note_text(), self.pending, _running(), time.time() < self.kill_until,
                None if charting else learned_summary(_run_knowledge(live)),
                show_builds=not charting)
            # max_age stays under the refresh gap, so each send is a new picture. Bytes only: nothing is written to disk.
            return status, game_jpeg(max_age=1.0), zone_jpeg(RUNS)

        def _embeds(self, status, game, zone, keep_map=None):
            color = 0x6FDC6F if status["running"] else 0x93A0B5
            if time.time() < self.kill_until:
                color = 0xE57373
            info = discord.Embed(title=_clip(status["title"], 250), colour=color)
            for name, value, inline in status["fields"]:
                info.add_field(name=_clip(name, 250), value=_clip(value, 1000), inline=inline)
            if status["footer"]:
                info.set_footer(text=_clip(status["footer"], 200))
            files = []
            if game:
                files.append(discord.File(io.BytesIO(game), filename="game.jpg"))
                info.set_image(url="attachment://game.jpg")
            sweep = discord.Embed(title="Map sweep", colour=color)
            if zone:
                if keep_map is not None:
                    files.append(keep_map)
                else:
                    files.append(discord.File(io.BytesIO(zone), filename="map.jpg"))
                sweep.set_image(url="attachment://map.jpg")
            else:
                sweep.description = "No map picture yet. Sweep the map from the Map tab."
            return [info, sweep], files

        async def _builds_channel(self):
            channel = self.get_channel(cfg["builds_channel_id"])
            if channel is None:
                channel = await self.fetch_channel(cfg["builds_channel_id"])
            return channel

        async def _ensure_builds_message(self):
            if self.builds_message is not None:
                return self.builds_message
            channel = await self._builds_channel()
            message_id = ""
            try:
                with open(BUILDS_ID_PATH, encoding="utf-8") as fh:
                    message_id = fh.read().strip()
            except OSError:
                message_id = ""
            if message_id.isdigit():
                try:
                    self.builds_message = await channel.fetch_message(int(message_id))
                    return self.builds_message
                except discord.NotFound:
                    self.builds_message = None
            self.builds_message = await channel.send("What the network has learned")
            os.makedirs(os.path.dirname(BUILDS_ID_PATH), exist_ok=True)
            with open(BUILDS_ID_PATH, "w", encoding="utf-8") as fh:
                fh.write(str(self.builds_message.id))
            return self.builds_message

        async def refresh_builds(self):
            """Replace the learned-summary message when a game ends or the saved weights change."""
            if not cfg.get("builds_channel_id"):
                return
            live = _read_json(os.path.join(RUNS, "_ui", "live.json")) or {}
            stamp = await asyncio.to_thread(_chart_stamp, live)
            if self._builds_seq == stamp and self.builds_message is not None:
                return
            knowledge, extra = await asyncio.to_thread(_chart_knowledge, live)
            from btd6ai.rewardlog import learned_summary
            text = learned_summary(knowledge)
            if extra:
                text = extra + "\n" + text
            embed = discord.Embed(title="What the network has learned", colour=0x6F8CFF)
            embed.description = text[:4000]
            update_n = _net_update_n()
            if update_n:
                embed.set_footer(text="Network update %d" % update_n)
            try:
                message = await self._ensure_builds_message()
                edited = await message.edit(content=None, embeds=[embed], attachments=[])
            except discord.NotFound:
                self.builds_message = None
                message = await self._ensure_builds_message()
                edited = await message.edit(content=None, embeds=[embed], attachments=[])
            self.builds_message = edited
            self._builds_seq = stamp

        async def _load_reward_messages(self):
            """Every message that belongs to the reward update, in order."""
            channel = await self._builds_channel()
            ids = []
            try:
                with open(REWARD_ID_PATH, encoding="utf-8") as fh:
                    ids = [line.strip() for line in fh.read().splitlines() if line.strip().isdigit()]
            except OSError:
                ids = []
            found = []
            for message_id in ids:
                try:
                    found.append(await channel.fetch_message(int(message_id)))
                except discord.NotFound:
                    continue
            return found

        def _save_reward_ids(self, messages):
            os.makedirs(os.path.dirname(REWARD_ID_PATH), exist_ok=True)
            with open(REWARD_ID_PATH, "w", encoding="utf-8") as fh:
                fh.write("\n".join(str(message.id) for message in messages))

        async def refresh_rewards(self):
            """Replace every reward message when a game ends or the saved weights change.

            A long update continues in the next message. Messages left over from a
            shorter update are deleted, so the channel only shows this update.
            """
            if not cfg.get("builds_channel_id"):
                return
            live = await asyncio.to_thread(_read_json, os.path.join(RUNS, "_ui", "live.json")) or {}
            text, _report, stamp = await asyncio.to_thread(reward_view, live)
            if self._reward_seq == stamp and self.reward_message is not None:
                return
            from btd6ai.rewardlog import split_reward_pages
            pages = split_reward_pages(text, 1900)
            channel = await self._builds_channel()
            existing = await self._load_reward_messages()
            kept = []
            for index, page in enumerate(pages):
                if index < len(existing):
                    try:
                        edited = await existing[index].edit(content=page, embeds=[], attachments=[])
                    except discord.NotFound:
                        edited = await channel.send(page)
                else:
                    edited = await channel.send(page)
                kept.append(edited)
            for extra in existing[len(pages):]:
                try:
                    await extra.delete()
                except discord.HTTPException:
                    pass
            self._save_reward_ids(kept)
            self.reward_message = kept[0] if kept else None
            self._reward_seq = stamp

        async def _step(self, fn, label):
            try:
                await fn()
            except discord.RateLimited as exc:
                print("%s: Discord asked for a %.0fs pause" % (label, exc.retry_after))
                await asyncio.sleep(exc.retry_after)
            except Exception as exc:
                print("%s: %s" % (label, exc))

        async def _refresh_loop(self):
            await self.wait_until_ready()
            while not self.is_closed():
                # The score message goes first, so a summary pause cannot skip a finished game.
                await self._step(self.refresh_rewards, "reward update")
                await self._step(self.refresh_builds, "learned summary")
                await self._step(self.refresh, "panel refresh")
                await asyncio.sleep(REFRESH_SECONDS)

        async def on_message(self, message):
            # The chat channel only answers a person. The panel channel is left alone.
            parent = getattr(message.channel, "parent_id", None)
            me = self.user.id if self.user is not None else 0
            plain = message.type in (discord.MessageType.default, discord.MessageType.reply)
            if message.webhook_id or not should_chat(
                    cfg.get("chat_channel_id"), message.channel.id, parent,
                    message.author.bot, message.author.id, me, plain):
                return
            line = random.choice(LINES)
            async with self.chat_lock:
                try:
                    await message.channel.send(line)
                except discord.RateLimited as exc:
                    await asyncio.sleep(float(exc.retry_after))
                    try:
                        await message.channel.send(line)
                    except Exception as exc2:
                        print("chat: %s" % exc2)
                except Exception as exc:
                    print("chat: %s" % exc)

        async def nudge(self, interaction, delta):
            live = _read_json(os.path.join(RUNS, "_ui", "live.json")) or {}
            base = self.pending
            if base is None:
                eps = live.get("epsilon")
                base = 90 if eps is None else int(round(float(eps) * 100))
            self.pending = max(0, min(100, int(base) + int(delta)))
            await interaction.response.send_message(
                "Exploration pending: %d%%. Press Apply exploration to use it." % self.pending,
                ephemeral=True)
            await self.refresh()

        async def press_apply(self, interaction):
            if self.pending is None:
                await interaction.response.send_message(
                    "Change the percent with the − and + buttons first.", ephemeral=True)
                return
            start, lowered, floor = await asyncio.to_thread(_apply_explore, self.pending)
            self.pending = None
            text = "Exploration set to %d%%." % start
            if lowered:
                text += " The floor was brought down to %d%% so it is not above that." % floor
            if _running():
                text += " It holds at that rate from now."
            else:
                text += " The trainer is not running, so this applies when it next starts."
            await interaction.response.send_message(text, ephemeral=True)
            await self.refresh()

        async def press_start(self, interaction):
            if not _ui_open():
                await interaction.response.send_message(
                    "The trainer window is not open. Start it with python ui.py, then press Start again.",
                    ephemeral=True)
                return
            if _running():
                await interaction.response.send_message("Training is already running.", ephemeral=True)
                return
            from btd6ai import livefeed
            livefeed.send_remote(RUNS, {"op": "start"})
            await interaction.response.send_message("Starting training.", ephemeral=True)

        async def press_stop(self, interaction):
            from btd6ai import livefeed
            livefeed.send_command(RUNS, {"op": "stop"})
            if _ui_open():
                livefeed.send_remote(RUNS, {"op": "stop"})
            await interaction.response.send_message(
                "Stopping after the current action.", ephemeral=True)

        async def press_skip(self, interaction):
            """Give up the build action the trainer is stuck on; the next action is START ROUND."""
            if not _running():
                await interaction.response.send_message(
                    "The trainer is not running, so there is no action to skip.", ephemeral=True)
                return
            from btd6ai import failsafe
            await interaction.response.defer(ephemeral=True, thinking=True)
            asked = failsafe.request_skip(RUNS)
            answer = None
            for _ in range(14):
                await asyncio.sleep(0.5)
                answer = failsafe.read_skip_result(RUNS, asked)
                if answer:
                    break
            if answer and answer.get("status") == "skipped":
                text = "Skipped: %s. The next action is START ROUND." % (answer.get("label") or "the current action")
            elif answer:
                text = ("Nothing to skip. It is not in the middle of a buy or upgrade "
                        "(it is playing a round, or between games).")
            else:
                text = ("No answer from the trainer. Restart the trainer so it has the skip feature, "
                        "or it is stuck somewhere Python cannot interrupt (Stop still works).")
            await interaction.followup.send(text, ephemeral=True)

        async def press_kill(self, interaction):
            now = time.time()
            if now >= self.kill_until or now - self.kill_armed_at < 1.5:
                self.kill_until = now + KILL_WINDOW
                self.kill_armed_at = now
                await interaction.response.send_message(
                    "Press Kill switch again within %d seconds to close the trainer." % KILL_WINDOW,
                    ephemeral=True)
                await self.refresh()
                return
            self.kill_until = 0.0
            from btd6ai import livefeed
            livefeed.send_command(RUNS, {"op": "stop"})
            if _ui_open():
                livefeed.send_remote(RUNS, {"op": "kill"})
                text = "Shutting the trainer down."
            else:
                text = "The trainer window is not open. Training was asked to stop."
            await interaction.response.send_message(text + " The Discord bot is stopping too.", ephemeral=True)
            try:
                await self.refresh()
            except Exception:
                pass
            await asyncio.sleep(1.0)
            os._exit(0)

    app = App()
    try:
        app.run(cfg["token"], log_handler=None)
    except discord.LoginFailure:
        raise SystemExit(
            "Discord refused the token in discord_bot.json. "
            "In the Developer Portal, open Bot → Reset Token, and paste the new one into that file."
        )


if __name__ == "__main__":
    if ROOT not in sys.path:
        sys.path.insert(0, ROOT)
    _require_ui()
    threading.Thread(target=_watch_ui, name="btd6-discord-ui", daemon=True).start()
    main()

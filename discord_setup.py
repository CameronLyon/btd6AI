#!/usr/bin/env python
"""Fill in discord_bot.json for the Discord bot (Robbert).

Run it with 00_btd6_discord_setup.bat. The token is typed with the letters hidden, it goes only into
discord_bot.json on this PC, and each answer is checked with Discord before anything is saved.
"""
import getpass
import json
import os
import sys
import urllib.error
import urllib.request

ROOT = os.path.dirname(os.path.abspath(__file__))
PATH = os.path.join(ROOT, "discord_bot.json")
API = "https://discord.com/api/v10"
BOT_NAME = "Robbert"
SERVER_NAME = "AI Chat bots"
AGENT = "DiscordBot (https://github.com/Rapptz/discord.py, 2.3)"


def api(token, path):
    """(status, json) for one GET. status 0 means Discord could not be reached."""
    req = urllib.request.Request(API + path, headers={"Authorization": "Bot " + token, "User-Agent": AGENT})
    try:
        with urllib.request.urlopen(req, timeout=15) as reply:
            return reply.status, json.loads(reply.read().decode("utf-8") or "{}")
    except urllib.error.HTTPError as exc:
        try:
            body = json.loads(exc.read().decode("utf-8") or "{}")
        except ValueError:
            body = {}
        return exc.code, body
    except (urllib.error.URLError, OSError, ValueError) as exc:
        return 0, {"message": str(getattr(exc, "reason", exc))}


def _load():
    try:
        with open(PATH, encoding="utf-8") as fh:
            data = json.load(fh)
        return data if isinstance(data, dict) else {}
    except (OSError, ValueError):
        return {}


def ask_token(current):
    for _ in range(4):
        hint = " (Enter keeps the saved one)" if current else ""
        token = getpass.getpass("Bot token%s - typing is hidden: " % hint).strip()
        if not token and current:
            token = current
        if not token:
            print("  The token is empty.")
            continue
        status, who = api(token, "/users/@me")
        if status == 200:
            name = who.get("username") or "?"
            print("  Token works. The bot on Discord is called %s." % name)
            if name.lower() != BOT_NAME.lower():
                print("  It is not called %s yet. In the Developer Portal open the application, General Information,\n"
                      "  set Name to %s and save. Then reset the token if the name still shows the old one." % (BOT_NAME, BOT_NAME))
            return token
        if status == 401:
            print("  Discord says that token is wrong. Copy it again with Reset Token (Bot page).")
        elif status == 0:
            print("  Could not reach Discord: %s" % who.get("message"))
        else:
            print("  Discord answered %s: %s" % (status, who.get("message")))
    raise SystemExit("No working token. Nothing was saved.")


def _yes(text):
    return input(text).strip().lower() in ("y", "yes")


def ask_channel(token, label, current, required):
    """A channel id as digits, or '' for an optional one that is left blank."""
    while True:
        extra = " [%s]" % current if current else ""
        raw = input("%s%s: " % (label, extra)).strip()
        if not raw:
            raw = str(current or "")
        if not raw:
            if required:
                print("  This one is needed.")
                continue
            return ""
        if not raw.isdigit():
            print("  Digits only. Discord > Settings > Advanced > Developer Mode, then right-click the channel > Copy Channel ID.")
            continue
        status, chan = api(token, "/channels/%s" % raw)
        if status == 200:
            server = ""
            if chan.get("guild_id"):
                gs, guild = api(token, "/guilds/%s" % chan["guild_id"])
                server = guild.get("name", "") if gs == 200 else ""
            print("  OK: #%s%s" % (chan.get("name", "?"), (" in the server %s" % server) if server else ""))
            if server and SERVER_NAME.lower() not in server.lower():
                print("  Note: that server is not called %s." % SERVER_NAME)
            return raw
        if status in (403, 404):
            print("  %s cannot see that channel (Discord says %s). Invite it to the server first, and give it View Channel,\n"
                  "  Send Messages, Embed Links, Attach Files and Read Message History in that channel." % (BOT_NAME, status))
        elif status == 0:
            print("  Could not reach Discord: %s" % chan.get("message"))
        else:
            print("  Discord answered %s: %s" % (status, chan.get("message")))
        if _yes("  Use this id anyway? (y/N): "):
            return raw


def ask_users(current):
    while True:
        saved = ", ".join(str(item) for item in current) if current else ""
        raw = input("Your Discord user id (right-click your name > Copy User ID; commas for more than one)%s: "
                    % (" [%s]" % saved if saved else "")).strip()
        if not raw:
            raw = saved
        ids = [part.strip() for part in raw.replace(";", ",").split(",") if part.strip()]
        if ids and all(part.isdigit() for part in ids):
            return ids
        print("  Digits only, at least one.")


def main():
    print("Discord bot setup (%s). Nothing is saved until every answer is checked.\n" % BOT_NAME)
    old = _load()
    token = ask_token(str(old.get("token") or "").strip())
    panel = ask_channel(token, "Panel channel id (where the controls and live picture go)", old.get("channel_id"), True)
    users = ask_users(old.get("user_ids") if isinstance(old.get("user_ids"), list) else [])
    chat = ask_channel(token, "Chat channel id (optional, Enter to skip)", old.get("chat_channel_id"), False)
    builds = ask_channel(token, "Builds/score channel id (optional, Enter to skip)", old.get("builds_channel_id"), False)
    data = {"token": token, "channel_id": panel, "user_ids": users, "chat_channel_id": chat, "builds_channel_id": builds}
    tmp = PATH + ".tmp"
    with open(tmp, "w", encoding="utf-8") as fh:
        json.dump(data, fh, indent=2)
        fh.write("\n")
    os.replace(tmp, PATH)
    print("\nSaved discord_bot.json. Open the trainer window, Discord bot tab, and press Turn on.")


if __name__ == "__main__":
    try:
        main()
    except (KeyboardInterrupt, EOFError):
        print("\nStopped. Nothing was saved.")
        sys.exit(1)

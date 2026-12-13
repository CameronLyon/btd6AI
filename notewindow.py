"""The little always-on-top window that shows the saving-up note. Started by the bot as its own process:

    python -m btd6ai.notewindow <path to saving_for.txt>

It re-reads the file twice a second, so what the bot writes shows up at once (Windows Notepad does not reload a file that
changes underneath it). It parks itself in the top-right corner of a monitor that is not showing the game, stays above other
windows, and never takes the keyboard. Drag it anywhere; close it with the X.
"""
import os
import sys

TITLE = "BTD6 bot - saving up for"
COLOURS = {"SAVING": "#ffc247", "WANTS": "#8fb8ff", "BUYING": "#6fdc6f", "Not": "#aab2bd", "Game": "#aab2bd", "Bot": "#e57373"}


def split_note(text):
    """(headline, details, colour) for the note text. The first line is the headline, the rest sits under it."""
    lines = [ln.rstrip() for ln in text.replace("\r", "").split("\n")]
    while lines and not lines[0].strip():
        lines.pop(0)
    if not lines:
        return "(waiting for the bot)", "", COLOURS["Not"]
    head = lines[0]
    colour = COLOURS.get(head.split()[0].rstrip(":"), "#f2f2f2")
    return head, "\n".join(lines[1:]).strip("\n"), colour


def main(path):
    import tkinter as tk
    from btd6ai import winutil
    winutil.enable_dpi_awareness()
    root = tk.Tk()
    root.title(TITLE)
    bg = "#1d1f23"
    root.configure(bg=bg)
    w, h = 620, 210
    head = tk.Label(root, text="", justify="left", anchor="w", font=("Consolas", 20, "bold"), bg=bg, padx=16, pady=8)
    body = tk.Label(root, text="", justify="left", anchor="nw", font=("Consolas", 14), fg="#e8e8e8", bg=bg, padx=16,
                    wraplength=w - 40)
    head.pack(fill="x")
    body.pack(fill="both", expand=True)
    area = winutil.other_monitor_area()
    if area:
        left, top, right, _bottom = area
        root.geometry("%dx%d+%d+%d" % (w, h, max(left, right - w - 16), top + 16))
    else:
        root.geometry("%dx%d" % (w, h))
    root.attributes("-topmost", True)
    state = {"text": None}

    def poll():
        try:
            with open(path, encoding="utf-8", errors="replace") as fh:
                text = fh.read()
        except OSError:
            text = "Not started yet.\n   (waiting for the bot)"
        if text != state["text"]:
            state["text"] = text
            headline, details, colour = split_note(text)
            head.config(text=headline, fg=colour)
            body.config(text=details)
        root.after(500, poll)

    poll()
    root.mainloop()


if __name__ == "__main__":
    try:
        main(sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                                                                  "saving_for.txt"))
    except Exception as e:                                   # leave a trace where the bot's folder keeps its logs
        try:
            with open(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "notewindow_error.txt"),
                      "w", encoding="utf-8") as fh:
                fh.write("%r\n" % (e,))
        except Exception:
            pass
        raise

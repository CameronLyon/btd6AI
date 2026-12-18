"""Map-relative coordinates and the local alignment gate.

Clicks stay in this machine's pixels until the last moment. Telemetry is stored in
normalized map space: top-left (0, 0), bottom-right (1, 1).
"""


def map_uv(x, y, field):
    """u = (x - left) / width, v = (y - top) / height. Not rounded."""
    width = float(field["width"])
    height = float(field["height"])
    if width <= 0 or height <= 0:
        raise ValueError("the playfield width and height must be positive")
    u = (float(x) - float(field["left"])) / width
    v = (float(y) - float(field["top"])) / height
    return u, v


def click_px(u, v, field):
    """The screen point for a normalized coordinate. Still fractional."""
    x = float(field["left"]) + float(u) * float(field["width"])
    y = float(field["top"]) + float(v) * float(field["height"])
    return x, y


def click_rounded(u, v, field):
    """Round only at the click."""
    x, y = click_px(u, v, field)
    return int(round(x)), int(round(y))


def alignment_problems(expected_screen, actual_screen, expected_dpi, actual_dpi, focused):
    """Why input must stay suspended. `focused is False` means another window is in front.
    None means the check could not be made, which is not itself a failure.
    """
    problems = []
    if expected_screen and actual_screen and tuple(int(v) for v in expected_screen) != tuple(int(v) for v in actual_screen):
        problems.append("resolution")
    if expected_dpi is not None and actual_dpi is not None and abs(float(expected_dpi) - float(actual_dpi)) > 0.01:
        problems.append("dpi")
    if focused is False:
        problems.append("focus")
    return problems


def field_for_screen(screen, base_field, base_screen):
    """Scale a reference playfield onto another resolution. Used when the aspect changes.

    `base_field` and `base_screen` are the geometry's reference. The result is the
    playfield in the new screen's pixels. Normalized coordinates do not change.
    """
    bw, bh = float(base_screen[0]), float(base_screen[1])
    sw, sh = float(screen[0]), float(screen[1])
    if bw <= 0 or bh <= 0:
        raise ValueError("bad reference screen")
    return {
        "left": float(base_field["left"]) * sw / bw,
        "top": float(base_field["top"]) * sh / bh,
        "width": float(base_field["width"]) * sw / bw,
        "height": float(base_field["height"]) * sh / bh,
    }

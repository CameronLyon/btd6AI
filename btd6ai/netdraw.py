"""The algorithm-tab picture: a web of nodes, not a grid of squares.

The real network is input, two hidden layers of 128, then one value per action (often
hundreds). Drawing every node and every wire would be a solid block on a phone, so each
column is a fixed row of circles. A circle stands for one slice of that layer and fills
in as those nodes fire. A wire darkens when both ends are active, so the same diagram
changes from decision to decision as the network learns.
"""
import math

# How many circles a column shows. Past this, neurons are grouped into equal slices.
VISIBLE = 8


def columns(acts, chosen):
    """One entry per layer: name, real width, and the circles to draw.

    Each circle is ``{"act": 0..1, "holds": bool}``. ``holds`` is true for the single
    output circle whose slice contains the action that was taken.
    """
    acts = [list(a) for a in acts]
    n_layers = len(acts)
    out = []
    for i, values in enumerate(acts):
        n = len(values)
        if n_layers == 1:
            name = "network"
        elif i == 0:
            name = "input"
        elif i == n_layers - 1:
            name = "actions"
        else:
            name = "hidden"
        pick = None if i != n_layers - 1 else chosen
        out.append({"name": name, "n": n, "nodes": _slices(values, pick)})
    return out


def _slices(values, chosen):
    n = len(values)
    if n <= 0:
        return []
    k = min(VISIBLE, n)
    edges = [int(round(i * n / float(k))) for i in range(k + 1)]
    nodes = []
    for i in range(k):
        lo, hi = edges[i], max(edges[i] + 1, edges[i + 1])
        hi = min(hi, n)
        chunk = values[lo:hi]
        act = sum(chunk) / float(len(chunk) * 255.0) if chunk else 0.0
        holds = chosen is not None and 0 <= int(chosen) < n and lo <= int(chosen) < hi
        nodes.append({"act": max(0.0, min(1.0, act)), "holds": holds})
    return nodes


def scene(acts, chosen, width, height):
    """Layout the web for a canvas of this size.

    Coordinates are in pixels. Colors are ``#rrggbb``. Lines stop at the circle edges.
    """
    width = max(320, int(width))
    height = max(240, int(height))
    cols = columns(acts, chosen)
    n_layers = max(1, len(cols))
    margin_l, margin_r = 48, 72
    top, bottom = 78, height - 24
    span = max(1.0, bottom - top)
    xs = [margin_l + (i + 0.5) * (width - margin_l - margin_r) / n_layers for i in range(n_layers)]
    laid = []
    for i, col in enumerate(cols):
        nodes = col["nodes"]
        count = max(1, len(nodes))
        pitch = span / max(1, count - 1) if count > 1 else span
        radius = 12 if col["name"] == "input" else 26
        radius = min(radius, max(7, int(pitch * 0.38)))
        ys = [top + (span / 2.0 if count == 1 else j * span / (count - 1)) for j in range(count)]
        kind = col["name"]
        placed = []
        for j, node in enumerate(nodes):
            placed.append({"x": xs[i], "y": ys[j], "r": radius, "act": node["act"],
                           "holds": node["holds"], "kind": kind})
        laid.append({"name": col["name"], "n": col["n"], "x": xs[i], "nodes": placed, "r": radius})

    edges = []
    for i in range(len(laid) - 1):
        for a in laid[i]["nodes"]:
            for b in laid[i + 1]["nodes"]:
                live = math.sqrt(a["act"] * b["act"])
                tone = 0.22 + 0.78 * live
                gray = int(round(255 * (1.0 - tone)))
                x1, y1, x2, y2 = _rim(a["x"], a["y"], a["r"] + 1, b["x"], b["y"], b["r"] + 1)
                edges.append({"x1": x1, "y1": y1, "x2": x2, "y2": y2, "gray": gray,
                              "width": 2 if gray < 150 else 1})

    nodes = []
    arrows = []
    for col in laid:
        for node in col["nodes"]:
            if node["holds"]:
                fill, outline, width_px = "#e7b656", "#1a1a1a", 3
            else:
                level = int(round(255 * (1.0 - node["act"])))
                fill = "#%02x%02x%02x" % (level, level, level)
                outline, width_px = "#1a1a1a", 2
            nodes.append({"x": node["x"], "y": node["y"], "r": node["r"], "fill": fill,
                          "outline": outline, "width": width_px})
            if node["kind"] == "actions":
                color = "#e7b656" if node["holds"] else "#1a1a1a"
                tip = node["x"] + node["r"] + 22
                arrows.append({"pts": [(node["x"] + node["r"] + 4, node["y"] - 6),
                                       (tip, node["y"]),
                                       (node["x"] + node["r"] + 4, node["y"] + 6)],
                               "fill": color})

    labels = []
    for col in laid:
        labels.append({"x": col["x"], "y": 28, "text": "%s  %d" % (col["name"], col["n"]), "size": 15})
    return {"bg": "#f7f5f0", "edges": edges, "nodes": nodes, "arrows": arrows, "labels": labels}


def _rim(x1, y1, r1, x2, y2, r2):
    dx, dy = x2 - x1, y2 - y1
    dist = math.hypot(dx, dy) or 1.0
    ux, uy = dx / dist, dy / dist
    return (x1 + ux * r1, y1 + uy * r1, x2 - ux * r2, y2 - uy * r2)

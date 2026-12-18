"""The equipped hero is one tower the network can buy, named for that hero.

Silas and Quincy keep separate pop records because the tower's name is the hero.
Only one can be on the board. Heroes do not upgrade (they level from XP) and the
bot is not made to place them: it buys one when that buy looks worth it.
Prices are the wiki's Medium and Hard columns (version 58). Hard is what this
bot pays (cost multiplier 1.08). Easy and Impoppable follow from Medium.
"""
import numpy as np

# id, menu name, medium price, hard price, extra tower flags
HEROES = (
    {"id": "quincy", "label": "Quincy", "medium": 540, "hard": 585},
    {"id": "gwendolin", "label": "Gwendolin", "medium": 725, "hard": 785},
    {"id": "striker_jones", "label": "Striker Jones", "medium": 700, "hard": 755},
    {"id": "obyn", "label": "Obyn Greenfoot", "medium": 650, "hard": 700},
    {"id": "churchill", "label": "Captain Churchill", "medium": 2000, "hard": 2160},
    {"id": "benjamin", "label": "Benjamin", "medium": 1200, "hard": 1295,
     "flags": {"income": True, "no_pops": True, "no_target": True}},
    {"id": "ezili", "label": "Ezili", "medium": 550, "hard": 595},
    {"id": "pat_fusty", "label": "Pat Fusty", "medium": 800, "hard": 865},
    {"id": "adora", "label": "Adora", "medium": 1000, "hard": 1080},
    {"id": "brickell", "label": "Admiral Brickell", "medium": 900, "hard": 970,
     "flags": {"water": True}},
    {"id": "etienne", "label": "Etienne", "medium": 650, "hard": 700},
    {"id": "sauda", "label": "Sauda", "medium": 600, "hard": 650},
    {"id": "psi", "label": "Psi", "medium": 1000, "hard": 1080},
    {"id": "geraldo", "label": "Geraldo", "medium": 750, "hard": 810},
    {"id": "corvus", "label": "Corvus", "medium": 925, "hard": 1000},
    {"id": "rosalia", "label": "Rosalia", "medium": 875, "hard": 945},
    {"id": "silas", "label": "Silas", "medium": 850, "hard": 920,
     "flags": {"amphibious": True}},
    {"id": "dan_dmonke", "label": "Dan D'Monke", "medium": 650, "hard": 700},
)

_BY_ID = {h["id"]: h for h in HEROES}
_BY_LABEL = {h["label"].lower(): h for h in HEROES}
_IDS = set(_BY_ID)


def hero_by_id(name):
    return _BY_ID.get(str(name or "").strip().lower())


def hero_by_label(label):
    return _BY_LABEL.get(str(label or "").strip().lower())


def tower_spec(hero, enabled):
    """The tower dict appended to the tower list. `base_cost` is the Medium price;
    the live game reads the Hard price from the price table."""
    spec = {
        "name": hero["id"],
        "hotkey": "u",
        "base_cost": int(hero["medium"]),
        "hero": True,
        "once": True,
        "no_upgrade": True,
        "enabled": bool(enabled),
    }
    spec.update(hero.get("flags") or {})
    return spec


def apply_hero(cfg, settings=None):
    """Put the chosen hero on the tower list and turn the old forced placement off.

    Called at the start of training, before the network is built. The last choice
    in the control panel wins. With nothing saved, Silas is on.
    Turning the hero off keeps the tower in the list (so a saved network still
    fits) but every buy of it is masked.
    """
    settings = settings or {}
    hero = hero_by_id(settings.get("hero_name")) or hero_by_id("silas")
    enabled = settings.get("hero_enabled", True)
    if isinstance(enabled, str):
        enabled = enabled.strip().lower() not in ("0", "false", "no", "off")
    enabled = bool(enabled)
    spec = tower_spec(hero, enabled)
    cfg["towers"] = [t for t in (cfg.get("towers") or []) if not t.get("hero")]
    cfg["towers"].append(spec)
    allowed = cfg.get("allowed_towers")
    if isinstance(allowed, list):
        cfg["allowed_towers"] = [n for n in allowed if n not in _IDS] + [spec["name"]]
    # as_tower: the network buys him. The old rule that places him the moment he is
    # affordable stays off, including when the checkbox is on.
    cfg["hero"] = {
        "name": spec["name"],
        "hotkey": "u",
        "cost": int(hero["hard"]),
        "enabled": bool(enabled),
        "as_tower": True,
        "save_from_round": int((cfg.get("hero") or {}).get("save_from_round", 8)),
    }
    return spec


def tower_actions(model, t):
    """Every action that belongs to tower type t: the plain buy, the three upgrade
    paths, the targeting action, and one buy for each slot."""
    T = model.T
    cols = [1 + t, 1 + T + 3 * t, 1 + T + 3 * t + 1, 1 + T + 3 * t + 2]
    if model.n_target:
        cols.append(model.TARGET0 + t)
    if model.slot_pick and model.n_slots:
        lo = model.SLOT0 + t * model.n_slots
        cols.extend(range(lo, lo + model.n_slots))
    n = model.n_actions
    return [c for c in cols if 0 <= c < n]


def forget_tower(agent, model, t):
    """Zero one tower's outputs, and the optimizer's memory of them, so a newly
    equipped hero does not inherit the previous hero's scores."""
    if getattr(agent, "distributed", False):
        return
    cols = tower_actions(model, t)
    if not cols:
        return
    idx = np.asarray(cols, dtype=int)
    for net in (agent.net, agent.target):
        net.W[-1][:, idx] = 0
        net.b[-1][idx] = 0
    wi = len(agent.net.W) - 1
    bi = len(agent.net.params()) - 1
    for store in (agent.opt.m, agent.opt.v):
        if wi < len(store) and store[wi].ndim == 2:
            store[wi][:, idx] = 0
        if bi < len(store):
            store[bi][idx] = 0


def reconcile_trained_hero(agent, model, knowledge, log=None):
    """Remember which hero this brain has been scoring. A different hero clears
    that tower's outputs. The first game with this memory just writes the name down."""
    name = ""
    hero_t = None
    for t, spec in enumerate(model.towers_cfg):
        if spec.get("hero"):
            hero_t = t
            name = spec["name"]
            break
    if hero_t is None:
        return
    if getattr(agent, "distributed", False):
        if log is not None:
            log.info("Distributed mode leaves the server weights alone. A local hero change does not clear them.")
        return
    prev = getattr(knowledge, "hero_trained", "")
    prev = prev if isinstance(prev, str) else ""
    if prev and prev != name:
        forget_tower(agent, model, hero_t)
        if log is not None:
            log.info("Hero changed from %s to %s. That tower's learned scores were cleared.", prev, name)
    knowledge.hero_trained = name

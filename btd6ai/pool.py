"""The shared experience pool: what one bot lived through, the other one learns from too.

After each finished game this PC writes that game's transitions (what it saw, what it did, the points, what came next) as one
file in the shared folder: <shared>/pool/<fingerprint>/<machine>/<time>_<game>.npz. Between games it reads the files the OTHER
PCs wrote and adds them to its own replay buffer, which is what the network trains on. Each PC keeps its own network and its own
knowledge file; only experience is exchanged.

Experience is only mixed when it means the same thing on both sides, which is what the fingerprint is: the map and game mode,
the network's input and output sizes, the tower list, how the slots are numbered (the shared spot file), how a game is scored
(btd6ai/scoring.py and its values) and the learning-rate-independent settings the numbers depend on (gamma, n_step). Change the
reward and the fingerprint changes: new games go to a new folder and the old pile is simply not read any more.

Files are written under a temporary name and renamed when complete, so a half-synced file is never read; a file that cannot be read is
tried again next time.
"""
import hashlib
import json
import logging
import os
import time

import numpy as np

log = logging.getLogger("pool")

_KEEP_IMPORTED = 4000


def make_fingerprint(cfg, agent, slug, mode_id, canon_id=""):
    """(short code, the details it was made from)."""
    from . import scoring
    detail = {
        "map": slug, "mode": mode_id, "slots": canon_id,
        "obs_dim": int(agent.obs_dim), "n_actions": int(agent.n_actions),
        "towers": [t["name"] if isinstance(t, dict) else str(t) for t in (cfg.get("towers") or [])],
        "gamma": float(agent.cfg.get("gamma", 0.0)), "n_step": int(agent.cfg.get("n_step", 8)),
        "reward": scoring.fingerprint(),
    }
    text = json.dumps(detail, sort_keys=True).encode()
    return hashlib.sha1(text).hexdigest()[:12], detail


def canon_id_of(canon_path):
    """Identity of the shared spot file the slot numbers come from (empty when this PC does not use one)."""
    try:
        with open(canon_path, "rb") as fh:
            return hashlib.sha1(fh.read()).hexdigest()[:10]
    except OSError:
        return ""


def _atomic_json(path, data):
    tmp = path + ".part"
    with open(tmp, "w", encoding="utf-8") as fh:
        json.dump(data, fh)
    os.replace(tmp, path)


class Pool:
    def __init__(self, shared_dir, machine, fp, detail, state_path):
        self.root = os.path.join(os.path.abspath(shared_dir), "pool", fp)
        self.mine = os.path.join(self.root, _safe(machine))
        self.machine = _safe(machine)
        self.fp = fp
        self.detail = detail
        self.state_path = state_path
        self.done = self._load_state()

    # ------------------------------------------------------------------------------------------------ export
    def export_game(self, agent, meta=None):
        """Write the game that just finished (call after its points are final and the agent has flushed). Returns the
        file path, or None when there is nothing usable."""
        n = int(agent._ep_steps)
        cap = int(agent.replay.cap)
        if n < 3 or n > cap:
            return None
        agent.flush()
        idx = (int(agent._ep_i) + np.arange(n)) % cap
        rp = agent.replay
        os.makedirs(self.mine, exist_ok=True)
        info = dict(meta or {})
        info.update(machine=self.machine, ts=time.time(), steps=n, fp=self.fp)
        name = "%s_%06d" % (time.strftime("%Y%m%d_%H%M%S"), int(info.get("episode") or 0))
        final = os.path.join(self.mine, name + ".npz")
        tmp = os.path.join(self.mine, name + ".part")
        with open(tmp, "wb") as fh:
            np.savez_compressed(fh, s=rp.s[idx], a=rp.a[idx], r=rp.r[idx], s2=rp.s2[idx], d=rp.d[idx], g=rp.g[idx],
                                m2=np.packbits(rp.m2[idx], axis=1), n_actions=np.int32(rp.m2.shape[1]),
                                info=np.frombuffer(json.dumps(info).encode(), dtype=np.uint8))
        os.replace(tmp, final)
        try:
            if not os.path.exists(os.path.join(self.root, "fingerprint.json")):
                _atomic_json(os.path.join(self.root, "fingerprint.json"), self.detail)
        except OSError:
            pass
        self.done.add(self._key(self.machine, name + ".npz"))      # never read back what this PC wrote
        self._save_state()
        return final

    # ------------------------------------------------------------------------------------------------ import
    def pending(self):
        """Files other PCs wrote that this PC has not read, oldest first: [(key, path)]."""
        out = []
        try:
            machines = sorted(os.listdir(self.root))
        except OSError:
            return out
        for m in machines:
            if m == self.machine or m.startswith(".") or not os.path.isdir(os.path.join(self.root, m)):
                continue
            for f in sorted(os.listdir(os.path.join(self.root, m))):
                if f.endswith(".npz") and self._key(m, f) not in self.done:
                    out.append((self._key(m, f), os.path.join(self.root, m, f)))
        out.sort(key=lambda kp: kp[0].split("/", 1)[1])
        return out

    def import_new(self, agent, limit=None):
        """Add the other PCs' new games to this agent's replay buffer. Returns {"games", "transitions", "skipped"}."""
        limit = int(limit or agent.replay.cap)
        got = []
        skipped = 0
        for key, path in self.pending():
            try:
                with np.load(path) as z:
                    if int(z["n_actions"]) != agent.n_actions or z["s"].shape[1] != agent.obs_dim:
                        self.done.add(key)             # a different action space: never usable
                        skipped += 1
                        continue
                    m2 = np.unpackbits(z["m2"], axis=1, count=agent.n_actions).astype(bool)
                    block = (z["s"].astype(np.float32), z["a"].astype(np.int32), z["r"].astype(np.float32),
                             z["s2"].astype(np.float32), m2, z["d"].astype(np.float32), z["g"].astype(np.float32))
            except Exception as exc:                       # still being copied by the cloud, or damaged: try again next time
                log.info("pool file not readable yet (%s): %s", os.path.basename(path), exc)
                skipped += 1
                continue
            got.append((key, block))
        # only the newest `limit` transitions are worth keeping when there is more than the buffer holds
        total = sum(len(b[1]) for _, b in got)
        drop = max(0, total - limit)
        used = 0
        for key, block in got:
            n = len(block[1])
            if drop >= n:
                drop -= n
            else:
                lo = drop
                drop = 0
                for j in range(lo, n):
                    agent.replay.add(block[0][j], int(block[1][j]), float(block[2][j]), block[3][j], block[4][j],
                                     float(block[5][j]), float(block[6][j]))
                used += n - lo
            self.done.add(key)
        if got:
            self._save_state()
        return {"games": len(got), "transitions": used, "skipped": skipped}

    # ------------------------------------------------------------------------------------------------ state
    def _key(self, machine, fname):
        return "%s/%s" % (machine, fname)

    def _load_state(self):
        try:
            with open(self.state_path, encoding="utf-8") as fh:
                data = json.load(fh)
            if data.get("fp") == self.fp:
                return set(data.get("done") or [])
        except (OSError, ValueError):
            pass
        return set()

    def _save_state(self):
        done = sorted(self.done)[-_KEEP_IMPORTED:]
        self.done = set(done)
        try:
            os.makedirs(os.path.dirname(self.state_path), exist_ok=True)
            _atomic_json(self.state_path, {"fp": self.fp, "done": done})
        except OSError:
            pass

    def summary(self):
        mach = [m for m in (os.listdir(self.root) if os.path.isdir(self.root) else [])
                if os.path.isdir(os.path.join(self.root, m)) and m != self.machine]
        return "Shared experience %s: %d new game(s) waiting from %s" % (
            self.fp, len(self.pending()), ", ".join(sorted(mach)) or "nobody yet")


def _safe(name):
    return "".join(c if (c.isalnum() or c in "-_") else "_" for c in str(name or "pc")) or "pc"


def from_config(cfg, agent, run_dir, slug, mode_id, root, why=None):
    """A Pool for this run, or None when sharing is off / this PC is not on the shared spot numbering.
    `why` (a list) gets the reason when None is returned."""
    sc = cfg.get("sync") or {}
    reasons = why if why is not None else []
    if not sc.get("enabled", True) or not sc.get("dir") or not sc.get("pool", True):
        reasons.append("sharing is off (no shared folder set)")
        return None
    if not cfg.get("shared_slots"):
        reasons.append("this PC's spots are not the shared ones yet (run the spot step first)")
        return None
    canon = canon_id_of(os.path.join(root, "maps", "%s.canon.json" % slug))
    if not canon:
        reasons.append("no shared spot file for this map")
        return None
    fp, detail = make_fingerprint(cfg, agent, slug, mode_id, canon)
    machine = sc.get("machine") or os.environ.get("COMPUTERNAME") or "pc"
    return Pool(sc["dir"], machine, fp, detail, os.path.join(run_dir, "pool_state.json"))

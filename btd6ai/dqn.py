"""Masked Double-DQN in pure NumPy (no PyTorch/CUDA needed - the net is tiny, and this keeps the
GPU free for the game). Replay buffer and weights are checkpointed so training survives restarts."""
import os
from collections import deque

import numpy as np


class MLP:
    def __init__(self, sizes, rng):
        self.W, self.b = [], []
        for i in range(len(sizes) - 1):
            scale = np.sqrt(2.0 / sizes[i])
            if i == len(sizes) - 2:
                scale *= 0.1
            self.W.append((rng.standard_normal((sizes[i], sizes[i + 1])) * scale).astype(np.float32))
            self.b.append(np.zeros(sizes[i + 1], dtype=np.float32))

    def forward(self, x, keep=False):
        acts = [x]
        h = x
        last = len(self.W) - 1
        for i, (W, b) in enumerate(zip(self.W, self.b)):
            z = h @ W + b
            h = z if i == last else np.maximum(z, 0.0)
            acts.append(h)
        return (h, acts) if keep else h

    def backward(self, acts, dout):
        L = len(self.W)
        gW, gb = [None] * L, [None] * L
        d = dout
        for i in reversed(range(L)):
            gW[i] = acts[i].T @ d
            gb[i] = d.sum(axis=0)
            if i > 0:
                d = (d @ self.W[i].T) * (acts[i] > 0)
        return gW, gb

    def params(self):
        return self.W + self.b

    def copy_from(self, other, tau=1.0):
        for p, q in zip(self.params(), other.params()):
            p *= (1.0 - tau)
            p += tau * q


class Adam:
    def __init__(self, params, lr, b1=0.9, b2=0.999, eps=1e-8):
        self.lr, self.b1, self.b2, self.eps = lr, b1, b2, eps
        self.m = [np.zeros_like(p) for p in params]
        self.v = [np.zeros_like(p) for p in params]
        self.t = 0

    def step(self, params, grads):
        self.t += 1
        c1 = 1 - self.b1 ** self.t
        c2 = 1 - self.b2 ** self.t
        for p, g, m, v in zip(params, grads, self.m, self.v):
            m *= self.b1
            m += (1 - self.b1) * g
            v *= self.b2
            v += (1 - self.b2) * g * g
            p -= self.lr * (m / c1) / (np.sqrt(v / c2) + self.eps)


class Replay:
    def __init__(self, capacity, obs_dim, n_actions):
        self.cap = capacity
        self.s = np.zeros((capacity, obs_dim), np.float32)
        self.a = np.zeros(capacity, np.int32)
        self.r = np.zeros(capacity, np.float32)
        self.s2 = np.zeros((capacity, obs_dim), np.float32)
        self.m2 = np.zeros((capacity, n_actions), bool)
        self.d = np.zeros(capacity, np.float32)
        self.g = np.ones(capacity, np.float32)
        self.n = 0
        self.i = 0

    def add(self, s, a, r, s2, m2, d, g=1.0):
        j = self.i
        self.s[j], self.a[j], self.r[j], self.s2[j], self.m2[j], self.d[j], self.g[j] = s, a, r, s2, m2, d, g
        self.i = (self.i + 1) % self.cap
        self.n = min(self.n + 1, self.cap)

    def sample(self, rng, batch):
        idx = rng.integers(0, self.n, size=batch)
        return self.s[idx], self.a[idx], self.r[idx], self.s2[idx], self.m2[idx], self.d[idx], self.g[idx]

    def save(self, path):
        tmp = path + ".tmp.npz"
        np.savez(tmp, s=self.s[: self.n], a=self.a[: self.n], r=self.r[: self.n],
                 s2=self.s2[: self.n], m2=self.m2[: self.n], d=self.d[: self.n], g=self.g[: self.n], i=self.i, n=self.n)
        os.replace(tmp, path)

    def load(self, path):
        z = np.load(path)
        n = min(int(z["n"]), self.cap)
        self.s[:n], self.a[:n], self.r[:n] = z["s"][:n], z["a"][:n], z["r"][:n]
        self.s2[:n], self.m2[:n], self.d[:n], self.g[:n] = z["s2"][:n], z["m2"][:n], z["d"][:n], z["g"][:n]
        self.n = n
        self.i = n % self.cap


class DQNAgent:
    slot_block = None         # (first action, tower types, slots) of the 'buy tower t on slot s' actions, when the net picks slots

    def __init__(self, obs_dim, n_actions, acfg, rng):
        self.obs_dim, self.n_actions, self.cfg, self.rng = obs_dim, n_actions, acfg, rng
        sizes = [obs_dim] + list(acfg["hidden"]) + [n_actions]
        self.net = MLP(sizes, rng)
        self.target = MLP(sizes, rng)
        self.target.copy_from(self.net)
        self.opt = Adam(self.net.params(), acfg["lr"])
        self.replay = Replay(acfg["replay_size"], obs_dim, n_actions)
        self.episodes = 0
        self.updates = 0
        self.env_steps = 0
        self.nstep = int(acfg.get("n_step", 8))
        self._buf = deque()
        self._ep_i = 0            # replay slot of the first transition of the current episode
        self._ep_steps = 0        # env steps remembered in the current episode
        self.slot_block = None    # (first action, tower types, slots) of the 'buy tower t on slot s' actions, when the net picks slots
        self.eps_origin = 0       # exploration is counted from this episode (a foundation load restarts the schedule)
        self.visits = None        # per-action tries on THIS map, shared with the env for the curiosity bonus

    # ---------------------------------------------------------------- acting
    def epsilon(self):
        """High for `eps_hold_episodes` games, then a straight ease-down to `eps_end` over `eps_decay_episodes` games.
        Counted from `eps_origin`, so loading another map's brain can start the schedule over without wiping the game log.
        A distributed trainer can pin one percentage. That replaces the schedule until the next pin."""
        over = getattr(self, "explore_override", None)
        if over is not None:
            return min(1.0, max(0.0, float(over)))
        c = self.cfg
        seen = max(0, int(self.episodes) - int(getattr(self, "eps_origin", 0) or 0))
        hold = int(c.get("eps_hold_episodes", 0) or 0)
        start, end = float(c["eps_start"]), float(c["eps_end"])
        if seen < hold:
            return start
        frac = min(1.0, (seen - hold) / max(1, int(c["eps_decay_episodes"])))
        return start + (end - start) * frac

    def attach_visits(self, knowledge):
        """Remember how often this map has tried each action. Stored in knowledge.json so a restart keeps it."""
        self.visits = np.zeros(self.n_actions, np.float32)
        self._visit_knowledge = knowledge
        book = getattr(knowledge, "action_visits", None) or {}
        if not isinstance(book, dict) or int(book.get("n") or 0) not in (0, self.n_actions):
            return
        for key, count in (book.get("counts") or {}).items():
            try:
                i = int(key)
            except (TypeError, ValueError):
                continue
            if 0 <= i < self.n_actions:
                self.visits[i] = float(count)

    def flush_visits(self):
        knowledge = getattr(self, "_visit_knowledge", None)
        visits = getattr(self, "visits", None)
        if knowledge is None or visits is None:
            return
        knowledge.action_visits = {
            "n": int(visits.shape[0]),
            "counts": {str(i): int(n) for i, n in enumerate(visits) if n > 0},
        }

    def trace(self, obs):
        """One forward pass kept layer by layer, for the control panel. (list of 1-d activations, output Q)."""
        x = np.asarray(obs, np.float32).reshape(1, -1)
        out, acts = self.net.forward(x, keep=True)
        return [a[0] for a in acts], out[0]

    def q_values(self, obs):
        return self.net.forward(obs[None, :].astype(np.float32))[0]

    def explore_action(self, mask):
        """Random but sensible: mostly spend money on something, sometimes just start the round."""
        others = np.flatnonzero(mask[1:]) + 1
        # START may be masked out (Deflation: everything is bought before round one, because no cash ever comes in) - a random
        # exploring move must respect that too. Seen live: games began round 1 with $15,000 of $19,500 still unspent.
        if len(others) == 0 or (mask[0] and self.rng.random() < self.cfg["explore_start_prob"]):
            return 0
        w = None
        if self.slot_block is not None:
            # Every tower type counts once however many slots it can go on: with ~25 slots per type the 'buy t on slot s' actions
            # would otherwise drown START, the upgrades and the targeting in a random move.
            lo, T, S = self.slot_block
            in_blk = others >= lo
            if in_blk.any():
                w = np.ones(len(others), dtype=np.float64)
                per_type = mask[lo:lo + T * S].reshape(T, S).sum(axis=1)
                w[in_blk] = 1.0 / np.maximum(1, per_type[(others[in_blk] - lo) // S])
        visits = getattr(self, "visits", None)
        if visits is not None and self.cfg.get("explore_novel", True):
            # Actions this map has barely tried are more likely than ones it has already repeated.
            if w is None:
                w = np.ones(len(others), dtype=np.float64)
            w *= 1.0 / np.sqrt(np.asarray(visits, dtype=np.float64)[others] + 1.0)
        if w is not None:
            total = float(w.sum())
            if total > 0:
                return int(self.rng.choice(others, p=w / total))
        return int(self.rng.choice(others))

    def act(self, obs, mask, eps=None, greedy=False):
        eps = self.epsilon() if eps is None else eps
        if not greedy and self.rng.random() < eps:
            return self.explore_action(mask), True
        q = self.q_values(obs)
        q = np.where(mask, q, -1e9)
        return int(np.argmax(q)), False

    # ---------------------------------------------------------------- learning
    def remember(self, s, a, r, s2, m2, d):
        """Store one environment step. Returns are accumulated over `n_step` steps so that a purchase
        made now gets credit for what it does many rounds later (economy towers, big upgrades)."""
        self._buf.append((s, a, r, s2, m2, d))
        self.env_steps += 1
        self._ep_steps += 1
        if d:
            self.flush()
        elif len(self._buf) >= self.nstep:
            self._emit()

    def begin_episode(self):
        """Call before the first step of a game: remembers where this game's transitions start in the replay buffer so
        punish() can find them again."""
        self.flush()
        self._ep_i = self.replay.i
        self._ep_steps = 0

    def punish(self, step, amount):
        """After the game: take `amount` off the reward of env step `step` of this game. Transitions are n-step
        returns, so the earlier ones whose window contains that step lose the discounted amount too."""
        if not (0 <= step < self._ep_steps) or self._ep_steps > self.replay.cap:
            return False
        gamma = self.cfg["gamma"]
        for j in range(self.nstep):
            s = step - j
            if s < 0:
                break
            self.replay.r[(self._ep_i + s) % self.replay.cap] -= amount * (gamma ** j)
        return True

    def action_at(self, step):
        """The action taken at env step `step` of this game (None if it is no longer in the replay buffer)."""
        if not (0 <= step < self._ep_steps) or self._ep_steps > self.replay.cap:
            return None
        return int(self.replay.a[(self._ep_i + step) % self.replay.cap])

    def return_at(self, step):
        """The stored return of env step `step` of this game, or None if that step has fallen out of the replay."""
        if not (0 <= step < self._ep_steps) or self._ep_steps > self.replay.cap:
            return None
        return float(self.replay.r[(self._ep_i + step) % self.replay.cap])

    def shove(self, a, amount):
        """Lower the stored value of action `a` at once by `amount`: the output bias of the online and the target network. The
        gradient of a single punished transition moves one slot's value only a little per replay, so a dud ('buy tower t on slot s'
        and it popped nothing) is also written straight into that one value; later play corrects it if it was wrong."""
        if getattr(self, "distributed", False):
            return False
        if amount <= 0 or not (0 <= a < self.n_actions):
            return False
        self.net.b[-1][a] -= amount
        self.target.b[-1][a] -= amount
        return True

    def best_in(self, obs, mask, lo, hi):
        """The legal action in [lo, hi) with the highest Q-value (None if none is legal): used to pick the slot for a purchase
        that is forced (the new-type trial tower)."""
        blk = mask[lo:hi]
        if not blk.any():
            return None
        q = self.q_values(obs)[lo:hi]
        return lo + int(np.argmax(np.where(blk, q, -1e9)))

    def _emit(self):
        """Turn the oldest buffered step into an n-step transition and pop it."""
        gamma = self.cfg["gamma"]
        window = list(self._buf)[: self.nstep]
        R, k = 0.0, 0
        for (_, _, r, _, _, _) in window:
            R += (gamma ** k) * r
            k += 1
        s, a = window[0][0], window[0][1]
        _, _, _, s2, m2, d = window[-1]
        self.replay.add(s, a, R, s2, m2, d, gamma ** k)
        self._buf.popleft()

    def flush(self):
        """Emit everything still buffered (call at episode end / abort)."""
        while self._buf:
            self._emit()

    def learn(self):
        # Distributed mode keeps the replay and the rewards, and leaves the weights where the server put them.
        if getattr(self, "distributed", False):
            return None
        c = self.cfg
        if self.replay.n < max(c["batch"], c["learn_start"]):
            return None
        # Fired before the weights move, so a chart can show the builds this update is about to learn from.
        hook = getattr(self, "before_update", None)
        if hook is not None:
            try:
                hook(int(self.updates))
            except Exception:
                pass
        s, a, r, _s2, _m2, _d, _g = self.replay.sample(self.rng, c["batch"])
        B = len(a)
        # The stored return is the whole target. A click is worth the return already stored
        # for it: the rounds survived, the lives gained or lost, and the win or loss.
        y = np.asarray(r, dtype=np.float64).copy()
        self.last_y = y
        out, acts = self.net.forward(s, keep=True)
        q = out[np.arange(B), a]
        td = q - y
        loss = float(np.where(np.abs(td) < 1, 0.5 * td * td, np.abs(td) - 0.5).mean())  # Huber
        dout = np.zeros_like(out)
        dout[np.arange(B), a] = np.clip(td, -1.0, 1.0) / B
        gW, gb = self.net.backward(acts, dout)
        grads = gW + gb
        norm = float(np.sqrt(sum(float((g * g).sum()) for g in grads)))
        if norm > c["grad_clip"]:
            grads = [g * (c["grad_clip"] / norm) for g in grads]
        self.opt.step(self.net.params(), grads)
        self.target.copy_from(self.net, tau=c["tau"])
        self.updates += 1
        return loss

    # ---------------------------------------------------------------- persistence
    def save(self, model_path, replay_path):
        if getattr(self, "distributed", False):
            # The server file and the standalone checkpoint stay as they were. This game's transitions
            # leave in the upload archive, not by rewriting either brain.
            return False
        d = {"episodes": self.episodes, "updates": self.updates, "env_steps": self.env_steps,
             "adam_t": self.opt.t, "eps_origin": int(getattr(self, "eps_origin", 0) or 0)}
        for i, p in enumerate(self.net.params()):
            d[f"net{i}"] = p
        for i, p in enumerate(self.target.params()):
            d[f"tgt{i}"] = p
        for i, p in enumerate(self.opt.m):
            d[f"m{i}"] = p
        for i, p in enumerate(self.opt.v):
            d[f"v{i}"] = p
        tmp = model_path + ".tmp.npz"
        np.savez(tmp, **d)
        os.replace(tmp, model_path)
        self.replay.save(replay_path)

    def load(self, model_path, replay_path=None):
        z = np.load(model_path)
        for i, p in enumerate(self.net.params()):
            p[...] = z[f"net{i}"]
        for i, p in enumerate(self.target.params()):
            p[...] = z[f"tgt{i}"]
        for i, p in enumerate(self.opt.m):
            p[...] = z[f"m{i}"]
        for i, p in enumerate(self.opt.v):
            p[...] = z[f"v{i}"]
        self.opt.t = int(z["adam_t"])
        self.episodes = int(z["episodes"])
        self.updates = int(z["updates"])
        self.env_steps = int(z["env_steps"])
        self.eps_origin = int(z["eps_origin"]) if "eps_origin" in z.files else 0
        if replay_path and os.path.exists(replay_path):
            self.replay.load(replay_path)

    def install_published(self, model_path):
        """Copy a server weight file into memory. Does not write the file back and does not resume its optimizer."""
        z = np.load(model_path)
        try:
            for i, p in enumerate(self.net.params()):
                key = "net%d" % i
                if key not in z.files:
                    raise ValueError("published model is missing %s" % key)
                if tuple(z[key].shape) != tuple(p.shape):
                    raise ValueError("published %s is %s, this brain is %s" % (key, z[key].shape, p.shape))
                p[...] = z[key]
            if "tgt0" in z.files:
                for i, p in enumerate(self.target.params()):
                    key = "tgt%d" % i
                    if tuple(z[key].shape) != tuple(p.shape):
                        raise ValueError("published target %s does not match" % key)
                    p[...] = z[key]
            else:
                self.target.copy_from(self.net)
        finally:
            z.close()
        self.opt = Adam(self.net.params(), self.cfg["lr"])
        self.distributed = True
        return True


def _obs_core_len(n_in, n_out):
    """(core inputs, trailing inputs). The bloon flags and the per-tower board sit after the tower features.

    A size that already matches the tower outputs is left whole. A longer input is peeled only when the
    piece that remains agrees with the output count, so an old 7+5T brain is not mistaken for a tailed one.
    """
    from .buildmodel import BOARD_SLOTS, TOWER_FEATS
    from .rounds import N_THREATS

    def fits(rest):
        if rest < 7:
            return False
        gap = rest - 7
        if gap % 6 == 0:
            t = gap // 6
            if 1 <= t <= 40 and (n_out is None or n_out >= 2 + 5 * t):
                return True
        if gap % 5 == 0:
            t = gap // 5
            if 1 <= t <= 40 and (n_out is None or n_out >= 1 + 4 * t):
                return True
        return False

    n_in = int(n_in)
    if fits(n_in):
        return n_in, 0
    board = BOARD_SLOTS * TOWER_FEATS
    for tail in (board + N_THREATS, N_THREATS, board):
        if fits(n_in - tail):
            return n_in - tail, tail
    return n_in, 0


def expand_brain(src, dst, T_new):
    """Copy a saved network to `dst` for a longer tower list (new tower types appended at the END of config 'towers').

    Layout: obs = 7 + 5*T, actions = 1 (START) + T (BUY) + 3*T (UPGRADE) + 1 (MERGE, last). The old tower types keep
    their inputs and their actions (upgrade actions shift right by the number of new BUY actions); the new inputs start
    at zero and the new actions start at the average of the old actions of the same kind, so the expanded network plays
    exactly like the old one until it has learned something about the new towers. A brain saved before the MERGE action
    existed gets one more output at the end. Returns (T_old, T_new)."""
    with np.load(src) as zf:                     # closed again right away (Windows can't replace an open file)
        z = {k: np.array(zf[k]) for k in zf.files}
    n_in0, n_out0 = z["net0"].shape[0], z["net2"].shape[1]
    core_n, tail_n = _obs_core_len(n_in0, n_out0)
    n_in_core = core_n
    if n_in_core > 7 and (n_in_core - 7) % 6 == 0:
        # a brain with the slot actions ('buy t on slot s' after the targeting block): they belong to one map's slots, so they go
        # (the run that loads the brain next builds its own block, see widen_for_slots)
        T_s = (n_in_core - 7) // 6
        core = 2 + 5 * T_s
        if n_out0 > core and (n_out0 - core) % T_s == 0:
            for prefix in ("net", "tgt", "m", "v"):
                z[prefix + "2"] = z[prefix + "2"][..., :core]
                z[prefix + "5"] = z[prefix + "5"][..., :core]
            n_out0 = core
    if n_out0 >= 7 and (n_out0 - 2) % 5 == 0 and n_in_core == 7 + 6 * ((n_out0 - 2) // 5):
        # A brain that already has the targeting block (obs = 7 + 6T, actions = 2 + 5T): the layout every freshly trained stage
        # saves today. Read as 5 inputs per tower it looked like 32 types instead of 27 and crashed the whole campaign when a
        # new stage was seeded from it ("cannot shrink the tower list (32 -> 27)").
        T_w = (n_out0 - 2) // 5
        if T_new < T_w:
            raise ValueError("cannot shrink the tower list (%d -> %d)" % (T_w, T_new))
        if T_new == T_w:
            tmp = dst + ".tmp.npz"
            np.savez(tmp, **z)
            os.replace(tmp, dst)
            return T_w, T_new
        if tail_n:
            for prefix in ("net", "tgt", "m", "v"):
                z[prefix + "0"] = z[prefix + "0"][:core_n]
        for prefix in ("net", "tgt", "m", "v"):         # back to the plain layout; widen_for_targets adds the block again
            z[prefix + "0"] = z[prefix + "0"][: 7 + 5 * T_w]
            z[prefix + "2"] = z[prefix + "2"][..., : 2 + 4 * T_w]
            z[prefix + "5"] = z[prefix + "5"][..., : 2 + 4 * T_w]
    if tail_n and z["net0"].shape[0] == n_in0:
        for prefix in ("net", "tgt", "m", "v"):
            z[prefix + "0"] = z[prefix + "0"][:core_n]
    T_old = (z["net0"].shape[0] - 7) // 5
    if T_new < T_old:
        raise ValueError("cannot shrink the tower list (%d -> %d)" % (T_old, T_new))
    n_out = 2 + 4 * T_new
    if T_new > T_old or z["net2"].shape[1] != n_out:
        def cols(a, learned=True):
            """a has the old action count on its last axis"""
            has_merge = a.shape[-1] == 2 + 4 * T_old
            new = np.zeros(a.shape[:-1] + (n_out,), a.dtype)
            buy_old = slice(1, 1 + T_old)
            upg_old = slice(1 + T_old, 1 + 4 * T_old)
            new[..., 0] = a[..., 0]
            new[..., 1:1 + T_old] = a[..., buy_old]
            new[..., 1 + T_new:1 + T_new + 3 * T_old] = a[..., upg_old]
            if has_merge:
                new[..., -1] = a[..., -1]
            if learned:
                new[..., 1 + T_old:1 + T_new] = a[..., buy_old].mean(axis=-1, keepdims=True)
                new[..., 1 + T_new + 3 * T_old:1 + 4 * T_new] = a[..., upg_old].mean(axis=-1, keepdims=True)
                if not has_merge:
                    new[..., -1] = a[..., upg_old].mean(axis=-1)
            return new

        for prefix in ("net", "tgt", "m", "v"):
            learned = prefix in ("net", "tgt")
            w0 = z[prefix + "0"]
            n0 = np.zeros((7 + 5 * T_new, w0.shape[1]), w0.dtype)
            n0[: w0.shape[0]] = w0
            z[prefix + "0"] = n0
            z[prefix + "2"] = cols(z[prefix + "2"], learned)     # W2: (hidden, actions)
            z[prefix + "5"] = cols(z[prefix + "5"], learned)     # b2: (actions,)
    tmp = dst + ".tmp.npz"
    np.savez(tmp, **z)
    os.replace(tmp, dst)
    return T_old, T_new


def widen_for_targets(src, dst, T):
    """The TARGET x T actions (cycle the targeting of a tower type) and their T inputs were added at the END of the layout
    (obs = 7 + 5T + T, actions = 2 + 4T + T), so a brain saved before them keeps every old input and every old action number.
    The new inputs start at zero; each new action starts a little BELOW the average of the old build actions, so the widened
    network plays exactly as before until exploration has shown it what switching a targeting does. A brain that already has
    the block is left as it is. Returns True when it widened something."""
    with np.load(src) as zf:
        z = {k: np.array(zf[k]) for k in zf.files}
    n_in, n_out = z["net0"].shape[0], z["net2"].shape[1]
    if n_in >= 7 + 6 * T and n_out >= 2 + 5 * T:
        return False                  # targeting is already there; later flags (the round's bloons) may follow those inputs
    if n_in != 7 + 5 * T or n_out != 2 + 4 * T:
        raise ValueError("cannot widen a brain with %d inputs / %d outputs for %d tower types" % (n_in, n_out, T))
    for prefix in ("net", "tgt", "m", "v"):
        learned = prefix in ("net", "tgt")
        w0 = z[prefix + "0"]
        n0 = np.zeros((7 + 6 * T, w0.shape[1]), w0.dtype)
        n0[: w0.shape[0]] = w0
        z[prefix + "0"] = n0
        for key, axis_last in ((prefix + "2", True), (prefix + "5", True)):
            a = z[key]
            new = np.zeros(a.shape[:-1] + (n_out + T,), a.dtype)
            new[..., :n_out] = a
            if learned:
                base = a[..., 1:1 + 4 * T].mean(axis=-1, keepdims=True)           # the average build action
                new[..., n_out:] = base - 0.05 * (np.abs(base) + 1.0)
            z[key] = new
    tmp = dst + ".tmp.npz"
    np.savez(tmp, **z)
    os.replace(tmp, dst)
    return True


def widen_replay_for_targets(src, dst, T):
    """The same widening for a saved replay buffer: old observations get T zero features, old masks T False entries."""
    with np.load(src) as zf:
        z = {k: np.array(zf[k]) for k in zf.files}
    obs = z["s"].shape[1]
    if obs == 7 + 6 * T:
        return False
    if obs != 7 + 5 * T:
        raise ValueError("replay buffer has %d inputs, expected %d or %d" % (obs, 7 + 5 * T, 7 + 6 * T))
    n = z["s"].shape[0]
    z["s"] = np.concatenate([z["s"], np.zeros((n, T), z["s"].dtype)], axis=1)
    z["s2"] = np.concatenate([z["s2"], np.zeros((n, T), z["s2"].dtype)], axis=1)
    z["m2"] = np.concatenate([z["m2"], np.zeros((n, T), bool)], axis=1)
    tmp = dst + ".tmp.npz"
    np.savez(tmp, **z)
    os.replace(tmp, dst)
    return True


def widen_for_slots(src, dst, T, S, core, prior=None):
    """The 'buy tower t on slot s' actions (T x S of them, after everything else: actions `core` and up) for a brain saved without
    them - or with the block of a map with another number of slots, which is dropped first. Every new output starts as a copy of the
    output of 'buy tower t' (so the widened network plays its tower choice exactly as before) plus prior[t][s], a few Q-value units
    from what the pop counters and the openings taught (BuildModel.slot_prior_matrix); the Adam moments start at zero.
    Returns True when it widened something."""
    with np.load(src) as zf:
        z = {k: np.array(zf[k]) for k in zf.files}
    n_out = z["net2"].shape[1]
    n_new = core + T * S
    if n_out == n_new:
        return False
    if n_out < core:
        raise ValueError("cannot widen a brain with %d outputs for %d slot actions after %d" % (n_out, T * S, core))
    pri = np.zeros((T, S), np.float32) if prior is None else np.asarray(prior, np.float32).reshape(T, S)
    for prefix in ("net", "tgt", "m", "v"):
        learned = prefix in ("net", "tgt")
        W, b = z[prefix + "2"][..., :core], z[prefix + "5"][..., :core]
        newW = np.zeros(W.shape[:-1] + (n_new,), W.dtype)
        newb = np.zeros(b.shape[:-1] + (n_new,), b.dtype)
        newW[..., :core], newb[..., :core] = W, b
        if learned:
            newW[..., core:] = np.repeat(W[..., 1:1 + T, None], S, axis=-1).reshape(W.shape[:-1] + (T * S,))
            newb[..., core:] = (np.repeat(b[..., 1:1 + T, None], S, axis=-1) + pri).reshape(b.shape[:-1] + (T * S,))
        z[prefix + "2"], z[prefix + "5"] = newW, newb
    tmp = dst + ".tmp.npz"
    np.savez(tmp, **z)
    os.replace(tmp, dst)
    return True


def widen_for_threats(src, dst, n_threat):
    """The special-bloon flags were added at the END of the observation, so a brain saved before them keeps every
    old input. The new inputs start at zero: the network plays exactly as before until it has learned from them.
    Returns True when it widened something."""
    with np.load(src) as zf:
        z = {k: np.array(zf[k]) for k in zf.files}
    grown = False
    for prefix in ("net", "tgt", "m", "v"):
        key = prefix + "0"
        w0 = z[key]
        if w0.ndim != 2:
            continue
        n0 = np.zeros((w0.shape[0] + int(n_threat),) + w0.shape[1:], w0.dtype)
        n0[: w0.shape[0]] = w0
        z[key] = n0
        grown = True
    if not grown:
        return False
    tmp = dst + ".tmp.npz"
    np.savez(tmp, **z)
    os.replace(tmp, dst)
    return True


def widen_replay_for_threats(src, dst, n_threat, base_obs):
    """Old observations gain one zero flag per special bloon. Already-widened buffers are left as they are."""
    with np.load(src) as zf:
        z = {k: np.array(zf[k]) for k in zf.files}
    obs = z["s"].shape[1]
    if obs >= base_obs + int(n_threat):
        return False
    if obs != base_obs:
        raise ValueError("replay buffer has %d inputs, expected %d or %d" % (obs, base_obs, base_obs + int(n_threat)))
    n = z["s"].shape[0]
    extra = np.zeros((n, int(n_threat)), z["s"].dtype)
    z["s"] = np.concatenate([z["s"], extra], axis=1)
    z["s2"] = np.concatenate([z["s2"], extra.copy()], axis=1)
    tmp = dst + ".tmp.npz"
    np.savez(tmp, **z)
    os.replace(tmp, dst)
    return True


def widen_replay_for_slots(src, dst, core, n_new):
    """The same for a saved replay buffer: old masks get False for the new actions. Samples whose action is from another map's slot
    block (action >= core) are dropped. Returns True when it changed the file."""
    with np.load(src) as zf:
        z = {k: np.array(zf[k]) for k in zf.files}
    w = z["m2"].shape[1]
    if w == n_new:
        return False
    keep = z["a"] < core
    for k in ("s", "a", "r", "s2", "m2", "d", "g"):
        z[k] = z[k][keep]
    z["m2"] = z["m2"][:, :core]
    z["m2"] = np.concatenate([z["m2"], np.zeros((z["m2"].shape[0], n_new - core), bool)], axis=1)
    z["n"] = np.array(int(z["a"].shape[0]))
    z["i"] = np.array(int(z["a"].shape[0]))
    tmp = dst + ".tmp.npz"
    np.savez(tmp, **z)
    os.replace(tmp, dst)
    return True

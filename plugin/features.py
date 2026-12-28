"""Feature construction for live inference (the plugin half of the model).

Training (src/build_dataset.py) turns a demo tick into a 91-float state
vector and every tick into a 15-float action vector.  This module builds
exactly the same vectors from *live* per-player snapshots, so the shipped
checkpoint can run on a server.  Canonical snapshot (one dict per player
per tick)::

    {"slot": int, "alive": bool, "team": int, "weapon_cat": int 0..7,
     "helmet": bool, "defuser": bool, "walking": bool, "airborne": bool,
     "scoped": bool, "grenades": [he, flash, smoke, molotov, decoy],
     "pos": (x, y, z), "vel": (vx, vy, vz),
     "ang": (pitch_deg, yaw_deg),          # usercmd view angles
     "health": float, "armor": float, "duck": float,
     "fwd": float, "left": float,          # usercmd moves in {-1, 0, 1}
     "buttons": int}                       # CS2 IN_* bitmask

Two layouts are supported, because the shipped checkpoint was trained with
historical bugs that a live implementation must reproduce bit-for-bit
(see docs/AUDIT_RU.md):

layout="legacy"  (default -- matches runs/final_gru_h20_full/model.pt)
  * grenade flags are written at indices 23..27, overwriting the
    wpn_knife/wpn_grenade/wpn_other one-hot slots (only wpn_pistol..heavy
    survive at 18..22);
  * the enemy block starts at index 28 (3 early vs. the documented names),
    so indices 88..90 are always 0;
  * enemy dx/dy/dz are (self - enemy), and the bearing / in_fov derived
    from them therefore point backwards (an enemy straight ahead reads
    brg_cos=-1, in_fov=0);
  * action deltas are stored at tick k as view[k+1]-view[k], so the last
    history row becomes available only when tick k+1 is observed, and the
    context vector is the state at tick k (one tick stale).

layout="fixed"  (for models retrained on corrected src/build_dataset.py)
  * grenades at 26..30, enemy block at 31, enemy-relative signs correct;
  * act[t] = view[t]-view[t-1]; context is the current tick.

Everything else (self features, enemy ordering by distance among alive
players, team feature == (enemy_team == 3), rel velocity = enemy - self)
is identical in both layouts and identical to training.
"""
import numpy as np

STATE_DIM = 91
ACTION_DIM = 15
HIST_LEN = 8
MAX_ENEMIES = 5
FOV_DEG = 100.0

NUMERIC_ACTIONS = ["d_pitch", "d_yaw", "forward_move", "left_move"]
BUTTONS = ["FIRE", "JUMP", "DUCK", "FORWARD", "BACK", "LEFT", "RIGHT",
           "RIGHTCLICK", "RELOAD", "SCOREBOARD", "WALK"]

# CS2 CUserCmd button bits (IN_*).  LEFT/RIGHT here are IN_MOVELEFT /
# IN_MOVERIGHT (1<<9 / 1<<10) -- the same bits demoparser2 exposes as the
# LEFT/RIGHT columns used in training (README section 1).
IN_ATTACK = 1 << 0
IN_JUMP = 1 << 1
IN_DUCK = 1 << 2
IN_FORWARD = 1 << 3
IN_BACK = 1 << 4
IN_USE = 1 << 5
IN_MOVELEFT = 1 << 9
IN_MOVERIGHT = 1 << 10
IN_ATTACK2 = 1 << 11
IN_RELOAD = 1 << 13
IN_SCORE = 1 << 16
IN_SPEED = 1 << 17
IN_WALK = 1 << 18

_BUTTON_BITS = [IN_ATTACK, IN_JUMP, IN_DUCK, IN_FORWARD, IN_BACK,
                IN_MOVELEFT, IN_MOVERIGHT, IN_ATTACK2, IN_RELOAD, IN_SCORE]


def wrap_deg(a):
    return (a + 180.0) % 360.0 - 180.0


def buttons_to_vector(buttons: int, is_walking: bool) -> np.ndarray:
    """CS2 IN_* bitmask + pawn is_walking -> 11 training button dims."""
    v = np.zeros(11, dtype=np.float32)
    for i, bit in enumerate(_BUTTON_BITS):
        v[i] = 1.0 if buttons & bit else 0.0
    v[10] = 1.0 if is_walking else 0.0  # WALK: training used is_walking
    return v


def vector_to_buttons(vec11, threshold=0.5) -> int:
    """Inverse of buttons_to_vector (for driving a bot from predictions).

    vec11 order is BUTTONS above; WALK (index 10) maps to IN_WALK.
    """
    bits = 0
    for i, bit in enumerate(_BUTTON_BITS):
        if vec11[i] > threshold:
            bits |= bit
    if len(vec11) > 10 and vec11[10] > threshold:
        bits |= IN_WALK
    return bits


def _self_block(s) -> np.ndarray:
    """First 18 features + weapon one-hot, identical in both layouts."""
    out = np.zeros(18, dtype=np.float32)
    pos = np.nan_to_num(np.asarray(s["pos"], dtype=np.float32))
    vel = np.nan_to_num(np.asarray(s["vel"], dtype=np.float32))
    pitch_deg, yaw_deg = (float(np.nan_to_num(s["ang"][0])),
                          float(np.nan_to_num(s["ang"][1])))
    pitch = np.radians(pitch_deg)
    yaw = np.radians(yaw_deg)
    out[0:3] = pos
    out[3:6] = vel
    out[6] = np.sin(pitch)
    out[7] = np.cos(pitch)
    out[8] = np.sin(yaw)
    out[9] = np.cos(yaw)
    out[10] = np.nan_to_num(float(s["health"]))
    out[11] = np.nan_to_num(float(s["armor"]))
    out[12] = 1.0 if s["helmet"] else 0.0
    out[13] = 1.0 if s["defuser"] else 0.0
    out[14] = np.nan_to_num(float(s["duck"]))
    out[15] = 1.0 if s["walking"] else 0.0
    out[16] = 1.0 if s["airborne"] else 0.0
    out[17] = 1.0 if s["scoped"] else 0.0
    return out


def build_ctx(states, layout="legacy") -> np.ndarray:
    """states: list of canonical snapshots -> float32 [N, 91] ctx rows.

    Row i corresponds to states[i].  Dead players still get a self block
    (with nan_to_num guards); their enemy slots stay zero, as in training.
    """
    if layout not in ("legacy", "fixed"):
        raise ValueError(f"unknown layout {layout!r}")
    n = len(states)
    out = np.zeros((n, STATE_DIM), dtype=np.float32)
    if n == 0:
        return out
    gren0 = 23 if layout == "legacy" else 26
    e0 = 28 if layout == "legacy" else 31

    for i, s in enumerate(states):
        out[i, 0:18] = _self_block(s)
        w = int(s["weapon_cat"])
        w = 7 if w < 0 or w > 7 else w
        out[i, 18 + w] = 1.0
    # grenade flags (legacy writes them over weapon slots 23..25 -- the
    # overwrite order below intentionally reproduces training exactly)
    for i, s in enumerate(states):
        g = np.nan_to_num(np.asarray(s["grenades"], dtype=np.float32))
        out[i, gren0:gren0 + 5] = g[:5]

    alive_idx = np.array([i for i, s in enumerate(states) if s["alive"]],
                         dtype=np.int64)
    if len(alive_idx) < 2:
        return out
    pos = np.array([states[i]["pos"] for i in alive_idx], dtype=np.float32)
    vel = np.array([states[i]["vel"] for i in alive_idx], dtype=np.float32)
    team = np.array([states[i]["team"] for i in alive_idx])
    yaw = np.nan_to_num(np.array(
        [states[i]["ang"][1] for i in alive_idx], dtype=np.float32))
    health = np.array([states[i]["health"] for i in alive_idx],
                      dtype=np.float32)
    # d[a, b] = enemy-relative vector of b as seen by a (fixed) or its
    # negation (legacy: training used p[i]-p[j]).
    if layout == "legacy":
        d = pos[:, None, :] - pos[None, :, :]
    else:
        d = pos[None, :, :] - pos[:, None, :]
    dist = np.sqrt((d ** 2).sum(-1))
    dist = np.where(team[:, None] == team[None, :], np.inf, dist)
    np.fill_diagonal(dist, np.inf)
    n = len(alive_idx)
    k = min(MAX_ENEMIES, n - 1)
    nearest = np.argsort(dist, axis=1)[:, :k]
    ar = np.arange(n)
    for slot in range(k):
        j = nearest[:, slot]
        dd = dist[ar, j]
        has = np.isfinite(dd)
        dxyz = d[ar, j, :]
        brg = np.radians(wrap_deg(
            np.degrees(np.arctan2(dxyz[:, 1], dxyz[:, 0])) - yaw))
        vals = [dxyz[:, 0], dxyz[:, 1], dxyz[:, 2], dd,
                np.sin(brg), np.cos(brg),
                np.nan_to_num(health[j]), np.ones(n),
                (team[j] == 3).astype("float32"),
                (np.abs(np.degrees(brg)) < FOV_DEG / 2).astype("float32"),
                vel[j, 0] - vel[:, 0], vel[j, 1] - vel[:, 1]]
        for c, val in enumerate(vals):
            out[alive_idx, e0 + slot * 12 + c] = np.where(
                has, val, 0.0).astype("float32")
    return out


def action_row(delta_pitch, delta_yaw, s) -> np.ndarray:
    """One 15-dim action vector from angle deltas + a snapshot's cmd."""
    v = np.empty(ACTION_DIM, dtype=np.float32)
    v[0] = delta_pitch
    v[1] = delta_yaw
    v[2] = float(s["fwd"])
    v[3] = float(s["left"])
    v[4:] = buttons_to_vector(int(s["buttons"]), bool(s["walking"]))
    return v


class HistoryTracker:
    """Per-slot action history + the ctx snapshot aligned with it.

    feed(tick, states) must be called once per server tick with the
    canonical snapshots of that tick.  It returns {slot: (ctx_row_source,
    hist)} where ctx_row_source is the snapshot dict to pass to
    build_ctx() together with the other players' snapshots *of that same
    tick* -- build_ctx needs the whole alive-squad snapshot, so the
    tracker stores, per slot, the tick index its ctx belongs to:

    legacy: feeds at tick t complete act[t-1]; the ready sample's ctx is
            the snapshot from tick t-1.  Callers must therefore keep the
            snapshots of tick t-1 around (Predictor does).
    fixed:  feed at tick t completes act[t]; ctx is the current snapshot.

    Players that are dead or missing at any tick have their history
    reset (training only keeps windows with fully finite history).
    """

    def __init__(self, layout="legacy"):
        if layout not in ("legacy", "fixed"):
            raise ValueError(f"unknown layout {layout!r}")
        self.layout = layout
        self._hist = {}      # slot -> list of action rows (oldest first)
        self._prev = {}      # slot -> (tick, snapshot) awaiting completion

    def reset(self, slot=None):
        if slot is None:
            self._hist.clear()
            self._prev.clear()
        else:
            self._hist.pop(slot, None)
            self._prev.pop(slot, None)

    def feed(self, tick, states):
        """Returns {slot: (ctx_tick, hist[8,15])} for slots ready to predict."""
        by_slot = {int(s["slot"]): s for s in states}
        ready = {}
        # reset slots missing/dead this tick (their prev snapshot is stale)
        for slot in list(self._prev):
            cur = by_slot.get(slot)
            if cur is None or not cur["alive"]:
                self.reset(slot)
        for slot, s in by_slot.items():
            if not s["alive"]:
                self.reset(slot)
                continue
            if self.layout == "fixed":
                prev = self._prev.get(slot)
                if prev is not None and prev[0] == tick - 1:
                    d = (wrap_deg(s["ang"][0] - prev[1]["ang"][0]),
                         wrap_deg(s["ang"][1] - prev[1]["ang"][1]))
                    self._push(slot, action_row(d[0], d[1], s))
                self._prev[slot] = (tick, s)
                hist = self._hist.get(slot, [])
                if len(hist) == HIST_LEN:
                    ready[slot] = (tick, np.array(hist, dtype=np.float32))
            else:  # legacy: act[k] completes only when tick k+1 arrives
                prev = self._prev.get(slot)
                if prev is not None and prev[0] == tick - 1:
                    d = (wrap_deg(s["ang"][0] - prev[1]["ang"][0]),
                         wrap_deg(s["ang"][1] - prev[1]["ang"][1]))
                    # buttons/moves belong to tick k (= prev snapshot)
                    self._push(slot, action_row(d[0], d[1], prev[1]))
                    hist = self._hist.get(slot, [])
                    if len(hist) == HIST_LEN:
                        ready[slot] = (prev[0], np.array(hist, dtype=np.float32))
                self._prev[slot] = (tick, s)
        return ready

    def _push(self, slot, row):
        h = self._hist.setdefault(slot, [])
        h.append(row)
        if len(h) > HIST_LEN:
            del h[0]

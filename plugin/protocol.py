"""Wire protocol between the in-server plugin and inference_server.py.

Binary format v1 (little-endian).  The SourceMod plugin (clanker.sp)
implements the same layout by hand; keep the two in sync.

Request  plugin -> sidecar   magic "YAC1"
    header : 4s magic | u32 tick | u16 n_players
    player : B slot | B alive | B team | B weapon_cat | B flags |
             B grenade_mask | 2x pad |
             f32 pos[3] | f32 vel[3] | f32 ang[2] (pitch_deg, yaw_deg) |
             f32 health | f32 armor | f32 duck |
             f32 fwd_move | f32 left_move | u32 buttons (CS2 IN_*)
    flags bits:        1 helmet | 2 defuser | 4 walking | 8 airborne | 16 scoped
    grenade_mask bits: 1 he | 2 flash | 4 smoke | 8 molotov | 16 decoy
    weapon_cat:        0 pistol 1 rifle 2 awp 3 smg 4 heavy 5 knife 6 grenade 7 other
             (same order as src/common.WEAPON_CATS)

Reply    sidecar -> plugin   magic "YAR1"
    header : 4s magic | u32 tick_echo | u16 n_players | u16 horizon
    player : B slot | B ok | u16 reserved |
             f32 pred[horizon][15]  -- dims 0..3 are de-normalised
             (d_pitch deg, d_yaw deg, forward_move, left_move), dims 4..14
             are button probabilities in BUTTONS order (features.BUTTONS).

JSON/TCP mode carries the same fields (flags/grenade_mask as integers):
    {"tick": int, "players": [{"slot":..,"alive":1,"team":..,"weapon_cat":..,
      "flags":..,"grenade_mask":..,"pos":[x,y,z],"vel":[...],"ang":[p,y],
      "health":..,"armor":..,"duck":..,"fwd":..,"left":..,"buttons":..}, ...]}
    -> {"tick": int, "players": [{"slot":.., "pred": [[15 floats] x H]}, ...]}
"""
import struct

REQ_MAGIC = b"YAC1"
REP_MAGIC = b"YAR1"
_REQ_HDR = struct.Struct("<4sIH")
_REP_HDR = struct.Struct("<4sIHH")
_PLAYER = struct.Struct("<BBBBBB2x13fI")
PLAYER_SIZE = _PLAYER.size  # 64 bytes (13 floats: pos3 vel3 ang2 hp/armor/duck fwd/left)

FLAG_HELMET = 1
FLAG_DEFUSER = 2
FLAG_WALKING = 4
FLAG_AIRBORNE = 8
FLAG_SCOPED = 16


def canonical_to_wire(s) -> tuple:
    flags = ((FLAG_HELMET if s["helmet"] else 0)
             | (FLAG_DEFUSER if s["defuser"] else 0)
             | (FLAG_WALKING if s["walking"] else 0)
             | (FLAG_AIRBORNE if s["airborne"] else 0)
             | (FLAG_SCOPED if s["scoped"] else 0))
    g = s["grenades"]
    gmask = sum((1 << i) for i in range(5) if g[i])
    pos = [float(v) for v in s["pos"]]
    vel = [float(v) for v in s["vel"]]
    ang = [float(s["ang"][0]), float(s["ang"][1])]
    return (int(s["slot"]), 1 if s["alive"] else 0, int(s["team"]),
            int(s["weapon_cat"]) & 0xFF, flags, gmask,
            pos[0], pos[1], pos[2], vel[0], vel[1], vel[2],
            ang[0], ang[1], float(s["health"]), float(s["armor"]),
            float(s["duck"]), float(s["fwd"]), float(s["left"]),
            int(s["buttons"]) & 0xFFFFFFFF)


def pack_request(tick, states) -> bytes:
    out = [_REQ_HDR.pack(REQ_MAGIC, int(tick) & 0xFFFFFFFF, len(states))]
    for s in states:
        out.append(_PLAYER.pack(*canonical_to_wire(s)))
    return b"".join(out)


def unpack_request(data: bytes):
    magic, tick, n = _REQ_HDR.unpack_from(data, 0)
    if magic != REQ_MAGIC:
        raise ValueError(f"bad request magic {magic!r}")
    off = _REQ_HDR.size
    states = []
    for _ in range(n):
        vals = _PLAYER.unpack_from(data, off)
        off += _PLAYER.size
        states.append(wire_to_canonical(vals))
    return tick, states


def wire_to_canonical(vals) -> dict:
    (slot, alive, team, wcat, flags, gmask,
     x, y, z, vx, vy, vz, pitch, yaw,
     health, armor, duck, fwd, left, buttons) = vals
    return {
        "slot": int(slot), "alive": bool(alive), "team": int(team),
        "weapon_cat": int(wcat),
        "helmet": bool(flags & FLAG_HELMET),
        "defuser": bool(flags & FLAG_DEFUSER),
        "walking": bool(flags & FLAG_WALKING),
        "airborne": bool(flags & FLAG_AIRBORNE),
        "scoped": bool(flags & FLAG_SCOPED),
        "grenades": [bool(gmask & (1 << i)) for i in range(5)],
        "pos": (x, y, z), "vel": (vx, vy, vz), "ang": (pitch, yaw),
        "health": health, "armor": armor, "duck": duck,
        "fwd": fwd, "left": left, "buttons": int(buttons),
    }


def pack_reply(tick, horizon, preds: dict) -> bytes:
    """preds: {slot: float array [H,15] post-processed}."""
    out = [_REP_HDR.pack(REP_MAGIC, int(tick) & 0xFFFFFFFF,
                         len(preds), int(horizon))]
    fmt = struct.Struct(f"<BBH{int(horizon) * 15}f")
    for slot in sorted(preds):
        arr = preds[slot]
        out.append(fmt.pack(int(slot), 1, 0,
                            *[float(v) for v in arr.reshape(-1)]))
    return b"".join(out)


def unpack_reply(data: bytes):
    magic, tick, n, horizon = _REP_HDR.unpack_from(data, 0)
    if magic != REP_MAGIC:
        raise ValueError(f"bad reply magic {magic!r}")
    fmt = struct.Struct(f"<BBH{horizon * 15}f")
    off = _REP_HDR.size
    preds = {}
    for _ in range(n):
        vals = fmt.unpack_from(data, off)
        off += fmt.size
        slot, ok = vals[0], vals[1]
        if ok:
            preds[int(slot)] = vals[3:]
    return tick, horizon, preds


def player_from_json(p: dict) -> dict:
    """JSON player object -> canonical snapshot dict."""
    flags = int(p.get("flags", 0))
    if "helmet" in p:  # tolerate explicit booleans too
        flags = ((FLAG_HELMET if p.get("helmet") else 0)
                 | (FLAG_DEFUSER if p.get("defuser") else 0)
                 | (FLAG_WALKING if p.get("walking") else 0)
                 | (FLAG_AIRBORNE if p.get("airborne") else 0)
                 | (FLAG_SCOPED if p.get("scoped") else 0))
    gmask = int(p.get("grenade_mask", 0))
    if "grenades" in p:
        gmask = sum((1 << i) for i in range(5) if p["grenades"][i])
    return {
        "slot": int(p["slot"]), "alive": bool(p.get("alive", True)),
        "team": int(p.get("team", 0)), "weapon_cat": int(p.get("weapon_cat", 7)),
        "helmet": bool(flags & FLAG_HELMET),
        "defuser": bool(flags & FLAG_DEFUSER),
        "walking": bool(flags & FLAG_WALKING),
        "airborne": bool(flags & FLAG_AIRBORNE),
        "scoped": bool(flags & FLAG_SCOPED),
        "grenades": [bool(gmask & (1 << i)) for i in range(5)],
        "pos": tuple(float(v) for v in p["pos"]),
        "vel": tuple(float(v) for v in p.get("vel", (0.0, 0.0, 0.0))),
        "ang": tuple(float(v) for v in p["ang"]),
        "health": float(p.get("health", 100.0)),
        "armor": float(p.get("armor", 0.0)),
        "duck": float(p.get("duck", 0.0)),
        "fwd": float(p.get("fwd", 0.0)), "left": float(p.get("left", 0.0)),
        "buttons": int(p.get("buttons", 0)),
    }

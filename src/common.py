"""Shared constants and helpers for the CS2 action-sequence predictor.

Everything here is derived from what a CS2 GOTV demo actually exposes
(demoparser2, verified on a 64 tick/s HLTV demo, patch 14167).

Action vector (15 dims), one per tick:
    0: d_pitch      realized view pitch change  view_x[t+1] - view_x[t]   (deg)
    1: d_yaw        realized view yaw change    view_y[t+1] - view_y[t]   (deg)
    2: forward_move                             {-1, 0, 1}
    3: left_move                                {-1, 0, 1}
    4..14: held buttons / states
       FIRE, JUMP, DUCK, FORWARD, BACK, LEFT, RIGHT, RIGHTCLICK, RELOAD,
       SCOREBOARD, WALK

Button bits inside `usercmd_buttonstate_1` (verified empirically):
    FIRE=1<<0, JUMP=1<<1, DUCK=1<<2, FORWARD=1<<3, BACK=1<<4,
    LEFT=1<<9, RIGHT=1<<10, RIGHTCLICK=1<<11, RELOAD=1<<13, SCOREBOARD=1<<16
demoparser2 also exposes them as named columns; we use the named columns.
"""
import numpy as np

# ---- action layout -------------------------------------------------------
NUMERIC_ACTIONS = ["d_pitch", "d_yaw", "forward_move", "left_move"]
BUTTONS = ["FIRE", "JUMP", "DUCK", "FORWARD", "BACK", "LEFT", "RIGHT",
           "RIGHTCLICK", "RELOAD", "SCOREBOARD", "WALK"]
ACTION_DIM = len(NUMERIC_ACTIONS) + len(BUTTONS)  # 15
NUMERIC_IDX = list(range(len(NUMERIC_ACTIONS)))
BUTTON_IDX = list(range(len(NUMERIC_ACTIONS), ACTION_DIM))

# ---- state layout --------------------------------------------------------
MAX_ENEMIES = 5
HIST_LEN = 8
FOV_DEG = 100.0

WEAPON_MAP = {
    "glock": "pistol", "usp_silencer": "pistol", "hkp2000": "pistol",
    "elite": "pistol", "p250": "pistol", "fiveseven": "pistol",
    "tec9": "pistol", "cz75a": "pistol", "revolver": "pistol", "deagle": "pistol",
    "ak47": "rifle", "m4a1": "rifle", "m4a1_silencer": "rifle", "galilar": "rifle",
    "famas": "rifle", "sg556": "rifle", "aug": "rifle",
    "awp": "awp", "ssg08": "awp", "scar20": "awp", "g3sg1": "awp",
    "mac10": "smg", "mp9": "smg", "mp7": "smg", "mp5sd": "smg", "ump45": "smg",
    "p90": "smg", "bizon": "smg", "mp5_navy": "smg",
    "nova": "heavy", "xm1014": "heavy", "mag7": "heavy", "sawedoff": "heavy",
    "m249": "heavy", "negev": "heavy",
    "knife": "knife", "knife_t": "knife",
    "hegrenade": "grenade", "flashbang": "grenade", "smokegrenade": "grenade",
    "molotov": "grenade", "decoy": "grenade", "incgrenade": "grenade",
}
WEAPON_CATS = ["pistol", "rifle", "awp", "smg", "heavy", "knife", "grenade", "other"]

GRENADE_KEYWORDS = {
    "has_he": ["High Explosive", "hegrenade"],
    "has_flash": ["Flashbang", "flashbang"],
    "has_smoke": ["Smoke", "smoke"],
    "has_molotov": ["Molotov", "Incendiary", "molotov", "incgrenade"],
    "has_decoy": ["Decoy", "decoy"],
}

# state feature names, in order
SELF_STATE = [
    "x", "y", "z", "vx", "vy", "vz",
    "pitch_sin", "pitch_cos", "yaw_sin", "yaw_cos",
    "health", "armor", "helmet", "defuser",
    "duck_amount", "walking", "airborne", "scoped",
]
ENEMY_FEATS = ["dx", "dy", "dz", "dist", "brg_sin", "brg_cos",
               "health", "alive", "team", "in_fov", "rel_vx", "rel_vy"]


def state_feature_names() -> list[str]:
    names = list(SELF_STATE)
    names += [f"wpn_{c}" for c in WEAPON_CATS]
    names += list(GRENADE_KEYWORDS.keys())
    for i in range(MAX_ENEMIES):
        names += [f"e{i}_{f}" for f in ENEMY_FEATS]
    return names


STATE_DIM = len(state_feature_names())  # 18 + 8 + 5 + 60 = 91
SEQ_DIM = STATE_DIM + ACTION_DIM        # 106 (state+action per history step)


def wrap_deg(a):
    return (a + 180.0) % 360.0 - 180.0


def weapon_cat(name: str) -> str:
    n = str(name).strip().lower()
    if n.startswith("weapon_"):  # designer names from some parsers
        n = n[len("weapon_"):]
    if n in WEAPON_MAP:
        return WEAPON_MAP[n]
    # skin variants (knife_m9_bayonet, knife_karambit, ...) and other
    # knife-family designer names that the exact table cannot enumerate
    if n.startswith("knife") or "bayonet" in n:
        return "knife"
    return "other"


def inventory_flags(inv) -> dict:
    s = " | ".join(str(x) for x in (inv or [])).lower()
    return {k: int(any(kw.lower() in s for kw in kws))
            for k, kws in GRENADE_KEYWORDS.items()}

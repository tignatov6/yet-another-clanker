# Проверка данных в демо CS2 и TF2 — реальные файлы

Дата: 2026-12-28. Всё проверено на живых файлах, скачанных из открытых источников.

## Проверенные файлы

| Файл | Игра | Тип | Размер | Билд/патч | Источник |
|---|---|---|---|---|---|
| `cs2_hltv_inferno.dem` | CS2 | GOTV (турнир, 9z vs Parivision, XSE Pro League Guangzhou 2026) | 539 МБ | patch 14167 (сервер Perfect World) | github.com/pnxenopoulos/awpy-fixtures |
| `cs2_valve_mirage.dem` | CS2 | GOTV (матчмейкинг, de_mirage, 13:0) | 84 МБ | build 10847 | github.com/pnxenopoulos/awpy-fixtures |
| `tf2_koth_bagel.dem` | TF2 | SourceTV (koth_bagel_rc10, 17 дек 2026) | 45 МБ | — | demos.tf (id 1548741) |
| `process-6v6.dem` | TF2 | SourceTV (cp_process_f12, 6v6, анонимный) | 72 МБ | — | релиз tf-demo-parser-cpp test-data-2 |

Инструменты: `demoparser2` + `awpy` (Python), `libtfdemo/tfdemo` 1.3.0 (C++).

---

## CS2 — что реально извлекается

### Прямо из файла (GOTV, все 10 игроков)

**Ввод (usercmd, `svc_UserCmds`)** — работает и в старом, и в свежем демо:
- `usercmd_buttonstate_1/2/3` (удерживаемые/нажатые/отпущенные биты), `buttons` и маски `FORWARD/LEFT/RIGHT/BACK/FIRE/RIGHTCLICK/RELOAD/USE/ZOOM/WALK` (из pawn),
- `usercmd_viewangle_x/y/z`, `usercmd_forward_move`, `usercmd_left_move`, `usercmd_mouse_dx/dy`, `usercmd_consumed_server_angle_changes`,
- `usercmd_subtick_moves` — субтиковые шаги: `when`, `button`, `pressed`, `analog_forward/left`, `pitch_delta`, `yaw_delta` (в свежем демо 760 непустых на 10000 тиков в боевом диапазоне).

Замер по всему свежему матчу (230 435 тиков):
- `usercmd_buttonstate_1`: 1 696 092 изменений,
- `usercmd_forward_move`: 987 722, `usercmd_left_move`: 1 007 552,
- `usercmd_mouse_dx`: 769 612, `usercmd_viewangle_y`: 2 044 053,
- `buttons` (pawn): 1 947 508 изменений.

То есть **ввод не «застревает» после перехода на delta_data (build 10896+)**: декодирование demoparser2 работает (проверено на патче 14167).

**Состояние (по тикам):** X/Y/Z, velocity, pitch/yaw, health, броня/шлем/дефьюзер, деньги, инвентарь, активное оружие, патроны, гранаты, бомба, команда, `duck_amount`, `is_walking`, `is_airborne`, `is_blinded`, `flash_duration`.

**События (44 типа):** `player_death` (133), `player_hurt` (635), `weapon_fire` (3947), `player_footstep`, `bomb_planted`, `player_blind`, `weapon_zoom/reload`, `item_equip/pickup`, `chat_message`, раунды, гранаты (`smoke/flash/he/inferno_detonate`), `other_death`.

**Субтиковая балистика:** в старом Valve-демо есть `bullet_damage`, `player_bullet_hit`, `fire_bullets` (с `attack_tick_frac`, `inaccuracy`); в свежем турнирном демо `bullet_damage`/`player_bullet_hit` = 0 строк, но `fire_bullets` = 3182 строки. То есть набор субтиковых событий зависит от сервера/типа записи.

### Косвенно (считается из прямых)
- Направление стрельбы: углы + `fire_bullets`/`bullet_damage` + hitgroup.
- TTD/TTK, время реакции, видимость (LOS) — по геометрии карты.
- Намерения/экономика/трейды/клатчи — awpy считает из kills/damages/rounds (проверено: 133 kills, 635 damages, 23 раунда).
- `awpy.snapshots()`: 40 полей на игрока (inventory, флешки, деньги, состояния).

### Ограничения CS2
- `usercmd_weaponselect` в demoparser2 не отдаётся (KeyError) — нужен другой парсер/поле.
- События `player_hurt`/`weapon_fire` отсутствуют в GOTV-демо, записанных после патча 1.41.9.3 (build 14193) — проверять каждое демо.
- В GOTV нет тумана войны: полное состояние всех игроков; честное наблюдение строить самому.
- Старые демо (build < 10896) содержат `bullet_damage`/`player_bullet_hit`, новые турнирные — не обязательно.

---

## TF2 — что реально извлекается

### Прямо из файла (SourceTV)
- **Состояние всех игроков:** origin (не-local — точность 1/32 юнита), `m_angEyeAngles[0/1]` (углы, дискретные), `m_vecVelocity[0..2]` (заполнено), `m_iHealth`, `m_iClass`, `m_iTeamNum`, `m_lifeState`, `m_hActiveWeapon`, патроны, убер/заряды, статы (kills/deaths/damage/headshots/backstabs).
- **Состояние мира:** постройки, снаряды, контрольные точки, тележка, милстоуны.
- **События (богатые):** `player_hurt` (2111), `player_death` (163), `rocket_jump`, `sticky_jump`, `controlpoint_captured`, `player_chargedeployed` (убер), `arrow_impact`, `weapon_equipped`, регенерации и т.д.
- **Медиа:** чат (`SayText2` и др.), звуки, голос (`VoiceData` — 228 сообщений), конвары.
- Тикрейт: 66.67 Гц (`tick_interval 0.015`), 68 199 тиков, 68 195 фреймов.

### Чего в STV нет
- **Кнопок/ввода.** В списке сетевых сообщений STV-демо (проверено на двух файлах) **нет ни одного user command**. В классе `CTFPlayer` (885 полей) нет полей кнопок; есть только производные флаги: `m_bDucked`, `m_bDucking`, `m_bInDuckJump`, `m_bJumping`, `m_nAirDucked`, `m_flNextAttack`, `m_flFirstPrimaryAttack`.
- Точного вектора движения (WASD), дельт мыши, моментов нажатий.

### Косвенно (производные)
- Прыжок/присед — из `m_bJumping`/`m_bDucked`/`m_flJumpTime`.
- Направление взгляда — из `m_angEyeAngles` (но грубее, 11 бит).
- Стрельба — из спавна снарядов, `m_flNextAttack`, урона; для пуль — из `player_hurt`.
- Скорость — из `m_vecVelocity` (реплицируется!) или из дельт позиции.
- Намерения/стратегия — из позиций, захватов, построек, уберов.

### POV-демо (для сравнения)
Публичные POV-демо TF2 в demos.tf не отдаются (старые записи без URL). По документации Source 1 (`css-demo-parser`: client vs SourceTV) и разборам на том же движке: **в POV есть `dem_usercmd`** — кнопки, углы, forward/side/up move, mousedx/dy, weaponselect. Но POV содержит только PVS записывающего игрока и одного игрока.

### Ограничения TF2
- Чистый behavioral cloning по вводу в STV невозможен.
- Обходные пути: (а) POV-демо игроков; (б) свой сервер + `sm-tf2-demo-add-data` (дозапись ввода в STV); (в) обучение «state→state» с восстановлением действий эвристиками.
- Старые демо могут не открываться на новых патчах.

---

## Вывод

| Задача | CS2 | TF2 STV |
|---|---|---|
| Чистое имитационное обучение ввода | ✅ реально | ❌ |
| Полное состояние всех игроков | ✅ | ✅ |
| Субтики ввода | ✅ (usercmd_subtick_moves) | ❌ |
| События урона/стрельбы | ✅ (зависит от патча/сервера) | ✅ |
| Свой датасет с вводом | ✅ (GOTV из HLTV) | ⚠️ только через POV или дозапись на своём сервере |

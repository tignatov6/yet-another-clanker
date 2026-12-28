# Серверный плагин yet-another-clanker

Плагин для CS2 dedicated server + локальный Python-инференс. Модель,
обученная офлайн на HLTV-демо (см. корневой README), предсказывает
следующие 20 тиков действий игрока; плагин собирает состояние игроков
каждый тик сервера, отправляет его в sidecar-процесс и (в режимах
`angles`/`buttons`) управляет ботами этими предсказаниями.

```
CS2 DS ──CounterStrikeSharp plugin (csssharp/)──UDP 127.0.0.1:27077──┐
        ◀── predicted [20×15] per player ───────────────────────────┘
                        plugin/inference_server.py (numpy, модель внутри)
```

## Файлы

| файл | что это |
|---|---|
| `csssharp/ClankerPlugin.cs` | серверный плагин (CounterStrikeSharp, C#) |
| `csssharp/ClankerPlugin.csproj` | сборка плагина (`dotnet build`) |
| `inference_server.py` | sidecar: история, признаки, инференс (UDP + TCP/JSON) |
| `features.py` | построение 91 признака и 15-мерных действий точно как в обучении |
| `protocol.py` | бинарный протокол v1 плагин↔sidecar |
| `export_weights.py` | экспорт `model.pt` → `clanker_gru.npz` (чистый numpy) |
| `clanker_gru.npz` | экспортированные веса финальной GRU (484 КБ) |
| `sim_client.py` | симулятор клиента: проверка без CS2 |
| `clanker.cfg.example` | пример конфига сервера |

## Быстрый старт (проверка без игры)

```bash
pip install numpy
python plugin/inference_server.py --weights plugin/clanker_gru.npz --selftest
python plugin/inference_server.py --weights plugin/clanker_gru.npz &   # sidecar
python plugin/sim_client.py --transport udp --ticks 40                # синтетический клиент
python plugin/sim_client.py --transport direct --ticks 40             # без сети
```

## Режимы плагина

| режим | поведение |
|---|---|
| `shadow` (default) | не вмешивается; предсказания выводятся в чат игроку из `css_yca_watch <slot>` |
| `angles` | углы обзора ботов следуют предсказанным `d_pitch/d_yaw` |
| `buttons` | angles + экспериментальная запись button-state из предсказанных вероятностей кнопок |
| `off` | плагин ничего не отправляет |

Команды: `!yca_mode`, `!yca_watch`, `!yca_status`, `!yca_leftsign`,
`!yca_threshold`, `!yca_help` (в чате; из консоли сервера — `css_yca_*`).

### Честное ограничение про управление ботами

В CounterStrikeSharp нет хука usercmd, поэтому полноценно подменить
команду бота (forwardmove/sidemove/buttons как в настоящем usercmd)
нельзя штатным API: режим `angles` двигает только углы, режим `buttons`
пишет button-state pawn'а, который серверная bot-AI может перезаписать
в том же тике. Для тренировки «бот играет предсказаниями» этого
достаточно, чтобы увидеть след взгляда модели; для полного контроля
нужен detour usercmd (DHook) — вне scope этого плагина.

### Приближения при сборе состояния (важно)

CounterStrikeSharp не отдаёт сырой usercmd. Плагин берёт:

* углы — `pawn.EyeAngles` (≈ usercmd viewangles тика);
* кнопки — `controller.Buttons` (текущий button-state);
* `forward/left_move` — выводятся из кнопок FORWARD/BACK/MOVELEFT/
  MOVERIGHT в {-1,0,1} (в обучении это были настоящие usercmd move);
  если стрейф выглядит зеркальным — `!yca_leftsign -1`;
* `is_walking` — `pawn.IsWalking`, как в обучении.

## Раскладка признаков (legacy!)

Шipped-чекпойнт обучен со старыми багами раскладки (см.
`../docs/AUDIT_RU.md`): плагин по умолчанию использует
`layout="legacy"` и повторяет их бит-в-бит. Для переобученной на
исправленном `src/build_dataset.py` модели: `--layout fixed`.

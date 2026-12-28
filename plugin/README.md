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
| `full` | полное управление ботами: detour `PlayerRunCommand`, переписывает usercmd бота (углы, оси движения, кнопки) до того, как его съест движок |
| `off` | плагин ничего не отправляет |

Команды: `!yca_mode`, `!yca_watch`, `!yca_status`, `!yca_leftsign`,
`!yca_threshold`, `!yca_help` (в чате; из консоли сервера — `css_yca_*`).

### Управление ботами: angles / buttons / full

В CounterStrikeSharp нет штатного хука usercmd, поэтому режимы растут
по надёжности так:

* `angles` — двигает только углы обзора бота (пишет `pawn.EyeAngles`).
* `buttons` — angles + запись button-state pawn'а. Серверная bot-AI
  может перезаписать её в том же тике — педагогический, но хрупкий путь.
* `full` — **полное управление**. Плагин ставит PRE-detour на виртуальную
  `CCSPlayer_MovementServices::PlayerRunCommand(services, cmd)` (vtable
  idx 26 на Linux / 25 на Windows) и переписывает команду бота до того,
  как движок её выполнит: view angles (базовые + все записи
  input_history), аналоговые `forwardmove`/`leftmove`, все три плоскости
  кнопок (held/changed/released + protobuf-зеркало), очистку subtick
  pitch/yaw и mouse-дельт. Приём и индекс — как в референсном
  Metamod-проекте XBribo/CS2-Bot-Controller; офсеты полей protobuf-команды
  сняты пробником по сгенерированным protobuf-3.21.8 классам s2sdk и
  сверены с host-раскладкой `PlayerCommand` (144 байта на Linux).

Честные ограничения `full`:

* **Только Linux x64.** На Windows раскладка `PlayerCommand` — 152 байта,
  а офсеты MSVC-protobuf не верифицированы, поэтому хук там не ставится,
  и `full` автоматически ведёт себя как `buttons` (в `!yca_status`:
  `full_hook=off`). На Linux в логе — `PlayerRunCommand hook installed`.
* **Только боты.** Команда применяется лишь если movement-services бота
  есть в карте slot'ов (перестраивается каждый тик); люди и неизвестные
  pawn'ы не трогаются никогда. Если свежего предсказания нет (очередь
  пуста), бот исполняет свою собственную команду.
* **Офсеты могут уехать после обновления игры.** Перед первым запуском
  на живом сервере проверьте `full` на локальном (см.
  `../docs/INSTALL_PLUGIN_RU.md`): при сдвинувшейся раскладке указатели
  пройдут sanity-проверки не всегда, и цена ошибки — падение сервера.
  По умолчанию плагин стартует в `shadow`, т.е. хук безвреден, пока вы
  сами не включите `full`.
* Обратная связь по осям движения в sidecar всё ещё выводится плагином
  из кнопок ({-1,0,1}), а не из записанного аналогового `forwardmove`
  (CCS# не отдаёт сырой usercmd) — непрерывные оси видит движок, модель
  видит смоделированные кнопками; углы же синхронизируются в pawn сразу.
* На записи кнопок `full` различает только биты модели (шаги 4–14);
  остальные биты команды бота сохраняются как есть.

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

# Установка серверного плагина: на сервер и в обычную игру

Две вещи, которые нужно понять сразу:

1. **CS2 не загружает плагины в обычный клиент.** Ни Metamod, ни
   CounterStrikeSharp в клиентском процессе нет и не будет — игра
   защищена VAC. Поэтому «плагин в обычной игре» делается одним из
   двух легальных способов (оба ниже): локальный dedicated server на
   своём компьютере (выглядит как обычная тренировка с ботами, отдельного
   арендованного сервера не нужно) или запись демо в офлайн-практике +
   офлайн-анализ предсказаний.
2. **Ничего не инжектится в клиент.** Плагин ставится только на сервер,
   который вы сами запускаете. На чужих серверах и в матчмейкинге
   плагин не работает и не нужен; любые «инжекторы в клиент» — риск
   VAC-бана, не делайте так.

Архитектура:

```
ваш CS2 (клиент) ──connect──▶ ваш локальный CS2DS ──Metamod──CounterStrikeSharp plugin
                                    │ UDP 127.0.0.1:27077 (только localhost)
                                    ▼
                        python plugin/inference_server.py  (numpy, веса plugin/clanker_gru.npz)
```

---

## Способ А. Локальный dedicated server на своём ПК (рекомендуется)

Сервер и клиент на одной машине — отдельный сервер не нужен, трафик
идёт по loopback. Требования: ~35 ГБ места под CS2DS, Python 3.10+,
.NET SDK 10 для сборки плагина (или соберите DLL один раз и копируйте).

### А.1. Поставить CS2 dedicated server (SteamCMD)

```bat
:: Windows (steamcmd в отдельной папке, например C:\steamcmd)
steamcmd.exe +force_install_dir C:\cs2ds +login anonymous +app_update 730 validate +quit
:: Linux: выходной путь тот же логический layout (game/bin/...), ниже пути для Windows, для Linux замените .exe→cs2 и \ → /
```

Запуск (пример для тренировки на Inferno с ботами):

```bat
:: game\bin\win64\cs2.exe
cs2.exe -dedicated -console -usercon -ip 127.0.0.1 -port 27015 ^
  -game csgo +game_type 0 +game_mode 1 +map de_inferno ^
  +maxplayers 10 +exec clanker_practice
```

`cfg/clanker_practice.cfg` в `game\csgo\cfg\` (пример):

```
hostname "clanker local practice"
sv_cheats 1
mp_warmuptime 0
mp_freeze_time 0
mp_buy_anywhere 1
mp_buytime 9999
bot_quota 9
bot_add
exec clanker
```

`clanker.cfg` — из `plugin/clanker.cfg.example` этого репозитория
(переименуйте, положите в `game\csgo\cfg\`).

### А.2. Metamod:Source

1. Скачайте сборку Metamod:Source **2.0 для CS2** (страница загрузок
   metamodsource.net, ветка CS2).
2. Распакуйте архив в `game\csgo\` (создадутся `addons\metamod\...`).
3. Создайте `game\csgo\addons\metamod.vdf` с точным текстом:

```
"Metamod plugin"
{
	"file"	"addons/metamod/bin/win64/metamod.64.dll"
}
```

(Linux: `addons/metamod/bin/linuxsteamrt64/metamod.so`.)

Проверка: в консоли сервера `meta version` должен ответить версией,
`meta list` — пустым списком плагинов metamod-уровня (пока нормально).

### А.3. CounterStrikeSharp

1. Скачайте релиз с GitHub: `roflmuffin/CounterStrikeSharp`
   (Releases → последний архив под вашу ОС — Windows или Linux).
2. Распакуйте в `game\csgo\addons\counterstrikesharp\` (структура из архива).
3. Проверка: в консоли сервера `css_plugins list` — список без ошибок
   (стандартный плагин `AimBot` может присутствовать — он не мешает;
   при желании отключите его, чтобы не мешал ботам).

### А.4. Собрать и поставить плагин clanker

Нужен .NET SDK 10 (https://dotnet.microsoft.com/download): 

```bash
git clone <этот репозиторий> yet-another-clanker   # если ещё не сделан
cd yet-another-clanker
dotnet build plugin/csssharp -c Release
# результат: plugin/csssharp/bin/Release/net10.0/ClankerPlugin.dll
```

Скопируйте DLL в `game\csgo\addons\counterstrikesharp\plugins\ClankerPlugin\`
(создайте папку). Перезапустите сервер или выполните в консоли
`css_plugins reload`. В логе должно появиться:

```
[clanker] loaded, mode=shadow, sidecar=127.0.0.1:27077
```

### А.5. Запустить Python-инференс (sidecar)

На той же машине, в отдельном терминале (не закрывать):

```bash
pip install numpy        # или: pip install -r plugin/requirements.txt
python plugin/inference_server.py --weights plugin/clanker_gru.npz
```

Должны появиться строки `backend=NumpyBackend ... layout=legacy` и
`UDP listening on 127.0.0.1:27077`. Torch не нужен: веса экспортированы
в `clanker_gru.npz` (переэкспорт после переобучения:
`python plugin/export_weights.py runs/<tag>/model.pt`).

Проверка без игры (в другом терминале):

```bash
python plugin/sim_client.py --transport udp --ticks 40
```

Должно напечатать предсказания и `OK transport=udp ...`.

### А.6. Играть

1. В клиенте CS2: консоль (`~`, включить в настройках) →
   `connect 127.0.0.1:27015`
2. Вы в игре с 9 ботами. В чат: `!yca_watch 1` — ближайшие предсказания
   бота/игрока со слотом 1 будут падать в чат каждые ~0.5 с (режим
   shadow по умолчанию).
3. `!yca_mode angles` — боты начинают смотреть туда, куда предсказывает
   модель. `!yca_mode buttons` — плюс кнопки (экспериментально, bot-AI
   может перебивать; детали в `plugin/README.md`).
   `!yca_mode full` — полное управление ботами: плагин переписывает их
   usercmd (углы, аналоговое движение, все кнопки) через detour
   `PlayerRunCommand` — боты реально ходят и стреляют предсказаниями.
   Только Linux-сервер и только боты; на Windows режим сам откатывается
   к `buttons`. `!yca_status` покажет `full_hook=on/off`. ⚠️ Первый раз
   включайте `full` только на локальном сервере: офсеты команды могут
   уехать после обновления игры, и тогда сервер упадёт.
4. `!yca_status` — режим, свежесть ответов sidecar. `reply_age_s=-1`
   → sidecar не запущен или порт занят.

Остановка: `!yca_mode off`, закрыть sidecar (Ctrl+C), остановить сервер.

### А.7. Если предсказания «зеркальные» по стрейфу

`forward/left_move` плагин вынуждено выводит из кнопок (у CCS# нет
usercmd). Если стрейф выглядит наоборот: `!yca_leftsign -1`.

---

## Способ Б. Обычная игра без сервера (офлайн-демо)

Самый простой способ «попробовать в тренировке» без всякого сервера:

1. В обычном CS2: **Practice with bots / офлайн с ботами**, карта de_inferno.
2. В консоли перед игрой: `record clanker_test` (запись демо GOTV своей
   практики). После сессии: `stop`.
3. Выйти из игры, в репозитории:

```bash
pip install -r requirements.txt
python -m src.extract --demo clanker_test.dem --out data/raw/clanker_test
python -m src.build_dataset --raw data/raw/clanker_test \
    --out data/ds_clanker_test --stride 6 --layout legacy
python -m src.predict_demo --data data/ds_clanker_test \
    --model runs/final_gru_h20_full/model.pt \
    --out results/predict_clanker_test.csv \
    --metrics-out results/predict_clanker_test.json
```

⚠️ `--layout legacy` обязателен для shipped-чекпойнта (он обучен на
легаси-раскладке; `predict_demo` предупредит при несоответствии).

Что смотреть:

* `predict_clanker_test.json` — MAE модели vs persistence на **вашей**
  практике. Учтите вывод из README: на внешнем Mirage-демо модель не
  переносится, а на свежем Inferno-демо лучше persistence на углах и
  хуже на движении — на вашей практике картина может быть любой.
* `predict_clanker_test.csv` — по каждой строке предсказание vs факт
  (`pred_d_yaw` против `act_d_yaw` и т.д.), можно построить графики
  (pandas/matplotlib) и посмотреть, где модель «предвосхищает» ваши
  повороты мыши.

Синхронный оверлей поверх `playdemo` не делается специально: рассинхрон
воспроизведения и ручное сравнение CSV честнее и не требуют инжектов.

---

## Безопасность и VAC (коротко)

* Способ А: всё на вашем сервере; клиент не модифицируется. На
  **собственном офлайн/локальном сервере** это штатный путь. Не ставьте
  плагин на публичные VAC-серверы и не используйте его в матчмейкинге —
  там сервер не ваш, команды `css_yca_*` не сработают, а попытки
  что-то подмешать в клиент = VAC-бан. Играйте только локально.
* Способ Б: чистый офлайн, демо записывает сама игра.

## Troubleshooting

| симптом | что проверить |
|---|---|
| `css_yca_status` → `reply_age_s=-1` | sidecar не запущен; порт 27077 занят (другой процесс); плагин собран со старым портом — порт зашит 27077 |
| в консоли сервера нет `[clanker] loaded` | `css_plugins list` — ошибки загрузки DLL; версия .NET на сервере (CSS требует свой runtime из релиза, не системный); версия API в csproj vs установленный CSS — пересоберите с той же версией пакета |
| `meta version` не работает | не тот `metamod.vdf` (путь win64/linux), Metamod не для CS2, архив распаковали не в `game\csgo` |
| `css_plugins` нет команды | CounterStrikeSharp не встал: проверьте `addons\counterstrikesharp\` и вывод при старте сервера |
| предсказания есть, но боты не поворачиваются в `angles` | слот бота не распознан как `IsBot` (вы играете за бота?); `!yca_status` — очередь пуста → sidecar отвечает редко (CPU); смотрите логи sidecar |
| всё предсказывается зеркально по A/D | `!yca_leftsign -1` |
|assistant to=self28 | «нет файла dataset» в predict_demo | не передан `--layout legacy` при build или `--raw` для сборки; `predict_demo` сам предупредит о layout |
| ошибки pip / нет torch на сервере | sidecar на `.npz` требует только numpy — torch нужен лишь для переобучения/экспорта |

## Linux в двух словах

Пути аналогичны: `game/bin/linuxsteamrt64/cs2 -dedicated ...`,
`metamod.so`, сборка плагина и sidecar те же. UFW/iptables для loopback
настраивать не надо.

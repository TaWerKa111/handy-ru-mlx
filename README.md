# handy-ru-mlx

[![macOS 13+ Apple Silicon](https://img.shields.io/badge/macOS-Apple%20Silicon-black?style=flat-square&logo=apple)](https://github.com/dadg-tech/handy-ru-mlx)
[![MLX](https://img.shields.io/badge/MLX-Qwen3--4B-blue?style=flat-square)](https://github.com/ml-explore/mlx)
[![ASR](https://img.shields.io/badge/ASR-GigaAM--v2-purple?style=flat-square)](https://github.com/dadg-tech/handy-ru-mlx)
[![License](https://img.shields.io/badge/License-MIT-green?style=flat-square)](./LICENSE)
[![Discussions](https://img.shields.io/badge/GitHub-Discussions-9cff48?style=flat-square&logo=github&logoColor=black)](https://github.com/dadg-tech/handy-ru-mlx/discussions)
[![Support via Tribute](https://img.shields.io/badge/Support-Tribute-22b8ff?style=flat-square&logo=telegram&logoColor=white)](https://web.tribute.tg/d/WNc)

> **Бесплатно, 100% локально и с открытым кодом — берите и пользуйтесь!** Всё работает прямо на вашем Mac без облака и подписок. Вопросы и идеи — в [Discussions](https://github.com/dadg-tech/handy-ru-mlx/discussions).

100% локальный голосовой ввод для русскоязычных разработчиков на **macOS (Apple Silicon)**: **[Handy](https://handy.computer/) + GigaAM-Multilingual-v2 + быстрый локальный Qwen3-4B MLX редактор + словарь IT-терминов**.

> Fully offline Russian/English developer dictation kit for Apple Silicon Macs: Handy ASR (`GigaAM-Multilingual-v2`) + deterministic RU→IT terminology hook + speculative MLX `Qwen3-4B-Instruct-4bit` post-processing server with a strict anti-hallucination guard.

![handy-ru-mlx demo](./assets/demo.gif)

## Зачем это нужно

Обычное распознавание речи на русском плохо справляется с разработческим сленгом (*«смержи пул реквест в дев»*, *«подними докер компоуз»*, *«ворктри»*, *«тайп скрипт»*), а облачные LLM для постобработки добавляют задержку и отправляют диктовку наружу.

Этот набор решает обе проблемы локально:

1. **Быстрый ASR на Metal (`GigaAM-Multilingual-v2`)** — отлично понимает русскую речь вперемешку с английскими словами (~50x быстрее реального времени на Apple Silicon).
2. **Детерминированный хук транскрибации (`hooks/transcription` + `hooks/ru.json`)** — срабатывает мгновенно:
   - защищает от порчи блоки кода, URL, пути (`/path/to/file`), email и имена файлов;
   - чистит паузы и слова-паразиты (`эээ`, `ммм`, `хм`);
   - приводит >150 IT-терминов и разработческих формулировок к аккуратному виду (`pull request`, `GitHub Actions`, `worktree`, `Docker Compose`, `Kubernetes`, `TypeScript`, `MCP` и т.д.);
   - поддерживает персональные правила замен (`hooks/personal.py` + `hooks/personal.json`) со встроенным фильтром секретов и защитой от циклов.
3. **Ультрабыстрый локальный MLX-редактор (`local-editor/`)** на `Qwen3-4B-Instruct-2507-4bit`:
   - **Pre-cached KV-prefix + lookup speculative drafting (`fastcore.py`)** — системный промпт прогрет в KV-кэше заранее, а совпадающие фрагменты текста диктовки верифицируются батчами по 6 токенов;
   - **Жёсткий предохранитель (`guard.py`)** — гарантирует, что модель не переврёт смысл, не выкинет отрицания (`не`, `нет`, `без`), не сломает числа/URL/пути и не начнёт отвечать на вопрос вместо его редактуры (при любом подозрении возвращается исходный текст);
   - **Автовыгрузка из памяти** — освобождает Unified Memory через 30 минут простоя;
   - **Опциональные эндпоинты** `/voice/prompt` (стриминговый рерайтер промптов в режимах `clear` и `expert`) и `/voice/route` (быстрая локальная классификация задач).

## Архитектура

```text
Microphone -> Handy.app (GigaAM-Multilingual-v2 on Metal)
                 │
                 ├─▶ hooks/transcription (ru.json + personal.json + filler cleanup)
                 │
                 └─▶ [optional AI post-process hotkey]
                        http://127.0.0.1:61966/v1/chat/completions
                        (local-editor/server.py -> fastcore.py Qwen3-4B MLX -> guard.py)
```

## Требования

- macOS 13+ на **Apple Silicon** (`arm64`, рекомендуется от 16 ГБ RAM)
- [Homebrew](https://brew.sh/)
- ~3 ГБ свободного места на диске для моделей (`GigaAM-Multilingual-v2` ~827 МБ + `Qwen3-4B-Instruct-2507-4bit` ~2.1 ГБ)

## Установка за 1 команду

```bash
git clone https://github.com/dadg-tech/handy-ru-mlx.git
cd handy-ru-mlx
./install.sh
```

Скрипт:
1. Установит `Handy.app` (`brew install --cask handy`) и `python@3.12` (если ещё не стоят).
2. Скопирует хуки и словарь `ru.json` в `~/Library/Application Support/com.pais.handy/hooks/`.
3. Создаст изолированный `venv` (`editor-env`) с `mlx-lm` и `huggingface-hub`.
4. Сгенерирует случайный локальный Bearer-токен в `LocalEditor/local.json` (`chmod 600`) и пропишет его в `settings_store.json` (сделав бэкап прежнего конфига).
5. Скачает `GigaAM-Multilingual-v2.gguf` и `Qwen3-4B-Instruct-2507-4bit` с HuggingFace.
6. Настроит и запустит `LaunchAgent` (`local.handy.qwen-editor`).

### Флаги `install.sh`

```bash
./install.sh --all-models     # также скачать Nemotron-Fast-Live и Qwen2.5-1.5B-Instruct-4bit
./install.sh --skip-models    # пропустить скачивание моделей (скачать позже через ./scripts/download-models.sh)
./install.sh --keep-settings  # не трогать ваш текущий settings_store.json
./install.sh --skip-brew      # не запускать Homebrew
```

### Последний ручной шаг (ограничение macOS TCC)

Откройте **System Settings → Privacy & Security**:
1. **Microphone** → разрешите `Handy.app`.
2. **Accessibility** → разрешите `Handy.app`.
3. Перезапустите `Handy.app`.

### Горячие клавиши по умолчанию (Push-to-Talk)

Меняются в любой момент в настройках Handy:
- **Right Command (`cmdright`)** — мгновенная диктовка + хук IT-словаря
- **Left Ctrl + Left Option (`ctrlleft+optionleft`)** — диктовка + локальная редактура через `Qwen3-4B MLX`

## Персональный словарь замен

Можно добавлять собственные замены через `hooks/personal.py` (защищено от случайного сохранения паролей, токенов и опасных глаголов):

```bash
echo '{"op":"approve","a":"графана","b":"Grafana"}' | python3 "$HOME/Library/Application Support/com.pais.handy/hooks/personal.py"
```

## Проверка работы локального MLX-сервера

```bash
TOKEN=$(python3 -c 'import json, pathlib; print(json.loads((pathlib.Path.home()/"Library/Application Support/com.pais.handy/LocalEditor/local.json").read_text())["token"])')
curl -H "Authorization: Bearer $TOKEN" http://127.0.0.1:61966/status
```

## Удаление автозапуска

```bash
./uninstall.sh
```

## См. также

- **[macos-dev-dotfiles](https://github.com/dadg-tech/macos-dev-dotfiles)** — разработческая среда macOS Apple Silicon (`Brewfile`, `Ghostty`, `Zsh`, `Git` + `delta`/`difftastic`, `Atuin`, `Neovim`).

## Лицензия

[MIT](LICENSE)

---

## Другие проекты DADG Labs

- [LocalLLMBar](https://github.com/dadg-tech/LocalLLMBar) — Мониторинг и выгрузка локальных моделей на Apple Silicon
- [MicPin (SteadyMic)](https://github.com/TaWerKa111/MicPin) — Фиксация выбранного микрофона при подключении AirPods
- [local-kb](https://github.com/dadg-tech/local-kb) — Локальная база знаний для агентов разработки
- [sync-harnesses](https://github.com/dadg-tech/sync-harnesses) — Синхронизация правил и настроек MCP для агентов
- [Check-in MCP](https://github.com/dadg-tech/checkin-mcp) — Доступ на чтение к гаражу Check-in через MCP
- [Корзина](https://github.com/dadg-tech/vkusvill-codex-marketplace) — Списки продуктов и сравнение магазинов в Codex

[Все проекты DADG Labs](https://dadg-tech.github.io)

## Поддержать проект

Проект полностью бесплатный и открытый — пользуйтесь на здоровье, форкайте и делитесь с коллегами.

Если голосовой ввод экономит вам время каждый день, буду рад поддержке на кофе через **[Tribute](https://web.tribute.tg/d/WNc)** ([открыть в Telegram](https://t.me/tribute/app?startapp=dWNc)) ☕

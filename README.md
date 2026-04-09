# graph-intent-experiments

Отдельный репозиторий для ревью: скрипты сравнения классификации интентов на **фиксированном графе** (датасет `voorhs/d2g_generated`, индекс **245**) — **tool-suggest (AutoIntent)**, **LLM baseline**, **PydanticAI ReAct-агент** с tool `classify_intent`.

Исходники скопированы из ветки разработки `dialog2graph` в виде `examples/tool_suggest_graph_intents/`. Сама библиотека `dialog2graph` сюда **не дублируется**: она подключается как зависимость.

## Структура

- `examples/tool_suggest_graph_intents/` — все скрипты (в т.ч. `eval_react_agent_on_dataset_245.py`).
- `pyproject.toml` — зависимости и ссылка на локальный `../dialog2graph`.

## Требования

- Python **3.13**
- Рядом с этой папкой должен лежать checkout **`dialog2graph`** (форк с вашими изменениями: `intent_classification`, и т.д.):

```text
  parent/
    dialog2graph/          # git clone вашего форка
    graph-intent-experiments/   # этот репозиторий
```

## Установка (uv)

```bash
cd graph-intent-experiments
uv venv
uv sync
uv sync --extra toolsuggest
```

Скопируйте `.env.example` в `.env` и укажите `OPENAI_API_KEY` (при необходимости `OPENAI_BASE_URL`).

## Запуск (как вы просили)

ReAct + tool-suggest на датасете (граф из кэша HF, без сети):

```bash
set HF_DATASETS_OFFLINE=1
set HF_HUB_OFFLINE=1
uv run python examples/tool_suggest_graph_intents/eval_react_agent_on_dataset_245.py --mode toolsuggest --top-k 3 --hf-offline
```

На Windows PowerShell:

```powershell
$env:HF_DATASETS_OFFLINE="1"; $env:HF_HUB_OFFLINE="1"
uv run python examples/tool_suggest_graph_intents/eval_react_agent_on_dataset_245.py --mode toolsuggest --top-k 3 --hf-offline
```

По умолчанию скрипт ищет `d245_samples.jsonl` сначала в `graph-intent-experiments/data/...`, затем в соседнем `../dialog2graph/data/tool_suggest_graph_intents/`. При необходимости укажите `--data` вручную.

## Публикация на GitHub для ревью

1. Откройте каталог `graph-intent-experiments` (он лежит рядом с вашим `dialog2graph`, путь вида `...\VS code Projects\graph-intent-experiments`).
2. Инициализируйте git и запушьте в **новый** репозиторий (не в клон `dialog2graph`):

   ```bash
   git init
   git add pyproject.toml uv.lock README.md .gitignore .env.example examples/
   git commit -m "Intent experiments: tool-suggest vs LLM vs PydanticAI ReAct"
   git branch -M main
   git remote add origin https://github.com/<YOU>/<NEW-REPO>.git
   git push -u origin main
   ```

   Не коммитьте `.venv/` и `.env` (они в `.gitignore`).

3. Ревьюерам: либо клонировать рядом ваш `dialog2graph` (как сейчас в `[tool.uv.sources]`), либо заменить в `pyproject.toml` блок на установку из Git:

   ```toml
   dialog2graph = { git = "https://github.com/<YOU>/dialog2graph.git", rev = "<commit>" }
   ```

   затем `uv lock` и `uv sync`.

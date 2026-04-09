# graph-intent-experiments

Репозиторий для ревью: сравнение классификации интентов на **фиксированном графе** (датасет `voorhs/d2g_generated`, индекс **245**) — **tool-suggest (AutoIntent)**, **LLM baseline**, **PydanticAI ReAct-агент** с tool `classify_intent`.

## Что внутри

- `dialog2graph/` — **вендоренная** копия пакета `dialog2graph` (включая `intent_classification`, `simulation`, и т.д.). Отдельный checkout рядом **не нужен**: после `uv sync` пакет ставится из этого репозитория.
- `examples/tool_suggest_graph_intents/` — скрипты экспериментов.

## Требования

- Python **3.13**

## Установка (uv)

```bash
cd graph-intent-experiments
uv venv
uv sync
uv sync --extra toolsuggest
```

Скопируйте `.env.example` в `.env` и укажите `OPENAI_API_KEY` (при необходимости `OPENAI_BASE_URL`).

## Датасет `d245_samples.jsonl`

Положите файл в:

`data/tool_suggest_graph_intents/d245_samples.jsonl`

(или укажите путь через `--data`). Без файла скрипты оценки по датасету завершатся ошибкой «No samples».

## Запуск (ReAct + tool-suggest, офлайн HF)

```powershell
$env:HF_DATASETS_OFFLINE="1"; $env:HF_HUB_OFFLINE="1"
uv run python examples/tool_suggest_graph_intents/eval_react_agent_on_dataset_245.py --mode toolsuggest --top-k 3 --hf-offline
```

## Лицензия кода `dialog2graph`

Вендоренный пакет основан на проекте dialog2graph; при публикации сохраняйте совместимость с лицензией исходного репозитория.

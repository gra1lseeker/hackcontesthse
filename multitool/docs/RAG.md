# Что взято из ветки feat/llm-agent-rag

Источник: приватный репозиторий, ветка `origin/feat/llm-agent-rag`, коммит `468e389`
(«Add hybrid RAG (95 STAB+CP cards), adaptive wave agent (hack-pack) and CF dataset support»).
Прогон ветки — 38/50; по их же разбору 30 из 38 взломов дают дешёвые слои:
`framework_template`, `wave1_edge` и переиспользование входов на всех решениях.

## Перенесено в наш проект

| Что | Куда | Зачем |
|---|---|---|
| `rag.py` — BM25 + CodeAST + ключевые слова + MMR | `work/agent/rag.py` | подсказки-гипотезы вместо слепой генерации |
| `knowledge/stab_51.jsonl`, `knowledge/cp_bugs.jsonl` — 95 карточек | `work/agent/knowledge/` | каталог типовых багов: переполнение, границы, TLE-структуры |
| `prompts.py` — edge, stress, TLE, analyst | `work/agent/prompts.py` | специализированные роли вместо одного универсального адаптера |
| Волновая схема: edge → stress → TLE → аналитик | `work/agent/waves.py` | добор клеток, которые не закрыл планировщик |
| Запуск генераторов с номером варианта | `work/agent/runner.py` | `run(..., args=(variant,))` — генераторы ветки читают `sys.argv[1]` |

## Как это работает у нас

`run_best.py` сначала гоняет наш планировщик с адаптером на 150 входов, затем отдаёт
нерешённые клетки в `waves.collect`: краевые генераторы (16 вариантов), стресс (40),
TLE-генератор по карточкам STAB (6 вариантов на кандидата) и аналитик (до двух раундов
по 10 вариантов). Каждый вход проверяется нашим валидатором и эталоном, затем
переиспользуется на всех оставшихся решениях.

## Что не переносили

- Их sandbox-runner и `hack_runner.py`: у нас свой исполнение и свои лимиты.
- Клиент модели и ретраи: наш `agent/llm.py` уже работает с тем же Qwen.
- Калибратор валидатора и детектор checker: завязаны на их `OracleAgent` и `Plan`;
  перенос потребует отдельного слоя — полезно для закрытых задач финала, но не сейчас.
- Таблицы и `input_table`: у нас структурные шаблоны и ограничения уже закрывают это.

## Запуск

```bash
cd work
python3 run_best.py --tasks 9 --planner-seconds 20 --waves-seconds 40 --out best_out_test
python3 run_best.py --planner-seconds 45 --waves-seconds 75 --out best_out
```

Ключ модели читается из `TEAM_API_KEY` или `~/Downloads/.secrets/participant.token`.

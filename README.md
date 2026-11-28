# Anti-Test MVP

Локальный поиск воспроизводимых контртестов к решениям олимпиадных задач с вводом через stdin и выводом через stdout. Поддерживает Python 3 и C++17. Интерфейс командный. Эвристические агенты работают без сети, токенов и LLM API.

## Запуск

Нужен Linux с пользовательскими пространствами имён, Python 3.11+, Bubblewrap, libseccomp, util-linux и g++. Для Ubuntu или Debian установите системные пакеты и проверьте окружение из корня проекта.

```bash
sudo apt install python3 bubblewrap libseccomp2 util-linux g++
python3 -m antitest doctor
python3 -m unittest discover -s tests -v
```

Найдите контрпример к C++-решению, запишите его в файл и повторите прогон.

```bash
python3 -m antitest search examples/demo.jsonl --task demo/max-negative \
  --counterexample work/witness.in --db work/trace.sqlite --out work/result.json
python3 -m antitest search examples/demo.jsonl --task demo/max-negative \
  --input work/witness.in
python3 -m antitest bench examples/demo.jsonl --max-tests 24 --shrink-steps 6
```

На демо первая команда выдаёт `WA` на входе `1\n-1\n`. Эталоны отвечают `-1`, кандидат печатает `0`. Для своего решения укажите `--candidate-file solution.py` или `--candidate-file solution.cpp`. Можно задать `--max-tests`, `--seconds`, `--shrink-steps` и `--seed`.

## Импорт

| Адаптер | Что переносит |
| --- | --- |
| `codecontests` | Условие, лимиты, публичные и приватные тесты, предложенные генератором тесты, AC и ошибочные посылки Python 3 и C++17 |
| `codecontests-plus` | Условие, лимиты, посылки, C++-валидатор, checker и генератор с аргументами |
| `apps` | Задачи APPS с stdin/stdout, эталоны и тесты. Кандидата можно передать отдельным файлом |
| `mapped` | Произвольные выгрузки CSV/JSON/JSONL с картой полей, например Kaggle или Codeforces |
| `native` | Канонические задачи JSON/JSONL. Объединяет несколько выгрузок, устраняет дубликаты по ID и сообщает о противоречащих друг другу записях |

Parquet поддерживается при установленном `pyarrow`. Исходные выгрузки подаются локальными файлами. В `examples/` лежат небольшие синтетические записи в каждом формате для проверки.

```bash
python3 -m antitest normalize --format codecontests --compare tokens \
  --input examples/codecontests.jsonl --out work/cc.jsonl
python3 -m antitest normalize --format codecontests-plus \
  --input examples/codecontests-plus.jsonl --out work/plus.jsonl
python3 -m antitest normalize --format apps \
  --input examples/apps.jsonl --out work/apps.jsonl
python3 -m antitest normalize --format mapped --source kaggle \
  --input examples/mapped.csv --mapping examples/mapping.json --out work/kaggle.jsonl
python3 -m antitest normalize --format native --input work/cc.jsonl \
  --input work/plus.jsonl --input work/apps.jsonl --input work/kaggle.jsonl \
  --out work/unified.jsonl
python3 -m antitest search work/unified.jsonl --task codecontests-plus/synthetic/add
```

Для CodeContests и APPS задавайте `--compare tokens` только для задач с однозначным ответом и сравнением по токенам. Каноническая схема также поддерживает `exact` и отдельную программу `checker`. Для инструментария, подключающего testlib, передайте локальный заголовок через `--testlib /path/to/testlib.h`. Импортированные команды генератора разбираются на аргументы. Поддерживаются строки с `./gen`, `gen`, `./generator`, `generator` и необязательным суффиксом `> $`.

Схема задачи описана в `antitest/models.py`. В `seeds` хранится источник каждого теста и признак `official`. Выставляйте его для входов с подтверждённой валидностью и достоверными ответами. Для новых тестов можно задать `domain` с формой `int_vector` (сначала `n`, затем `n` чисел) или `int_tuple` (фрагмент фиксированной длины), границами значений и размера, при необходимости `distinct`. Для произвольной грамматики задайте исполняемый `validator` и добавьте примеры входов или `generator`.

## Как работает поиск

1. Оркестратор параллельно запускает Problem Analyst, Code Analyst и Complexity Agent. Они проверяют описание формата и ресурсов, извлекают эвристики из Python AST или признаков в C++ и выбирают очерёдность стратегий.
2. Generator Agent начинает с исходных тестов, затем чередует границы, малый перебор, генерацию со случайным зерном, мутации и стресс-входы. Complexity Agent увеличивает размер входа, если время успешного прогона приблизилось к лимиту.
3. Oracle Agent проверяет валидность входа, получает ожидаемый ответ из подтверждённого теста или эталонов и выполняет проверяемую программу. Для нового входа по умолчанию нужны два разных эталона с согласованными ответами. `--min-references 1` позволяет явно выбрать один эталон.
4. Для найденного расхождения оркестратор повторяет проверку. Для целочисленного домена минимизатор уменьшает массив и значения, заново проверяя валидность и тот же вердикт. История гипотез, генерации и проверок доступна в таблице `events` по `run_id`, если передан `--db`.

Запуски и компиляция идут в Bubblewrap. Фильтр seccomp блокирует создание сетевых сокетов, а решение получает только свой исходник или бинарник, необходимые системные файлы и вход. Запускатель ограничивает память, длительность и объём ввода и вывода. `TLE_LOCAL` означает воспроизводимое превышение локального лимита при успешном запуске эталона на том же входе. `NO_RESULT` означает, что за отведённый бюджет контрпример не подтверждён.

MVP рассчитан на неинтерактивные задачи. Файловый ввод/вывод и вызовы функций в APPS пока вне поддерживаемого формата. Отчёт `bench` показывает долю найденных ошибок, локальные TLE, валидность входов, ложные срабатывания на контролях и медианное время до подтверждения.

## Источники

- Канонические форматы и тестовые группы. [CodeContests](https://github.com/google-deepmind/code_contests/blob/main/contest_problem.proto) · [CodeContests+](https://huggingface.co/datasets/ByteDance-Seed/Code-Contests-Plus) · [APPS](https://huggingface.co/datasets/codeparrot/apps)
- Постановка поиска валидного контрпримера. [REFUTE](https://github.com/falsifiers/REFUTE)
- Контракты генератора, валидатора и checker. [testlib](https://github.com/MikeMirzayanov/testlib)
- Сокращение входа с сохранением расхождения. [Delta Debugging](https://doi.org/10.1109/TSE.2002.1039647)


## Qwen research layer

Optional API-backed research layer. The original heuristic search remains available and does not call an LLM. The research layer uses the contest-provided `Qwen/Qwen3-Coder-Next` endpoint to propose test inputs; the existing sandboxed `OracleAgent` is the only component allowed to mark a counterexample as verified.

Install the optional SDK and set the team key:

```bash
python3 -m pip install openai
export TEAM_API_KEY="..."
# Optional override:
export ANTITEST_API_BASE_URL="https://hack-contest.hse-hack-club.ru/v1"
```

Generate and independently verify teacher proposals:

```bash
python3 -m antitest research generate examples/demo.jsonl \
  --task demo/max-negative --samples 12 --db work/research.sqlite \
  --out work/teacher-run.json
python3 -m antitest research stats --db work/research.sqlite
python3 -m antitest research export --db work/research.sqlite --out work/verified-sft.jsonl
```

Prompt optimization requires tasks explicitly tagged with `metadata.split = "validation"`. For example, normalize a prepared dataset with `--split validation`; keep the final test split untouched and never use it for prompt selection.

```bash
python3 -m antitest normalize --format native --input validation.jsonl \
  --split validation --out work/validation.jsonl
python3 -m antitest research optimize work/validation.jsonl \
  --split validation --variants 4 --samples-per-task 8 \
  --db work/research.sqlite --out work/prompt-eval.json
```

The research database stores prompt versions, teacher attempts, verification results, token usage, and minimized witnesses. Retrieval examples are selected from verified records only. SFT export also contains verified records only; unverified attempts remain available for failure analysis but are never exported as positive targets.

Current limitations: the teacher and test generator use the same Qwen API model under different roles (no separate stronger teacher is configured yet); prompt optimization is an offline validation experiment and can be expensive; no model weights are fine-tuned. The exported chat JSONL is a dataset artifact for a future open-weight student, not an upload to the contest API.

# Anti-Test Agent · ФКН ВШЭ × Avito Start

Агент получает условие, авторское решение и до пяти решений для проверки. На каждую пару он сохраняет один воспроизводимый контртест. В `submission.zip` идут файлы вида `4-1.in` в корне, где `4` — номер задачи, а `1` — номер решения. Поиск работает с Python 3 и C++17, исполнение идёт в изоляции Bubblewrap. Единственная модель в контестном режиме — `Qwen/Qwen3-Coder-Next` на сервере организаторов.

## Быстрый запуск

```bash
python3 -m antitest doctor
python3 -m antitest contest --input examples/contest.json --offline --out-dir work/demo
unzip -l work/demo/submission.zip
```

На демо из архива ожидаются пять контртестов. Команда `doctor` проверяет окружение. Для Debian/Ubuntu зависимости перечислены в разделе «Базовый запуск».

## Боевой запуск

Скачайте официальный клиент и задайте путь к файлу с ключом команды, выданным организаторами.

```bash
curl --fail --silent --show-error \
  https://hack-contest.hse-hack-club.ru/client.py -o client.py
export HACK_TOKEN_FILE="$PWD/.secrets/participant.token"
python3 client.py problems
```

Поиск по всем доступным задачам и сборка архива.

```bash
python3 -m antitest contest --live --client client.py --out-dir work/online
```

Для поиска с автоматической отправкой добавьте `--submit`. Для отправки уже проверенного архива используйте:

```bash
python3 -m antitest contest --upload-existing --submit \
  --client client.py --out-dir work/online
```

Результат отправки сохраняется в `receipt.json`. Статус проверяется командой `python3 client.py status ID`. При повторном запуске используйте отдельную папку для каждого этапа. В той же папке агент продолжает поиск по нерешённым парам и переиспользует контртесты для совпадающих исходников и условий. `--problem 4` ограничивает поиск и текущий ZIP выбранной задачей. Этот параметр можно повторить. Для нового прогона с чистой историей задайте новый `--out-dir`.

Для локальной задачи используйте `--input` с JSON/JSONL по примеру `examples/contest.json`. Для одной задачи можно сохранить выгрузку `python3 client.py problem 4 > problem.json` и подать её с `--input problem.json`. При локальном импорте задавайте явные номера решений 1–5, язык и лимиты. Агент блокирует автоматическую отправку, если номера решений определены только по порядку в списке. Запуск с `--submit` без ключа команды не выполняется.

## Как работает контестный режим

1. Запускает примеры условия и компилирует посылки один раз на задачу.
2. Передаёт Qwen условие, авторский код и оставшиеся решения одним запросом. Модель предлагает короткие входы и параметризованный генератор. Если валидатор не приложен, модель может предложить свой. Агент проверяет его на допустимых и заведомо ошибочных примерах.
3. Один вход проходит валидацию и сравнение со всеми ещё не пройденными посылками. На втором раунде Qwen видит, какие входы оказались недопустимыми, какие не дали расхождения и сколько заняли запуски. Между раундами идут перебор и мутации там, где форма входа или валидатор позволяют их проверить.
4. Кандидат должен повторить ошибку на том же входе. Для целочисленного формата агент пробует сократить контрпример. `TLE_LOCAL` требует известного лимита и успешного авторского решения на том же входе. Для сравнения нестандартного ответа можно передать `checker`.
5. В `witnesses.json` находятся входы и доказательства, а в `report.json` — стратегии, результаты, время и расход токенов. Контртесты, для которых валидность или способ сравнения определила модель, помечены `provisional`. `--trusted-only` исключает их из отправки. Финальный зачёт определяет судья.

Для прогона с меньшим бюджетом установите `--rounds 1 --tests 32 --seconds 60`. Для повторного поиска можно увеличить число раундов и изменить `--seed`. Сравнивайте `--offline`, один и два раунда на одинаковых задачах и в разных каталогах. Количество раундов ограничивает число вызовов Qwen на задачу.

Официальные команды, формат ZIP и квоты описаны в [FAQ организаторов](https://hack-contest.hse-hack-club.ru/help).

## Базовый запуск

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

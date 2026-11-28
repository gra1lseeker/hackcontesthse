# От источника до исполняемой проверки

Все 100 записей из исходной таблицы находятся в `sources.jsonl`. Поля — номер, приоритет, тип, название, URL, предложенное применение. Источник таблицы — `Counterexample_Agent_100_sources.docx`. Таблица содержит библиографию и идеи, часть позиций описывает один проект в разных ролях. Ниже приведены конкретные точки интеграции.

| Основа | Что вошло | Где использовать |
|---|---|---|
| Предыдущий antitest-mvp | HSE client, пакетная проверка пяти решений, бюджет, чекпоинты, C++17/Python, Bubblewrap и testlib | `antitest/contest.py`, `oracle.py`, `runner.py` |
| Предыдущий синтетический набор | Оригинальные кандидаты, корректные контроли, два проверенных формата для графов и запросов на отрезках, их генераторы и сокращения | `data/benchmark.jsonl`, `antitest/structured.py` |
| QuixBugs и Quixey Challenge | Реальные upstream buggy/fixed пары по восьми алгоритмам, stdin-адаптеры и вторые эталоны. Происхождение каждого исходного файла и Git blob SHA сохранены | `data/QuixBugs-provenance.json`, `data/QuixBugs-LICENSE`. [Авторы](https://github.com/jkoppel/QuixBugs) |
| CodeContests | Потоковый импорт публичных и приватных тестов, AC/WA-решений, языка и лимитов. На dev/test видны публичные образцы | `fetch-corpus codecontests`, `normalize --format codecontests`. [Датасет](https://github.com/google-deepmind/code_contests) |
| CodeContests+ | Импорт валидаторов, генераторов, чекеров и решений. Команды генераторов разбираются на аргументы. testlib 0.9.52 включён, Git blob SHA `147f20e605b2dddc103264502b85e44aece6d7c8` | `fetch-corpus codecontests-plus`, `--testlib tools/testlib.h`. [Датасет](https://huggingface.co/datasets/ByteDance-Seed/Code-Contests-Plus) · [testlib](https://github.com/MikeMirzayanov/testlib) |
| APPS | Импорт stdin-задач и эталонов. Загрузчик читает JSONL зафиксированной ревизии. Экспорт APPS часто содержит только правильные программы. Для оценки находящих ошибки стратегий нужны дополнительные кандидаты | `fetch-corpus apps`, `normalize --format apps`. [Датасет](https://huggingface.co/datasets/codeparrot/apps) |
| Codeforces Hacking и Codehacks | Парсер команды и связывание его экспорта с CodeContests/CodeContests+ по паре contest ID + index. Даже исторически успешный хак проходит проверку с конкретным кандидатом перед добавлением в few-shot | `tools/cf-hacks`, `attach-hacks`. [Статья об архиве](https://arxiv.org/abs/2503.23466) · [Архив Figshare](https://doi.org/10.6084/m9.figshare.24773754) |
| CodeHacker и CodeContests-O | Гипотезы о семантической ошибке, конкретный stdin, исполнение, разбор оставшихся решений и следующий раунд. Фиксируются число обращений и расход токенов | `contest.qwen_round` и `learning.enrich`. [CodeHacker](https://aclanthology.org/2026.acl-long.108/) · [CodeContests-O](https://github.com/cai-jianfeng/CodeContests-O) |
| REFUTE, UOJ-Bench | Независимое испытание на способности опровергнуть решение и удержанная выборка. При расширении внешнего бенчмарка нужны отобранные задачи, соответствующие форматы I/O и доверенная проверка результата | Протокол `pipeline`. Полные официальные бенчмарки в поставленный отчёт не входят. [REFUTE](https://arxiv.org/abs/2502.19414) · [UOJ-Bench](https://github.com/hehezhou/UOJ-Bench) |
| QuickCheck, Delta Debugging, Hypothesis | Генерация по контракту, воспроизводимые seed, попытки сокращения с повторным запуском. Библиографические позиции 19, 35 и 36 | `agents.py`, `learning.py`, `contest.minimize` |
| Gemini 4 Carbon | Учитель возвращает JSON по схеме с двумя полями на случай — стратегия и stdin. Статус вызова, лимит ответа и типы полей проверяются. В контур оценки идут только перепроверенные данные train | `gemini-teacher`. [Модель](https://ai.google.dev/gemini-api/docs/models/gemini-4-carbon) · [Interactions API](https://ai.google.dev/api/interactions) · [Structured outputs](https://ai.google.dev/gemini-api/docs/structured-output) |

## Подключить собранные хаки

Для уже имеющегося JSONL начинайте со второй команды. Сопоставление сохраняет эталоны и валидаторы базового набора. При наличии исходника парсер связывает его с посылкой. Импорт добавляет поддерживаемую программу к кандидатам и сохраняет URL происхождения. Поле `test_raw` может содержать программу генератора, поэтому импорт принимает только подтверждённый ручной stdin из `test_input`. Сводка показывает пропущенные строки и задачи без совпадения.

```bash
python3 tools/cf-hacks/cf_hacks.py --contest 1900 --out work/hacks.jsonl
python3 -m antitest attach-hacks work/plus.jsonl --hacks work/hacks.jsonl --out work/plus-with-hacks.jsonl
python3 -m antitest normalize --format native --input data/benchmark.jsonl --input work/plus-with-hacks.jsonl --out work/combined.jsonl
make quality DATA=work/combined.jsonl OUT=work/experiment
```

Figshare — отдельный опубликованный архив. Адаптер `attach-hacks` читает конкретный формат парсера команды. Для независимого CSV/JSONL с тройками условие/кандидат/вход есть `normalize --format mapped` и образец `examples/mapping.json`. При загрузке сохраните происхождение и задайте `metadata.canonical_id` или `metadata.family` для переводов и версий задачи.

## Что измеряет A/B

На dev у Qwen фиксированы бюджет, набор пар, порядок локальных стратегий и тренировочные примеры. Между тремя вариантами меняется инструкция поиска. При проверке Gemini фиксируются также выбранная инструкция и веса Qwen. Во втором варианте в индекс добавляются только воспроизведённые тренировочные примеры учителя. Турнирный запрос уходит только к Qwen. У каждого примера в отчёте есть источник.

В `summary.json` поле `paired.gemini_added` содержит идентификаторы пар, пойманных только при добавлении Gemini, обратные потери и чистую разницу. Стоимость подготовки teacher-корпуса отражена в отдельном `teacher.report.json`. Локальный таймаут вынесен в отдельный показатель. Сравнение отражает один прогон при выбранном бюджете. Для сообщения о стабильном приросте нужны независимые задачи, повторные прогоны и учёт вариативности сервера модели.

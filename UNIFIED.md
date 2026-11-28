# Единый вход: условие + решение → контртесты

```bash
export TEAM_API_KEY=...
python -m antitest solve statement.md solution.cpp --out countertests
```

Решение на входе — **проверяемое**, даже если оно авторское. Если оно верно, результат может быть пустым. Для сравнения Qwen3-Coder-Next независимо строит два Python-эталона без доступа к исходнику проверяемого решения; совпадение двух модельных эталонов не является доказательством. Такие результаты отмечены `provisional: true`. Для строгого режима передайте проверенные артефакты:

```bash
python -m antitest solve statement.md solution.cpp --reference correct.py --validator validator.py --comparison tokens --offline --out countertests
```

Для неединственных ответов нужен проверенный checker (`--checker checker.cpp --comparison checker`). Для известных форматов целочисленного ввода можно вместо валидатора передать `--domain domain.json` в формате IntegerDomain. Официальные сэмплы извлекаются из Markdown с блоками Ввод/Вывод (Input/Output); для прочих форматов можно передать `--samples samples.json` (массив объектов input/output).

Ядро: ContestSearch, OracleAgent, Runner, Qwen, learning. Дополнительные стратегии typed template и numeric boundary перенесены из framework.zip; оригинальный runner архива не используется, так как он не изолирует исполняемые программы. Из solutions-package.zip читаются только входы явно указанной задачи, не доверенные ответы:

```bash
python -m antitest solve statement.md solution.cpp --seed-archive solutions-package.zip --archive-task 1 --out countertests
```

Не используйте archive-task для новой или другой задачи. Каждый вход повторно проверяется. Архив не является датасетом из условий и решений: в нем 50 входов и локальные вердикты, включая 3 PASS. Существующие dataset/learning/pipeline/contest CLI не меняются. При желании передайте `--policy reports/offline/policy.json` для retrieval.

Выход: уникальные countertest-NNN.in (до --count, по умолчанию 5) и report.json с входами, ожидаемым/фактическим выводом (сокращенные фрагменты), статусом и происхождением валидации. TLE_LOCAL не гарантирует TLE на сервере, при отсутствии официального лимита такой результат отбрасывается. Для повторных запусков используйте новую или пустую директорию вывода. Флаг --trusted-only исключает предварительные результаты. --rounds по умолчанию 4: спецификация, логика, структура, критик (при проблемах валидации роль может повторяться). Локальный Portfolio адаптирует частоту стратегий по результатам исполнения. Linux, Bubblewrap, libseccomp, prlimit; g++ для C++17. Не запускайте непроверенные исходники вне sandbox.

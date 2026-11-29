"""LLM-агенты: калиброванный валидатор, чекер, роутер стратегий, TLE/STAB-агент и цикл доработки."""
from __future__ import annotations

import ast
import json
import re
import time
from dataclasses import dataclass, replace

from . import llm, prompts, rag
from .blackboard import Blackboard
from .models import Program, Task
from .oracle import TOOL_LIMITS, Judgement, OracleAgent
from .retry import LLMUnavailable, too_large
from .runner import MAX_INPUT_BYTES, BuildError, Runner
from .special_attacks import diagnose_code_vulnerabilities

FAILURES = frozenset({"WA", "RE", "TLE_LOCAL"})
CODE_BLOCK_RE = re.compile(r"```(?:python3?|py)?\s*\n(.*?)(?:```|$)", re.S | re.I)
JSON_OBJ_RE = re.compile(r"\{.*\}", re.S)


def _clip_statement(text: str, limit: int = 3800) -> str:
    if len(text) <= limit:
        return text
    head = limit // 2
    tail = limit - head - 40
    return text[:head] + "\n...[сокращено]...\n" + text[-tail:]


def _clip_code(text: str, limit: int = 4000) -> str:
    if len(text) <= limit:
        return text
    return text[:limit] + "\n# ...[код сокращён]"


def extract_python_code(reply: str) -> str:
    match = CODE_BLOCK_RE.search(reply)
    code = match.group(1) if match else reply
    return code.strip() + "\n"


def _parse_json_object(reply: str) -> dict | None:
    match = JSON_OBJ_RE.search(reply)
    if not match:
        return None
    try:
        obj = json.loads(match.group(0))
        return obj if isinstance(obj, dict) else None
    except ValueError:
        return None


def _check_python_syntax(code: str) -> str | None:
    try:
        ast.parse(code)
        return None
    except SyntaxError as exc:
        return f"SyntaxError line {exc.lineno}: {exc.msg}"


def _check_generator_syntax(code: str) -> str | None:
    err = _check_python_syntax(code)
    if err:
        return err
    if re.search(r"sys\.stdin|\binput\s*\(", code):
        return "генератор не должен читать sys.stdin / input() — он должен печатать тест с нуля"
    return None


def _verify_samples(prog: Program, task: Task, runner: Runner, *, check_extra_token: bool = False) -> str | None:
    official_seeds = [s for s in task.seeds if s.official]
    for idx, seed in enumerate(official_seeds):
        res = runner.run(prog, TOOL_LIMITS, seed.input)
        if res.status != "ok":
            return f"Официальный пример #{idx + 1} отклонён (status={res.status}): {res.stderr[:250]}"
    if check_extra_token and official_seeds and not re.search(r"\bEOF\b|end of file|конца файла", task.statement, re.I):
        mutated = official_seeds[0].input.rstrip("\r\n") + "\n999999999999 999999999999\n"
        bad = runner.run(prog, TOOL_LIMITS, mutated)
        if bad.status == "ok":
            return "Валидатор ошибочно ПРИНЯЛ вход с лишними токенами в конце файла — проверь pos == len(tokens) и точное число элементов в каждой строке!"
    return None


def _calibrate_validator(prog: Program, task: Task, runner: Runner, board: Blackboard) -> Program:
    """1 раунд двусторонней калибровки (CodeHacker Phase I): отлов false-positive и false-negative."""
    reply = llm.chat(
        [
            {"role": "system", "content": prompts.VALIDATOR_CALIBRATE_SYSTEM},
            {"role": "user", "content": f"Условие:\n{task.statement}\n\nТекущий validator.py:\n```python\n{prog.code}\n```"},
        ],
        temperature=0.2,
        role="validator",
    )
    parsed = _parse_json_object(reply) or {}
    probes = parsed.get("probes")
    if not isinstance(probes, list) or not probes:
        return prog

    mismatches: list[str] = []
    for item in probes[:4]:
        if not isinstance(item, dict) or not isinstance(item.get("input"), str):
            continue
        kind = item.get("kind")
        probe_in = item["input"] if item["input"].endswith("\n") else item["input"] + "\n"
        res = runner.run(prog, TOOL_LIMITS, probe_in)
        if kind == "false_positive" and res.status == "ok":
            mismatches.append(f"Валидатор ошибочно ПРИНЯЛ невалидный вход ({item.get('reason', '')}): {probe_in[:140]!r}")
        elif kind == "false_negative" and res.status != "ok":
            mismatches.append(f"Валидатор ошибочно ОТВЕРГ валидный вход ({item.get('reason', '')}): {probe_in[:140]!r} ({res.stderr[:120]})")

    if not mismatches:
        board.post("validator_agent", "calibrated_clean", task=task.id)
        return prog

    board.post("validator_agent", "calibration_mismatch", task=task.id, count=len(mismatches), details=mismatches)
    refine_msg = (
        f"Условие задачи:\n{task.statement}\n\nТекущий validator.py:\n```python\n{prog.code}\n```\n\n"
        f"Найдены расхождения при самопроверке:\n" + "\n".join(mismatches) + "\nИсправь validator.py, не сломав официальные примеры."
    )
    new_code = extract_python_code(
        llm.chat([{"role": "system", "content": prompts.VALIDATOR_SYSTEM}, {"role": "user", "content": refine_msg}], role="validator")
    )
    if _check_python_syntax(new_code):
        return prog
    new_prog = Program("python3", new_code)
    try:
        runner.prepare(new_prog)
    except BuildError:
        return prog
    if _verify_samples(new_prog, task, runner) is None:
        board.post("validator_agent", "calibration_refined", task=task.id)
        return new_prog
    return prog


def _input_format_section(statement: str) -> str:
    """Вырезает раздел «Формат ввода» (без легенды задачи), чтобы валидатор не путал логику задачи с форматом входа."""
    m = re.search(r"(?:^|\n)(?:#+\s*)?(?:Формат\s+ввод|Входные\s+данные|Input(?:\s+format)?)", statement, re.I)
    if not m:
        return statement
    tail = statement[m.start() :].strip()
    end = re.search(r"\n(?:#+\s*)?(?:Формат\s+вывод|Выходные\s+данные|Output(?:\s+format)?|Примеры|Examples?)", tail, re.I)
    return tail[: end.start()].strip() if end else tail[:2500]


def build_validator(task: Task, runner: Runner, board: Blackboard, *, calibrate: bool = True) -> Program | None:
    """Генерирует, проверяет на примерах и калибрует Python-валидатор входных данных."""
    if task.validator is not None:
        try:
            runner.prepare(task.validator)
            return task.validator
        except BuildError as err:
            board.post("validator_agent", "builtin_build_error", task=task.id, detail=str(err)[:200])

    samples_preview = "\n---\n".join(s.input.strip() for s in task.seeds[:3] if s.official)
    user_prompt = f"Условие задачи:\n{task.statement}\n\nОфициальные примеры ввода (обязаны проходить):\n{samples_preview}"
    fmt_only = _input_format_section(task.statement)
    fmt_prompt = f"Раздел «Формат ввода»:\n{fmt_only}\n\nОфициальные примеры ввода (обязаны проходить):\n{samples_preview}"

    feedback = ""
    for attempt in range(3):
        if not feedback:
            msg = user_prompt
        elif attempt == 2:
            msg = (
                f"{fmt_prompt}\n\nПредыдущая версия упала со следующей ошибкой:\n{feedback}\n\n"
                "ВАЖНО (режим чистого формата): проверь ТОЛЬКО точное число токенов, типы данных, нижние и верхние числовые границы "
                "и базовую структуру (например BFS дерева без проверки ключей/цветов) из раздела «Формат ввода»! "
                "НЕ проверяй логику или ответ задачи."
            )
        else:
            base = fmt_prompt if "отверг официальный пример" in feedback else user_prompt
            msg = f"{base}\n\nПредыдущая версия упала со следующей ошибкой, исправь (НЕ решай саму задачу в валидаторе!):\n{feedback}"
        reply = llm.chat(
            [{"role": "system", "content": prompts.VALIDATOR_SYSTEM}, {"role": "user", "content": msg}],
            role="validator",
            max_tokens=2000,
        )
        code = extract_python_code(reply)
        syn_err = _check_python_syntax(code)
        if syn_err:
            feedback = syn_err
            continue
        prog = Program("python3", code)
        try:
            runner.prepare(prog)
        except BuildError as err:
            feedback = str(err)
            continue

        sample_err = _verify_samples(prog, task, runner, check_extra_token=(attempt < 2))
        if sample_err is None:
            board.post("validator_agent", "ready", task=task.id, attempts=attempt + 1)
            return _calibrate_validator(prog, task, runner, board) if calibrate else prog
        feedback = sample_err

    board.post("validator_agent", "failed", task=task.id, detail=feedback[:300])
    return None


_MULTI_MARKERS_RE = re.compile(
    r"люб(?:ой|ую|ое|ого|ые|ом\s+порядке)|произвольн|одн(?:у|о|ого)\s+из\s+(?:возможных|подходящих|оптимальных)|"
    r"несколько\s+(?:правильных|возможных|оптимальных)|точностью|погрешност|раскраск|10\^\{?-?\d+\}?|"
    r"in\s+any\s+order|(?:print|output|find)\s+any\b|any\s+(?:valid|correct|possible|such|of\s+them)|"
    r"multiple\s+(?:valid|correct|possible|answers|solutions)|if\s+there\s+are\s+(?:multiple|several)|"
    r"absolute\s+or\s+relative\s+error|tolerable\s+error",
    re.I,
)


def _corrupt_answer_probe(answer: str) -> str | None:
    """Строит правдоподобно неверный вывод (CodeHacker Phase I для чекера): меняет YES/NO или сдвигает первое число вверх."""
    stripped = answer.strip()
    if not stripped:
        return None
    low = stripped.lower()
    if low.startswith("yes"):
        return "NO\n"
    if low.startswith("no"):
        return "YES\n"
    m = re.search(r"-?\d+(?:\.\d+)?", answer)
    if m:
        raw = m.group(0)
        shifted = f"{float(raw) + 1000.0:.6f}" if "." in raw else str(int(raw) + 1000)
        return answer[: m.start()] + shifted + answer[m.end() :]
    return None


def _corrupt_answer_lower_probe(answer: str) -> str | None:
    """Вторая проба для чекера оптимизации: занижает первое число (ловит односторонние чекеры вида c <= o + eps)."""
    m = re.search(r"-?\d+(?:\.\d+)?", answer)
    if not m:
        return None
    raw = m.group(0)
    if "." in raw:
        val = float(raw)
        lowered = f"{val * 0.5:.6f}" if abs(val) > 1e-3 else f"{val - 1.0:.6f}"
    else:
        val_i = int(raw)
        lowered = str(val_i - 1000 if val_i != 0 else -1)
    return answer[: m.start()] + lowered + answer[m.end() :]


def detect_checker_if_needed(task: Task, runner: Runner, board: Blackboard) -> Task:
    """Проверяет, может ли задача иметь несколько правильных ответов, и при необходимости строит checker.py."""
    if task.comparison == "checker" and task.checker is not None:
        try:
            runner.prepare(task.checker)
            return task
        except BuildError as err:
            board.post("checker_agent", "builtin_build_error", task=task.id, detail=str(err)[:200])
            task = replace(task, comparison="unknown", checker=None)

    if not _MULTI_MARKERS_RE.search(task.statement):
        board.post("checker_agent", "not_needed_fast", task=task.id)
        return replace(task, comparison="tokens") if task.comparison == "unknown" else task

    reply = llm.chat(
        [{"role": "system", "content": prompts.CHECKER_DETECT_SYSTEM}, {"role": "user", "content": _clip_statement(task.statement, 4500)}],
        temperature=0.0,
        role="checker",
        max_tokens=200,
    )
    parsed = _parse_json_object(reply) or {}
    multi = parsed.get("multiple_answers")
    if multi is None:
        multi = bool(re.search(r'"multiple_answers"\s*:\s*true', reply, re.I))
    quote = str(parsed.get("quote") or "").strip()
    if not multi and quote and _MULTI_MARKERS_RE.search(quote):
        multi = True
    if not multi:
        board.post("checker_agent", "not_needed", task=task.id, llm_multi=False)
        return replace(task, comparison="tokens") if task.comparison == "unknown" else task

    samples = "\n".join(
        f"Вход:\n{s.input}\nЭталонный вывод:\n{s.output}" for s in task.seeds[:2] if s.official and s.output is not None
    )
    user_prompt = f"Условие задачи:\n{task.statement}\n\nПримеры:\n{samples}"

    feedback = ""
    for attempt in range(3):
        msg = user_prompt if not feedback else f"{user_prompt}\n\nИсправь ошибку:\n{feedback}"
        code = extract_python_code(
            llm.chat([{"role": "system", "content": prompts.CHECKER_BUILD_SYSTEM}, {"role": "user", "content": msg}], role="checker", max_tokens=2200)
        )
        syn_err = _check_python_syntax(code)
        if syn_err:
            feedback = syn_err
            continue
        prog = Program("python3", code)
        ok = True
        for idx, seed in enumerate(task.seeds):
            if not seed.official or seed.output is None:
                continue
            good = runner.run(
                prog, TOOL_LIMITS, args=("/cases/input", "/cases/output", "/cases/answer"),
                files={"input": seed.input, "output": seed.output, "answer": seed.output},
            )
            if good.status != "ok":
                feedback = f"Чекер отверг официальный вывод #{idx + 1}: {good.stderr[:250]}"
                ok = False
                break
            for bad_label, bad_out in (
                ("мусорный вывод", "___INVALID_GARBAGE___\n"),
                ("пустой вывод", ""),
                ("искажённый эталонный вывод (завышенный)", _corrupt_answer_probe(seed.output)),
                ("искажённый эталонный вывод (заниженный)", _corrupt_answer_lower_probe(seed.output)),
            ):
                if bad_out is None:
                    continue
                bad = runner.run(
                    prog, TOOL_LIMITS, args=("/cases/input", "/cases/output", "/cases/answer"),
                    files={"input": seed.input, "output": bad_out, "answer": seed.output},
                )
                if bad.status == "ok":
                    feedback = f"Чекер ошибочно ПРИНЯЛ {bad_label} ({bad_out[:80]!r}) на примере #{idx + 1}"
                    ok = False
                    break
            if not ok:
                break
        if ok:
            board.post("checker_agent", "ready", task=task.id, attempts=attempt + 1)
            return replace(task, comparison="checker", checker=prog)

    board.post("checker_agent", "failed", task=task.id, detail=feedback[:300])
    return replace(task, comparison="unknown")


def choose_strategy_order(task: Task, candidate: Program, cards: list[rag.KnowledgeCard]) -> tuple[list[str], dict]:
    """Роутер стратегий: по статическому анализу кода и RAG выбирает нужные этапы без лишних вызовов LLM."""
    loops = len(re.findall(r"\b(?:for|while)\b", candidate.code))
    has_recursion = bool(re.search(r"\bdfs\b|sys\.setrecursionlimit", candidate.code))
    has_hash = bool(re.search(r"unordered_map|unordered_set|gp_hash_table", candidate.code))
    has_slow_io = bool(re.search(r"\bendl\b", candidate.code))
    has_quadratic_ds = bool(
        re.search(r"bisect\.insort|\.insert\s*\(\s*0\b|\bstd::(?:set|map)<", candidate.code)
        or (re.search(r"\bpowl?\s*\(", candidate.code) and loops >= 3)
    )
    large_n = bool(re.search(r"10\^[56789]|100000|1000000", task.statement))
    medium_n = bool(re.search(r"10\^[34]|(?:[5-9]\d{2}|[1-9]\d{3})\b", task.statement))
    has_tle_card = any(c.category == "tle" for c in cards)

    tle_needed = (
        has_quadratic_ds
        or (large_n and (loops >= 2 or has_hash or has_recursion or has_slow_io or has_tle_card))
        or (medium_n and (loops >= 3 or has_recursion or has_hash))
    )
    if tle_needed:
        order = ["edge", "tle_stab", "stress", "analyst"] if (loops >= 2 or has_hash or has_recursion or has_quadratic_ds) else ["edge", "stress", "tle_stab", "analyst"]
    else:
        order = ["edge", "stress", "analyst"]
    reason = {
        "loops": loops,
        "has_recursion": has_recursion,
        "has_hash": has_hash,
        "large_n": large_n,
        "tle_needed": tle_needed,
        "tle_cards": [c.id for c in cards if c.category == "tle"],
        "order": order,
    }
    return order, reason


def _generate_script(system_prompt: str, user_prompt: str, role: str, runner: Runner) -> Program | None:
    feedback = ""
    for _ in range(2):
        msg = user_prompt if not feedback else f"{user_prompt}\n\nПредыдущий код не прошёл проверку:\n{feedback}"
        reply = llm.chat([{"role": "system", "content": system_prompt}, {"role": "user", "content": msg}], role=role, max_tokens=2200)
        code = extract_python_code(reply)
        syn_err = _check_generator_syntax(code)
        if syn_err:
            feedback = syn_err
            continue
        prog = Program("python3", code)
        try:
            runner.prepare(prog)
            return prog
        except BuildError as err:
            feedback = str(err)
    return None


def _run_generator_batch(
    gen: Program,
    count: int,
    runner: Runner,
    oracle: OracleAgent,
    candidate: Program,
    seen: set[str],
    board: Blackboard,
    strategy: str,
    *,
    pass_size: bool = False,
) -> tuple[str | None, Judgement | None, dict]:
    stats: dict = {
        "generated": 0,
        "valid": 0,
        "invalid": 0,
        "max_cand_ms": 0.0,
        "last_invalid_reason": "",
        "invalid_sample": "",
        "pass_sample": "",
    }
    for idx in range(count):
        run_args = (str(idx), str(1 + (idx % 20))) if pass_size else (str(idx),)
        exec_res = runner.run(gen, TOOL_LIMITS, args=run_args, output_limit=MAX_INPUT_BYTES)
        if exec_res.status != "ok" or not exec_res.stdout.strip():
            continue
        test_input = exec_res.stdout if exec_res.stdout.endswith("\n") else exec_res.stdout + "\n"
        if test_input in seen:
            continue
        seen.add(test_input)
        stats["generated"] += 1

        judgement = oracle.judge(test_input, candidate)
        if judgement.valid:
            stats["valid"] += 1
        else:
            stats["invalid"] += 1
            stats["last_invalid_reason"] = judgement.detail or "invalid"
            if not stats["invalid_sample"]:
                stats["invalid_sample"] = test_input[:160].replace("\n", "\\n")
        if judgement.elapsed_ms is not None:
            stats["max_cand_ms"] = max(stats["max_cand_ms"], judgement.elapsed_ms)
        if judgement.verdict == "PASS" and not stats["pass_sample"]:
            exp = (judgement.expected or "").strip()[:80]
            obs = (judgement.observed or "").strip()[:80]
            stats["pass_sample"] = f"in={test_input[:120].replace(chr(10), ' ')!r} -> expected={exp!r}, candidate={obs!r} ({judgement.elapsed_ms:.0f}мс)"

        board.post(
            "llm_search",
            strategy,
            verdict=judgement.verdict,
            valid=judgement.valid,
            elapsed_ms=judgement.elapsed_ms,
            detail=judgement.detail,
        )
        if judgement.verdict in FAILURES:
            oracle.evict(test_input)
            confirm = oracle.judge(test_input, candidate)
            if confirm.verdict == judgement.verdict:
                return test_input, confirm, stats
    return None, None, stats


@dataclass
class TaskSession:
    task: Task
    candidates: dict[str, Program]
    runner: Runner
    board: Blackboard
    edge_gen: Program | None = None
    stress_gen: Program | None = None
    stress_attempted: bool = False
    rag_db: object | None = None


def prepare_task_session(
    task: Task,
    candidates: dict[str, Program],
    runner: Runner,
    board: Blackboard,
    *,
    calibrate: bool = False,
    rag_db: object | None = None,
) -> TaskSession:
    """Готовит валидатор (опционально с калибровкой), чекер и краевой генератор."""
    validator = build_validator(task, runner, board, calibrate=calibrate)
    if validator is not None:
        task = replace(task, validator=validator)
    task = detect_checker_if_needed(task, runner, board)

    edge_gen = None
    if task.validator is not None or task.domain is not None:
        samples = "\n---\n".join(s.input.strip() for s in task.seeds[:2] if s.official)
        edge_prompt = f"Условие задачи:\n{_clip_statement(task.statement, 4200)}"
        if samples:
            edge_prompt += f"\n\nПримеры ВВОДА (печатай данные строго в этом формате, НЕ ответ!):\n{samples}"
        edge_gen = _generate_script(prompts.EDGE_GENERATOR_SYSTEM, edge_prompt, "edge_gen", runner)
    return TaskSession(task=task, candidates=candidates, runner=runner, board=board, edge_gen=edge_gen, rag_db=rag_db)


def _selfcheck_stress_gen(
    gen: Program,
    task: Task,
    runner: Runner,
    oracle: OracleAgent,
    probes: int = 10,
) -> tuple[int, str]:
    """Проверяет stress_gen на малых/средних size=1..10 через валидатор и эталон."""
    ok_count = 0
    first_err = ""
    ref = task.references[0] if task.references else None
    for i in range(probes):
        size = 1 + (i % 10)
        res = runner.run(gen, TOOL_LIMITS, args=(str(i), str(size)), output_limit=MAX_INPUT_BYTES)
        if res.status != "ok" or not res.stdout.strip():
            if not first_err:
                first_err = f"seed={i}, size={size}: скрипт упал ({res.status}): {res.stderr[:180]}"
            continue
        inp = res.stdout if res.stdout.endswith("\n") else res.stdout + "\n"
        valid, reason = oracle.validate(inp)
        if not valid:
            if not first_err:
                first_err = f"seed={i}, size={size}: валидатор отклонил ({reason}): {inp[:140]!r}"
            continue
        if ref is not None:
            ref_res = runner.run(ref, task.limits, inp)
            if ref_res.status != "ok":
                if not first_err:
                    first_err = f"seed={i}, size={size}: эталон упал ({ref_res.status}) на входе {inp[:140]!r}"
                continue
        ok_count += 1
    return ok_count, first_err


def _ensure_stress_gen(session: TaskSession, oracle: OracleAgent | None = None) -> Program | None:
    if not session.stress_attempted:
        session.stress_attempted = True
        samples = "\n---\n".join(s.input.strip() for s in session.task.seeds[:2] if s.official)
        base_prompt = f"Условие задачи:\n{_clip_statement(session.task.statement, 4200)}"
        if samples:
            base_prompt += f"\n\nПримеры входа:\n{samples}"
        try:
            prog = _generate_script(prompts.STRESS_GENERATOR_SYSTEM, base_prompt, "stress_gen", session.runner)
        except Exception as exc:  # noqa: BLE001
            if isinstance(exc, LLMUnavailable) or too_large(exc):
                session.board.post("stress_selfcheck", "llm_error", task=session.task.id, detail=str(exc)[:200])
                return None
            raise
        if prog is not None and oracle is not None:
            ok_count, err = _selfcheck_stress_gen(prog, session.task, session.runner, oracle, probes=10)
            session.board.post("stress_selfcheck", "initial", task=session.task.id, ok=ok_count, probes=10, error=err[:200])
            if ok_count < 7 and err:
                repair_prompt = (
                    f"{base_prompt}\n\nТвой предыдущий стресс-генератор:\n```python\n{prog.code}\n```\n\n"
                    f"Самопроверка на 10 входах (size=1..10) прошла только {ok_count}/10.\n"
                    f"Первый отказ: {err}\n"
                    "Исправь генератор так, чтобы все входы при size=1..20 проходили валидатор и работали мгновенно."
                )
                try:
                    repaired = _generate_script(prompts.STRESS_GENERATOR_SYSTEM, repair_prompt, "stress_gen", session.runner)
                except Exception as exc:  # noqa: BLE001
                    if isinstance(exc, LLMUnavailable) or too_large(exc):
                        repaired = None
                    else:
                        raise
                if repaired is not None:
                    rep_ok, rep_err = _selfcheck_stress_gen(repaired, session.task, session.runner, oracle, probes=10)
                    session.board.post("stress_selfcheck", "repaired", task=session.task.id, ok=rep_ok, probes=10, error=rep_err[:200])
                    if rep_ok >= ok_count:
                        prog = repaired
        session.stress_gen = prog
    return session.stress_gen


def sweep_shared_waves(
    session: TaskSession,
    pending_names: list[str],
    oracle: OracleAgent,
    *,
    stress_count: int = 150,
    deadline: float | None = None,
) -> tuple[dict[str, dict], set[str], list[str]]:
    """Общий быстрый проход Волн 0–2 сразу по всем нерешённым кандидатам задачи (эталон считается 1 раз на вход)."""
    from itertools import islice
    from .unified import framework_proposals

    started = time.monotonic()
    hits: dict[str, dict] = {}
    seen: set[str] = set()
    shared_history: list[str] = []
    active: dict[str, Program] = {}

    for name in pending_names:
        prog = session.candidates[name]
        try:
            session.runner.prepare(prog)
            active[name] = prog
        except BuildError as err:
            hits[name] = {"candidate": name, "status": "CE", "strategy": "prepare", "detail": str(err)[:300], "elapsed_ms": 0}

    def test_input_on_active(inp: str, strategy: str, stats: dict) -> None:
        if not active:
            return
        if inp in seen:
            return
        seen.add(inp)
        stats["generated"] += 1
        valid, reason = oracle.validate(inp)
        if not valid:
            stats["invalid"] += 1
            stats["last_invalid_reason"] = reason or "invalid"
            return
        stats["valid"] += 1
        for name, prog in list(active.items()):
            j = oracle.judge(inp, prog)
            session.board.post("llm_search", strategy, candidate=name, verdict=j.verdict, valid=j.valid, elapsed_ms=j.elapsed_ms)
            if j.verdict == "PASS" and not stats["pass_sample"]:
                exp = (j.expected or "").strip()[:80]
                obs = (j.observed or "").strip()[:80]
                stats["pass_sample"] = f"in={inp[:120].replace(chr(10), ' ')!r} -> expected={exp!r}, candidate={obs!r}"
            if j.verdict in FAILURES:
                oracle.evict(inp)
                confirm = oracle.judge(inp, prog)
                if confirm.verdict == j.verdict:
                    hits[name] = {
                        "candidate": name,
                        "status": confirm.verdict,
                        "strategy": strategy,
                        "input": inp,
                        "elapsed_ms": round((time.monotonic() - started) * 1000),
                    }
                    active.pop(name, None)

    def _new_stats() -> dict:
        return {"generated": 0, "valid": 0, "invalid": 0, "last_invalid_reason": "", "pass_sample": ""}

    # Волна 0: официальные примеры + шаблонные мутации (0 токенов)
    w0_stats = _new_stats()
    for seed in session.task.seeds:
        if not active:
            break
        test_input_on_active(seed.input, "sample", w0_stats)
    if session.task.validator is None and session.task.domain is None:
        return hits, seen, shared_history
    for prop in islice(framework_proposals(session.task.seeds, 0), 32):
        if not active or (deadline is not None and time.monotonic() >= deadline):
            break
        inp = prop.input if prop.input.endswith("\n") else prop.input + "\n"
        test_input_on_active(inp, prop.strategy, w0_stats)

    # Волна 1: краевые тесты (16 вариантов)
    if active and session.edge_gen is not None and (deadline is None or time.monotonic() < deadline):
        w1_stats = _new_stats()
        for idx in range(16):
            if not active or (deadline is not None and time.monotonic() >= deadline):
                break
            res = session.runner.run(session.edge_gen, TOOL_LIMITS, args=(str(idx),), output_limit=MAX_INPUT_BYTES)
            if res.status != "ok" or not res.stdout.strip():
                continue
            inp = res.stdout if res.stdout.endswith("\n") else res.stdout + "\n"
            test_input_on_active(inp, "wave1_edge", w1_stats)
        if w1_stats["pass_sample"]:
            shared_history.append(f"Края: {w1_stats['valid']} валидных прошли. Пример: {w1_stats['pass_sample']}")

    # Волна 2: прогрессивный size-стресс (1..20) с selfcheck и авторемонтом
    if active and (deadline is None or time.monotonic() < deadline):
        stress_gen = _ensure_stress_gen(session, oracle)
        if stress_gen is not None:
            w2_stats = _new_stats()
            for idx in range(stress_count):
                if not active or (deadline is not None and time.monotonic() >= deadline):
                    break
                size = 1 + (idx % 20)
                res = session.runner.run(stress_gen, TOOL_LIMITS, args=(str(idx), str(size)), output_limit=MAX_INPUT_BYTES)
                if res.status != "ok" or not res.stdout.strip():
                    continue
                inp = res.stdout if res.stdout.endswith("\n") else res.stdout + "\n"
                test_input_on_active(inp, "wave2_stress", w2_stats)
            if w2_stats["pass_sample"]:
                shared_history.append(f"Стресс ({w2_stats['valid']} валидных, size=1..20): все совпали. Пример: {w2_stats['pass_sample']}")
            elif w2_stats["invalid"]:
                shared_history.append(f"Стресс: 0 валидных ({w2_stats['invalid']} отклонены: {w2_stats['last_invalid_reason']}).")

    return hits, seen, shared_history


def _reference_snippet(task: Task, limit: int = 2600) -> str:
    if not task.references:
        return ""
    ref = task.references[0]
    return f"### Эталонное решение ({ref.language})\n```\n{_clip_code(ref.code, limit)}\n```\n\n"


def _special_diag_block(candidate: Program) -> str:
    notes = diagnose_code_vulnerabilities(candidate.code, candidate.language)
    if not notes:
        return ""
    return "### Спец-диагностика кода (CodeHacker)\n" + "\n".join(f"- {n}" for n in notes) + "\n\n"


def _run_tle_stage(
    session: TaskSession,
    candidate: Program,
    oracle: OracleAgent,
    seen: set[str],
    hints_text: str,
) -> tuple[str | None, Judgement | None, str]:
    ref_block = _reference_snippet(session.task, 2200)
    diag_block = _special_diag_block(candidate)
    user_msg = (
        f"### Условие задачи\n{_clip_statement(session.task.statement, 4200)}\n\n"
        f"### Подсказки STAB и RAG\n{hints_text}\n\n"
        f"{diag_block}"
        f"{ref_block}"
        f"### Код кандидата ({candidate.language})\n```\n{_clip_code(candidate.code, 2800)}\n```"
    )
    try:
        reply = llm.chat(
            [{"role": "system", "content": prompts.TLE_GENERATOR_SYSTEM}, {"role": "user", "content": user_msg}],
            temperature=0.3,
            role="tle_agent",
            max_tokens=2200,
        )
    except Exception as exc:  # noqa: BLE001
        if too_large(exc) or isinstance(exc, LLMUnavailable):
            return None, None, f"TLE-агент пропущен ({type(exc).__name__})."
        raise
    parsed = _parse_json_object(reply)
    if not parsed or not isinstance(parsed.get("generator_code"), str):
        return None, None, "TLE-агент: не удалось разобрать JSON с generator_code."

    hyp = str(parsed.get("hypothesis", ""))[:200]
    gen_code = extract_python_code(parsed["generator_code"])
    gen_err = _check_generator_syntax(gen_code)
    if gen_err:
        return None, None, f"TLE-агент ({hyp}): {gen_err}."
    gen_prog = Program("python3", gen_code)
    try:
        session.runner.prepare(gen_prog)
    except BuildError as err:
        return None, None, f"TLE-агент ({hyp}): ошибка подготовки ({err})."

    hit, j, stats = _run_generator_batch(gen_prog, 6, session.runner, oracle, candidate, seen, session.board, "wave_tle_stab")
    if hit and j:
        return hit, j, hyp
    note = (
        f"TLE-агент ({hyp}): сгенерировано {stats['generated']}, валидных {stats['valid']}, "
        f"max время кандидата {stats['max_cand_ms']:.0f} мс"
    )
    if stats["invalid"] and not stats["valid"]:
        note += f", все отклонены ({stats['last_invalid_reason']})"
    return None, None, note


def attack_candidate(
    session: TaskSession,
    cand_name: str,
    *,
    stress_count: int = 150,
    max_rounds: int = 3,
    deadline: float | None = None,
    skip_shared_waves: bool = False,
    initial_seen: set[str] | None = None,
    initial_history: list[str] | None = None,
) -> dict:
    """Запускает проверку примеров + роутер стратегий (края, стресс, TLE/STAB, аналитик с циклом доработки)."""
    started = time.monotonic()
    candidate = session.candidates[cand_name]
    oracle = OracleAgent(session.task, session.runner, min_references=1)
    seen: set[str] = set(initial_seen) if initial_seen else set()

    try:
        session.runner.prepare(candidate)
    except BuildError as err:
        return {"candidate": cand_name, "status": "CE", "strategy": "prepare", "detail": str(err)[:300]}

    # Волна 0: официальные примеры + бесплатные мутации типизированных шаблонов (из framework.zip / unified)
    if not skip_shared_waves:
        from itertools import islice
        from .unified import framework_proposals

        for seed in session.task.seeds:
            if seed.input in seen:
                continue
            seen.add(seed.input)
            j = oracle.judge(seed.input, candidate)
            if j.verdict in FAILURES:
                oracle.evict(seed.input)
                if oracle.judge(seed.input, candidate).verdict == j.verdict:
                    return {"candidate": cand_name, "status": j.verdict, "strategy": "sample", "input": seed.input, "elapsed_ms": round((time.monotonic() - started) * 1000)}

        for prop in islice(framework_proposals(session.task.seeds, 0), 32):
            if deadline is not None and time.monotonic() >= deadline:
                break
            inp = prop.input if prop.input.endswith("\n") else prop.input + "\n"
            if inp in seen:
                continue
            seen.add(inp)
            j = oracle.judge(inp, candidate)
            session.board.post("llm_search", prop.strategy, verdict=j.verdict, valid=j.valid, elapsed_ms=j.elapsed_ms)
            if j.verdict in FAILURES:
                oracle.evict(inp)
                if oracle.judge(inp, candidate).verdict == j.verdict:
                    return {"candidate": cand_name, "status": j.verdict, "strategy": prop.strategy, "input": inp, "elapsed_ms": round((time.monotonic() - started) * 1000)}

    if session.rag_db is not None:
        cards = session.rag_db.search(session.task.statement, candidate.code, top_k=4)  # type: ignore[attr-defined]
        session.rag_db.record_shown([c.id for c in cards])  # type: ignore[attr-defined]
    else:
        cards = rag.retrieve(session.task.statement, candidate.code, top_k=4)
    active_rag_ids: list[str] = [c.id for c in cards]
    shown_rag_ids: set[str] = set(active_rag_ids)
    hints_text = rag.format_hints(cards)
    order, router_info = choose_strategy_order(session.task, candidate, cards)
    if skip_shared_waves:
        order = [s for s in order if s not in ("edge", "stress")]
    session.board.post("strategy_router", "plan", candidate=cand_name, rag_ids=sorted(shown_rag_ids), **router_info)

    history_lines: list[str] = list(initial_history) if initial_history else []

    for stage in order:
        if deadline is not None and time.monotonic() >= deadline:
            break

        if stage == "edge" and session.edge_gen is not None:
            hit, j, stats = _run_generator_batch(
                session.edge_gen, 16, session.runner, oracle, candidate, seen, session.board, "wave1_edge"
            )
            if hit and j:
                return {"candidate": cand_name, "status": j.verdict, "strategy": "wave1_edge", "input": hit, "elapsed_ms": round((time.monotonic() - started) * 1000)}
            if stats["pass_sample"]:
                history_lines.append(f"Края: {stats['valid']} валидных прошли. Пример: {stats['pass_sample']}")

        elif stage == "stress":
            stress_gen = _ensure_stress_gen(session, oracle)
            if stress_gen is None:
                continue
            hit, j, stats = _run_generator_batch(
                stress_gen, stress_count, session.runner, oracle, candidate, seen, session.board, "wave2_stress", pass_size=True
            )
            if hit and j:
                return {"candidate": cand_name, "status": j.verdict, "strategy": "wave2_stress", "input": hit, "elapsed_ms": round((time.monotonic() - started) * 1000)}
            if stats["pass_sample"]:
                history_lines.append(f"Стресс ({stats['valid']} валидных): все совпали. Пример: {stats['pass_sample']}")
            elif stats["invalid"]:
                history_lines.append(f"Стресс: 0 валидных ({stats['invalid']} отклонены: {stats['last_invalid_reason']}).")

        elif stage == "tle_stab":
            hit, j, note = _run_tle_stage(session, candidate, oracle, seen, hints_text)
            if hit and j:
                if session.rag_db is not None:
                    session.rag_db.record_outcome(  # type: ignore[attr-defined]
                        active_rag_ids,
                        hit=True,
                        experience={
                            "task_id": session.task.id,
                            "candidate": cand_name,
                            "language": candidate.language,
                            "verdict": j.verdict,
                            "strategy": "wave_tle_stab",
                            "hypothesis": note,
                            "code_signals": sorted(rag._extract_code_signals(candidate.code)),
                            "witness_preview": hit[:180],
                        },
                    )
                return {"candidate": cand_name, "status": j.verdict, "strategy": "wave_tle_stab", "hypothesis": note, "input": hit, "elapsed_ms": round((time.monotonic() - started) * 1000)}
            history_lines.append(note)

        elif stage == "analyst":
            for round_idx in range(1, max_rounds + 1):
                if deadline is not None and time.monotonic() >= deadline:
                    break
                if round_idx > 1:
                    if session.rag_db is not None:
                        next_cards = session.rag_db.search(  # type: ignore[attr-defined]
                            session.task.statement,
                            candidate.code,
                            top_k=4,
                            exclude_ids=shown_rag_ids,
                        )
                        session.rag_db.record_shown([c.id for c in next_cards])  # type: ignore[attr-defined]
                    else:
                        next_cards = rag.retrieve(
                            session.task.statement,
                            candidate.code,
                            top_k=4,
                            exclude_ids=shown_rag_ids,
                        )
                    if next_cards:
                        active_rag_ids = [c.id for c in next_cards]
                        shown_rag_ids.update(active_rag_ids)
                        hints_text = rag.format_hints(next_cards)
                        session.board.post("rag", "rotate", candidate=cand_name, round=round_idx, rag_ids=active_rag_ids)
                hist_block = "\n".join(history_lines[-4:]) if history_lines else "(пока попыток не было)"
                ref_block = _reference_snippet(session.task, 2600)
                diag_block = _special_diag_block(candidate)
                user_msg = (
                    f"### Условие задачи\n{_clip_statement(session.task.statement, 4200)}\n\n"
                    f"### Подсказки из базы знаний (RAG + STAB)\n{hints_text}\n\n"
                    f"{diag_block}"
                    f"{ref_block}"
                    f"### Неправильное решение ({candidate.language})\n```\n{_clip_code(candidate.code, 3000)}\n```\n\n"
                    f"### Наблюдения прошлых запусков (Mokav-фидбек)\n{hist_block}\n\n"
                    f"Раунд {round_idx}/{max_rounds}. Сравни эталон и кандидата, найди НОВУЮ точную гипотезу и напиши generator_code."
                )
                try:
                    reply = llm.chat(
                        [{"role": "system", "content": prompts.ANALYST_SYSTEM}, {"role": "user", "content": user_msg}],
                        temperature=0.4,
                        role="analyst",
                        max_tokens=2200,
                    )
                except Exception as exc:  # noqa: BLE001
                    if too_large(exc):
                        compact_msg = (
                            f"### Условие (кратко)\n{_clip_statement(session.task.statement, 1800)}\n\n"
                            f"### Подсказки RAG\n{hints_text}\n\n"
                            f"### Неправильное решение ({candidate.language})\n```\n{_clip_code(candidate.code, 2600)}\n```"
                        )
                        try:
                            reply = llm.chat(
                                [{"role": "system", "content": prompts.ANALYST_SYSTEM}, {"role": "user", "content": compact_msg}],
                                temperature=0.4,
                                role="analyst",
                                max_tokens=2200,
                            )
                        except Exception as inner_exc:  # noqa: BLE001
                            history_lines.append(f"Раунд {round_idx}: LLM отклонила запрос ({type(inner_exc).__name__}).")
                            break
                    elif isinstance(exc, LLMUnavailable):
                        history_lines.append(f"Раунд {round_idx}: LLM недоступна ({exc}).")
                        break
                    else:
                        raise
                parsed = _parse_json_object(reply)
                if not parsed or not isinstance(parsed.get("generator_code"), str):
                    history_lines.append(f"Раунд {round_idx}: ответ модели не содержал валидный JSON с generator_code.")
                    continue

                hyp = str(parsed.get("hypothesis", ""))[:200]
                gen_code = extract_python_code(parsed["generator_code"])

                def _try_run_analyst_code(code_str: str) -> tuple[str | None, Judgement | None, dict | None, str]:
                    err = _check_generator_syntax(code_str)
                    if err:
                        return None, None, None, f"синтаксическая ошибка ({err})"
                    prog = Program("python3", code_str)
                    try:
                        session.runner.prepare(prog)
                    except BuildError as berr:
                        return None, None, None, f"ошибка подготовки ({berr})"
                    h_in, h_j, h_stats = _run_generator_batch(
                        prog, 10, session.runner, oracle, candidate, seen, session.board, f"wave3_round{round_idx}"
                    )
                    return h_in, h_j, h_stats, ""

                hit, j, stats, run_err = _try_run_analyst_code(gen_code)

                # Мини-ReAct авторемонт внутри раунда: если скрипт сломан или дал 0 валидных входов
                need_repair = bool(run_err) or (stats is not None and stats["valid"] == 0 and (stats["invalid"] > 0 or stats["generated"] == 0))
                if not (hit and j) and need_repair and (deadline is None or time.monotonic() < deadline):
                    repair_reason = run_err or (
                        f"валидатор отклонил все входы ({stats['last_invalid_reason']}); пример: {stats['invalid_sample']}"
                        if stats and stats["invalid"] > 0
                        else "генератор не напечатал ни одного непустого входа (проверь sys.argv[1] и print)"
                    )
                    repair_msg = (
                        f"Формат ввода задачи:\n{_input_format_section(session.task.statement)}\n\n"
                        f"Твой generator_code для гипотезы «{hyp}» не сработал:\n{repair_reason}\n\n"
                        f"Сломанный код:\n```python\n{gen_code[:2200]}\n```\n\n"
                        "Исправь ТОЛЬКО ошибку синтаксиса/границ формата, сохранив ту же идею атаки. "
                        "Поле hypothesis сделай коротким (1 предложение, до 120 символов!). "
                        'Верни строго JSON: {"hypothesis": "...", "target_verdict": "WA | RE | TLE", "generator_code": "..."}'
                    )
                    try:
                        rep_reply = llm.chat(
                            [{"role": "system", "content": prompts.ANALYST_SYSTEM}, {"role": "user", "content": repair_msg}],
                            temperature=0.2,
                            role="analyst",
                            max_tokens=2200,
                        )
                        rep_parsed = _parse_json_object(rep_reply)
                        if rep_parsed and isinstance(rep_parsed.get("generator_code"), str):
                            rep_code = extract_python_code(rep_parsed["generator_code"])
                            r_hit, r_j, r_stats, r_err = _try_run_analyst_code(rep_code)
                            session.board.post("analyst_repair", "attempt", candidate=cand_name, round=round_idx, ok=bool(r_hit) or bool(r_stats and r_stats["valid"] > 0))
                            if r_hit and r_j:
                                hit, j, stats, run_err = r_hit, r_j, r_stats, ""
                            elif r_stats is not None and (stats is None or r_stats["valid"] > stats["valid"]):
                                stats, run_err = r_stats, r_err
                    except Exception as exc:  # noqa: BLE001
                        if not (isinstance(exc, LLMUnavailable) or too_large(exc)):
                            raise

                if hit and j:
                    if session.rag_db is not None:
                        session.rag_db.record_outcome(  # type: ignore[attr-defined]
                            active_rag_ids,
                            hit=True,
                            experience={
                                "task_id": session.task.id,
                                "candidate": cand_name,
                                "language": candidate.language,
                                "verdict": j.verdict,
                                "strategy": f"wave3_round{round_idx}",
                                "hypothesis": hyp,
                                "code_signals": sorted(rag._extract_code_signals(candidate.code)),
                                "witness_preview": hit[:180],
                            },
                        )
                    return {
                        "candidate": cand_name,
                        "status": j.verdict,
                        "strategy": f"wave3_round{round_idx}",
                        "hypothesis": hyp,
                        "input": hit,
                        "elapsed_ms": round((time.monotonic() - started) * 1000),
                    }
                if stats is None:
                    history_lines.append(f"Раунд {round_idx} ({hyp}): {run_err}.")
                    continue
                detail = (
                    f"Раунд {round_idx} ({hyp}): сгенерировано {stats['generated']}, валидных {stats['valid']}, "
                    f"невалидных {stats['invalid']} ({stats['last_invalid_reason']}), max время {stats['max_cand_ms']:.0f} мс"
                )
                if stats["pass_sample"]:
                    detail += f"; пример: {stats['pass_sample']}"
                elif stats["invalid_sample"]:
                    detail += f"; отклонённый вход: {stats['invalid_sample']}"
                history_lines.append(detail)

    return {"candidate": cand_name, "status": "NO_RESULT", "strategy": "exhausted", "elapsed_ms": round((time.monotonic() - started) * 1000)}

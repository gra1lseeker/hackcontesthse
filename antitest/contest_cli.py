from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
from pathlib import Path

from .contest import Campaign, ContestBudget
from .datasets import rows
from .hse import ClientError, OfficialClient, atomic_json, field, object_list, parse_problem, problem_id, token
from .qwen import Qwen


def read_local(path: Path):
    for row in rows(path):
        yield from object_list(row, "problems", "tasks")


def list_remote(client: OfficialClient, selected: set[str]):
    if selected:
        identities = sorted(selected)
    else:
        identities = []
        for item in object_list(client.run("problems"), "problems", "tasks"):
            raw_id = field(item, "number", "problem_id", "task_id", "id") if isinstance(item, dict) else item
            identities.append(problem_id(raw_id))
    for identity in dict.fromkeys(identities):
        detail = client.run("problem", identity)
        yield parse_problem(detail, identity)


def run(args) -> None:
    selected = {problem_id(value) for value in args.problem or ()}
    key = None if args.offline and not args.live and not args.submit else token(args.client)
    if args.live or args.submit:
        if not args.client:
            raise ValueError("--live and --submit require the official --client path")
        if not key:
            raise ValueError("set HACK_TOKEN_FILE or HACK_TOKEN for the official client")
        client = OfficialClient(args.client, key)
    if args.upload_existing:
        if not args.submit:
            raise ValueError("--upload-existing requires --submit")
        archive = args.out_dir / "submission.zip"
        report = json.loads((args.out_dir / "report.json").read_text(encoding="utf-8"))
        submit(client, archive, report, args.out_dir)
        return
    if not args.offline and args.rounds and not key:
        raise ValueError("set HACK_TOKEN_FILE or HACK_TOKEN for Qwen, or use --offline")
    if args.live:
        loaded = list_remote(client, selected)
    else:
        loaded = (parse_problem(item) for item in read_local(args.input))
    problems = []
    found = set()
    for problem in loaded:
        identity = problem.task.id
        if selected and identity not in selected:
            continue
        if identity in found:
            raise ValueError(f"duplicate problem id: {identity}")
        problems.append(problem)
        found.add(identity)
    if not problems or (selected - found):
        missing = ", ".join(sorted(selected - found))
        raise ValueError(f"requested problems missing: {missing or '(no tasks)'}")
    from .learning import read_policy
    policy = read_policy(args.policy) if args.policy else {"profile": "balanced", "examples": []}
    model = Qwen(key, profile=policy["profile"], bank=policy["examples"]) if key and args.rounds and not args.offline else None
    budget = ContestBudget(tests=args.tests, seconds=args.seconds, rounds=args.rounds,
                           max_tokens=args.max_tokens, qwen_timeout=args.qwen_timeout,
                           generator_runs=args.generator_runs, shrink_steps=args.shrink_steps,
                           seed=args.seed, profile=policy.get("schedule", policy["profile"]))
    archive, report = Campaign(args.out_dir).run(
        problems, budget, model, testlib=args.testlib, trusted_only=args.trusted_only,
    )
    print(json.dumps({"archive": str(archive), "report": str(args.out_dir / "report.json"),
                      **{key: report[key] for key in ("archive_entries", "provisional_entries",
                                                     "qwen_calls", "qwen_tokens", "verdicts")}},
                     ensure_ascii=False, indent=2))
    if args.submit:
        submit(client, archive, report, args.out_dir)


def submit(client: OfficialClient, archive: Path, report: dict, out: Path) -> None:
    from zipfile import ZipFile

    with ZipFile(archive) as entries:
        if sorted(entries.namelist()) != sorted(report["entries"]):
            raise ValueError("archive and report disagree")
        for name, row in report["entries"].items():
            if hashlib.sha256(entries.read(name)).hexdigest() != row["input_sha256"]:
                raise ValueError(f"archive input differs from the verified witness: {name}")
    if not report["archive_entries"]:
        raise ValueError("no counterexamples to submit")
    if report["inferred_ids"]:
        raise ValueError("submission blocked: source must explicitly identify every exported solution number")
    receipt = client.submit(archive)
    atomic_json(out / "receipt.json", receipt)
    print(json.dumps({"submission": receipt}, ensure_ascii=False))


def configure(subcommands, *, positive, nonnegative, seconds) -> None:
    command = subcommands.add_parser("contest", help="run the HSE × Avito campaign with Qwen Coder")
    command.add_argument("--policy", type=Path, help="validated prompt/schedule and train-only examples")
    source = command.add_mutually_exclusive_group(required=True)
    source.add_argument("--input", type=Path, help="local problem JSON or JSONL")
    source.add_argument("--live", action="store_true", help="fetch problem data via official client.py")
    source.add_argument("--upload-existing", action="store_true", help="submit the existing archive and report")
    command.add_argument("--problem", action="append", help="select a numbered task, repeat to select several")
    command.add_argument("--client", type=Path, help="official client.py downloaded from the contest site")
    command.add_argument("--out-dir", type=Path, required=True, help="separate output directory per stage")
    command.add_argument("--testlib", type=Path)
    command.add_argument("--submit", action="store_true", help="send the resulting ZIP through client.py")
    command.add_argument("--offline", action="store_true", help="disable Qwen for a local baseline")
    command.add_argument("--trusted-only", action="store_true", help="exclude witnesses relying on Qwen validation")
    command.add_argument("--tests", type=positive, default=72, help="input budget per task")
    command.add_argument("--seconds", type=seconds, default=120, help="wall-time budget per task")
    command.add_argument("--rounds", type=nonnegative, default=2, help="Qwen call budget per task")
    command.add_argument("--max-tokens", type=positive, default=4096, help="response token cap per call")
    command.add_argument("--qwen-timeout", type=seconds, default=40)
    command.add_argument("--generator-runs", type=nonnegative, default=12)
    command.add_argument("--shrink-steps", type=nonnegative, default=8)
    command.add_argument("--seed", type=int, default=0)

    def guarded(args):
        try:
            run(args)
        except (ClientError, subprocess.TimeoutExpired, AttributeError, TypeError) as error:
            raise ValueError(str(error)) from error

    command.set_defaults(function=guarded)

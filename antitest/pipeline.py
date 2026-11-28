"""Shared evaluation path for tournament Qwen, learned retrieval and local search."""
from __future__ import annotations

import hashlib
import json
import statistics
from collections import Counter, defaultdict
from dataclasses import asdict, replace
from pathlib import Path
from tempfile import TemporaryDirectory

from .contest import ContestBudget, ContestSearch
from .datasets import rows as read_rows
from .hse import ContestTask, Pair, atomic_json, token
from .learning import PROFILES, corpus, public_task
from .qwen import MODEL, Qwen
from .runner import Runner
from .training import compact, train


def measure(tasks, budget, model, testlib):
    results = []
    for raw in tasks:
        task = public_task(raw)
        control = next((r for r in task.references if r not in task.candidates), None)
        pairs = [('incorrect', c) for c in task.candidates]
        if control:
            pairs.append(('control', control))
        with TemporaryDirectory(prefix='antitest-eval-') as tmp:
            runner = Runner(Path(tmp), testlib)
            for role, program in pairs:
                # Leave-one-reference-out also removes its source from Qwen's author context.
                refs = tuple(r for r in task.references if r != program)
                local = replace(task, references=refs)
                group = ContestTask(local, (Pair('1', program),))
                w = {}
                before = runner.deadline
                try:
                    report = ContestSearch(group, runner, replace(budget, min_references=min(2, max(1, len(set(refs))))),
                                           model, set(), w.__setitem__, trusted_only=True).run()
                finally:
                    runner.deadline = before
                witness = next(iter(w.values()), {})
                counts = Counter()
                for k, v in report['verdicts_by_strategy'].items():
                    counts[k.rsplit(':', 1)[-1]] += v
                results.append({'task': task.id, 'group': task.metadata['group_key'], 'candidate': program.id,
                                'role': role, 'verdict': witness.get('verdict', 'NO_RESULT'), 'witness': witness or None,
                                'tests': report['tested_inputs'], 'counts': dict(counts), 'time_ms': report['elapsed_ms'],
                                'first_ms': report['first_counterexample_ms'].get('1'), 'calls': report['qwen_calls'],
                                'tokens': report['qwen_tokens'], 'errors': report['qwen_errors'], 'stop': report['stop'],
                                'compile_errors': report['compile_errors']})
    return {'metrics': summarize(results), 'pairs': results}


def summarize(runs):
    bad = [r for r in runs if r['role'] == 'incorrect']
    ok = [r for r in runs if r['role'] == 'control']
    def confirmed(r): return r['verdict'] in ('WA', 'RE')
    usable = [r for r in ok if any(k in r['counts'] for k in ('PASS', 'WA', 'RE', 'TLE_LOCAL'))]
    wins = [r for r in bad if confirmed(r)]
    per_group = defaultdict(list)
    for r in bad:
        per_group[r['group']].append(int(confirmed(r)))
    calls = sum(r['calls'] for r in runs)
    total = sum(r['tests'] for r in runs)
    invalid = sum(r['counts'].get('INVALID', 0) for r in runs)
    return {'incorrect': len(bad), 'wa_re': len(wins), 'solve_rate': len(wins) / len(bad) if bad else None,
            'macro_family_solve': statistics.mean(statistics.mean(x) for x in per_group.values()) if per_group else None,
            'local_tle': sum(r['verdict'] == 'TLE_LOCAL' for r in bad), 'controls': len(ok),
            'judgeable_controls': len(usable), 'false_positives': sum(confirmed(r) for r in ok),
            'control_local_tle': sum(r['verdict'] == 'TLE_LOCAL' for r in ok),
            'fpr': sum(confirmed(r) for r in usable) / len(usable) if usable else None,
            'valid_rate': (total - invalid) / total if total else None, 'tests': total, 'qwen_calls': calls,
            'qwen_tokens': sum(r['tokens'] for r in runs), 'qwen_errors': sum(len(r['errors']) for r in runs),
            'median_first_ms': statistics.median(r['first_ms'] for r in wins) if wins else None}


def paired(left, right):
    def solved(report):
        return {(r['task'], r['candidate'])
                for r in report['pairs'] if r['role'] == 'incorrect' and r['verdict'] in ('WA', 'RE')}
    a, b = solved(left), solved(right)
    return {'newly_solved': sorted(b - a), 'lost': sorted(a - b), 'net_pairs': len(b) - len(a)}


def run(args):
    from .__main__ import save_text
    key = token(None) if args.mode == 'qwen' else None
    if args.mode == 'qwen' and not key:
        raise ValueError('set TEAM_API_KEY or HACK_TOKEN for Qwen')
    groups = corpus(args.dataset)
    if any(not any(t.candidates for t in tasks) for tasks in groups.values()):
        raise ValueError(
            'train, dev and test each need tasks with candidates; set metadata.split and group related problems')
    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    profiles = list(dict.fromkeys(args.profiles.split(',')))
    if not profiles or set(profiles) - PROFILES.keys():
        raise ValueError('unknown profile')
    budget = ContestBudget(tests=args.tests, seconds=args.seconds, rounds=args.rounds if key else 0,
                           max_tokens=args.max_tokens, seed=args.seed, shrink_steps=args.shrink_steps,
                           generator_runs=args.generator_runs, qwen_timeout=args.timeout)
    if args.mode == 'qwen' and budget.rounds == 0:
        raise ValueError('Qwen evaluation needs at least one round')
    if args.teacher and not key:
        raise ValueError('teacher ablation requires --mode qwen')
    augmented, logs = train(groups['train'], budget, args.examples_per_candidate, args.testlib,
                            list(read_rows(args.teacher)) if args.teacher else None,
                            Qwen(key) if key else None, args.train_calls)
    bank = compact(augmented)
    base = compact([r for r in augmented if not r['source'].startswith('gemini:')])
    save_text(out / 'train.verified.jsonl', (json.dumps(r, ensure_ascii=False) + '\n' for r in bank))
    atomic_json(out / 'train-report.json', logs)

    def experiment(split, profile, examples, online):
        model = Qwen(key, profile=profile, bank=examples) if online else None
        schedule = 'balanced' if online else profile
        return measure(groups[split], replace(budget, profile=schedule,
                       rounds=budget.rounds if online else 0), model, args.testlib)
    dev = {}
    for name in profiles:
        dev[name] = experiment('dev', name, base, bool(key))
        atomic_json(out / f'dev-{name}.json', dev[name])

    def rank(name):
        m = dev[name]['metrics']
        return (-m['false_positives'], -m['control_local_tle'], m['judgeable_controls'], m['macro_family_solve'],
                m['wa_re'], -m['qwen_errors'], -m['qwen_tokens'], -m['tests'])
    eligible = [name for name in profiles if dev[name]['metrics']['judgeable_controls'] > 0]
    if key:
        eligible = [n for n in eligible if any(r['calls'] and not r['errors'] for r in dev[n]['pairs'])]
    if not eligible:
        raise ValueError('no evaluable dev profile; check dev data, API errors and reports')
    champion = max(eligible, key=rank)
    with args.dataset.open("rb") as dataset_file:
        dataset_sha = hashlib.file_digest(dataset_file, "sha256").hexdigest()

    def policy(examples):
        return {'schema': 1, 'model': MODEL, 'profile': champion, 'examples': examples, 'selection_mode': args.mode,
                'schedule': 'balanced' if key else champion, 'dataset_sha256': dataset_sha, 'seed': args.seed}
    # Freeze the winner before touching test.
    promote_teacher = False
    if args.teacher:
        comparison = experiment('dev', champion, bank, True)
        atomic_json(out / 'dev-teacher.json', comparison)
        dev['teacher'] = comparison
        before, after = dev[champion]['metrics'], comparison['metrics']
        promote_teacher = (any(r['source'].startswith('gemini:') for r in bank)
                           and after['qwen_calls'] > 0 and after['qwen_errors'] == 0 and after['false_positives'] <= before['false_positives']
                           and after['judgeable_controls'] >= before['judgeable_controls']
                           and after['control_local_tle'] <= before['control_local_tle']
                           and after['macro_family_solve'] >= before['macro_family_solve']
                           and after['wa_re'] > before['wa_re'])
        atomic_json(out / 'policy-qwen-only.json', policy(base))
        atomic_json(out / 'policy-with-gemini.json', policy(bank))
    atomic_json(out / 'policy.json', policy(bank if promote_teacher else base))
    held = {'local': experiment('test', 'balanced', [], False)}
    if key:
        held['qwen_plain'] = experiment('test', 'balanced', [], True)
        held['qwen_tuned'] = experiment('test', champion, base, True)
        if args.teacher:
            held['qwen_tuned_teacher'] = experiment('test', champion, bank, True)
    else:
        held['local_selected'] = held['local'] if champion == 'balanced' else experiment(
            'test', champion, [], False)
    for name, r in held.items():
        atomic_json(out / f'test-{name}.json', r)
    comparisons = {}
    if key:
        comparisons['tuned_vs_plain'] = paired(held['qwen_plain'], held['qwen_tuned'])
        if args.teacher:
            comparisons['gemini_added'] = paired(held['qwen_tuned'], held['qwen_tuned_teacher'])
    else:
        comparisons['schedule'] = paired(held['local'], held['local_selected'])
    summary = {'mode': args.mode, 'seed': args.seed, 'budget_per_pair': asdict(budget), 'winning_profile': champion,
               'dataset_sha256': policy(base)['dataset_sha256'], 'train_rows': len(bank), 'local_rows': sum(r['source'] == 'local' for r in bank),
               'qwen_rows': sum(r['source'].startswith('qwen:') for r in bank), 'teacher_promoted_on_dev': promote_teacher,
               'training_qwen_calls': sum(log['counts'].get('qwen_calls', 0) for log in logs),
               'training_qwen_tokens': sum(log['counts'].get('qwen_tokens', 0) for log in logs),
               'teacher_rows_after_dedup': sum(r['source'].startswith('gemini:') for r in bank),
               'split_tasks': {s: [t.id for t in ts] for s, ts in groups.items()},
               'dev': {s: r['metrics'] for s, r in dev.items()}, 'test': {s: r['metrics'] for s, r in held.items()},
               'paired': comparisons}
    atomic_json(out / 'summary.json', summary)
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    if key and any(not any(p['calls'] and not p['errors'] for p in item['pairs'])
                   for k, item in held.items() if k != 'local'):
        raise ValueError('incomplete Qwen holdout; model lift cannot be estimated (see pair reports)')


def configure(commands, positive, nonnegative, seconds):
    p = commands.add_parser(
        'pipeline',
        help='train-only augmentation, dev selection and paired held-out benchmark')
    p.add_argument('dataset', type=Path)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--mode', choices=['offline', 'qwen'], default='offline')
    p.add_argument('--teacher', type=Path, help='verified output of gemini-teacher')
    p.add_argument('--profiles', default=','.join(PROFILES))
    p.add_argument('--tests', type=positive, default=20)
    p.add_argument('--seconds', type=seconds, default=30)
    p.add_argument('--train-calls', type=nonnegative, default=16,
                   help='global cap for Qwen training augmentation')
    p.add_argument('--examples-per-candidate', type=positive, default=3)
    p.add_argument('--rounds', type=nonnegative, default=2)
    p.add_argument('--max-tokens', type=positive, default=4096)
    p.add_argument('--shrink-steps', type=nonnegative, default=4)
    p.add_argument('--generator-runs', type=nonnegative, default=8)
    p.add_argument('--timeout', type=seconds, default=35)
    p.add_argument('--seed', type=int, default=23)
    p.add_argument('--testlib', type=Path)
    p.set_defaults(function=run)
    from .gemini_teacher import MODEL as GEMINI, teach
    p = commands.add_parser(
        'gemini-teacher',
        help='build a separate, execution-verified teacher corpus for Qwen')
    p.add_argument('dataset', type=Path)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--model', default=GEMINI)
    p.add_argument('--max-calls', type=positive, default=32)
    p.add_argument('--timeout', type=seconds, default=45)
    p.add_argument('--seconds', type=seconds, default=15)
    p.add_argument('--testlib', type=Path)
    p.set_defaults(function=teach)

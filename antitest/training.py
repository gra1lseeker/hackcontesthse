"""Verify and retain training witnesses. No model supplies verdicts or expected output."""
from __future__ import annotations

import time
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory

from .agents import Proposal, interleave
from .learning import digest, normalized, proposals
from .qwen import MODEL, QwenError
from .oracle import OracleAgent, TOOL_LIMITS
from .runner import BudgetExpired, BuildError, Runner


def native_proposals(task, seed, runner):
    def generated():
        if not task.generator:
            return
        for args in (task.generator_args or ((),))[:12]:
            try:
                result = runner.run(task.generator, TOOL_LIMITS, args=args)
            except BuildError:
                return
            if result.status == 'ok':
                yield Proposal(result.stdout, 'dataset_generator', 'supplied generator')
    yield from interleave((
        proposals(task, 'balanced', seed),
        (Proposal(s.input, s.origin, 'recorded training input') for s in task.seeds),
        proposals(task, 'structure', seed + 1), generated()
    ))


def verify(task, candidate, suggestions, runner, tests, limit, source):
    # For external generated inputs, require either the official answer or two
    # different reference programs agreeing. Supplied validators run in the sandbox.
    oracle = OracleAgent(task, runner, 2)
    seen = set()
    rows = []
    counts = Counter()
    for p in suggestions:
        if len(seen) >= tests or len(rows) >= limit:
            break
        if time.monotonic() >= runner.deadline:
            raise BudgetExpired
        if p.input in seen:
            continue
        seen.add(p.input)
        result = oracle.judge(p.input, candidate)
        counts[result.verdict] += 1
        if result.verdict not in ('WA', 'RE'):
            continue
        oracle.evict(p.input)
        replay = oracle.judge(p.input, candidate)
        if (result.verdict, result.expected, result.observed) != (
                replay.verdict, replay.expected, replay.observed):
            counts['UNSTABLE'] += 1
            continue
        # Large witnesses can be replayed via normal search; short examples fit the prompt.
        if max(len(p.input), len(result.expected or ''), len(result.observed or '')) > 1000:
            counts['OVER_DEMO_LIMIT'] += 1
            continue
        terms = normalized(
            task.statement +
            ' ' +
            ' '.join(
                task.metadata.get(
                    'tags',
                    [])) +
            ' ' +
            candidate.code).split()
        evidence = {'source': source, 'task': task.id, 'candidate': candidate.id, 'group': task.metadata['group_key'],
                    'statement': task.statement[:650], 'candidate_excerpt': candidate.code[:650],
                    'language': candidate.language, 'statement_key': digest(normalized(task.statement)), 'terms': sorted(set(terms))[:250],
                    'input': p.input, 'expected': result.expected, 'observed': result.observed, 'verdict': result.verdict,
                    'strategy': p.hypothesis if source != 'local' else p.strategy, 'repeat_runs': 2,
                    'input_sha256': digest(p.input), 'split': 'train',
                    'oracle': 'official' if any(s.official and s.input == p.input and s.output is not None for s in task.seeds) else 'reference_agreement'}
        rows.append(evidence)
    return rows, counts


def train(tasks, budget, limit, testlib, extra=None, model=None, max_model_calls=0):
    from collections import defaultdict
    extra_by_pair = defaultdict(list)
    for row in extra or []:
        extra_by_pair[row['task'], row['candidate']].append(row)
    model_calls = 0
    bank = []
    logs = []
    for task in tasks:
        with TemporaryDirectory(prefix='antitest-train-') as tmp:
            runner = Runner(Path(tmp), testlib)
            for candidate in task.candidates:
                counts = Counter()
                try:
                    runner.deadline = time.monotonic() + budget.seconds
                    rows, local = verify(task, candidate, native_proposals(task, budget.seed, runner),
                                         runner, budget.tests, limit, 'local')
                    bank.extend(rows)
                    counts.update(local)
                    if model and model_calls < max_model_calls:
                        model_calls += 1
                        counts['qwen_calls'] += 1
                        context = {'round': 1, 'statement': task.statement[:24000], 'group': task.metadata['group_key'],
                                   'candidates': [{'code': candidate.code[:14000], 'language': candidate.language}],
                                   'comparison': task.comparison, 'validator_needed': False,
                                   'feedback': [{'tested': dict(local), 'found': [r['input'] for r in rows]}],
                                   'training_goal': 'Give up to eight diverse literal stdin cases for this candidate. Omit validator and generator.'}
                        try:
                            plan = model.plan(context, budget.qwen_timeout, budget.max_tokens)
                            counts['qwen_tokens'] += plan.tokens
                            runner.deadline = time.monotonic() + budget.seconds
                            verified, stats = verify(task, candidate, (Proposal(s, 'qwen', plan.strategy or 'targeted test')
                                                                       for s in plan.tests), runner, 8, limit, 'qwen:' + MODEL)
                            bank.extend(verified)
                            counts.update({'qwen_' + k: v for k, v in stats.items()})
                        except QwenError:
                            counts['qwen_errors'] += 1
                    # Imported teacher results are re-executed against the current corpus.
                    for row in extra_by_pair.get((task.id, candidate.id), []):
                        source = row.get('source', '')
                        if not source.startswith('gemini:') or row.get('split') != 'train':
                            continue
                        runner.deadline = time.monotonic() + budget.seconds
                        p = Proposal(row['input'], 'teacher', row['strategy'])
                        verified, stats = verify(task, candidate, [p], runner, 1, 1, source)
                        if verified:
                            bank.extend(verified)
                        counts.update({'teacher_' + k: v for k, v in stats.items()})
                except BudgetExpired:
                    counts['BUDGET_EXPIRED'] += 1
                logs.append({'task': task.id, 'candidate': candidate.id, 'counts': dict(counts)})
    return bank, logs


def compact(bank):
    # Per-failure diversity, then size. Deduplicate identical evidence from both providers.
    chosen = {}
    for row in sorted(bank, key=lambda r: (len(r['input']), r['source'] != 'local', r['input'])):
        k = row['task'], row['candidate'], row['input']
        chosen.setdefault(k, row)
    return list(chosen.values())

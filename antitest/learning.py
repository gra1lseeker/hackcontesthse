"""Split ownership, proposal schedules and compact train-only retrieval."""
from __future__ import annotations

import hashlib
import math
from collections import Counter
import json
import random
import re
from dataclasses import replace
from pathlib import Path

from .agents import ComplexityAgent, GeneratorAgent, Proposal, interleave
from .datasets import load
from .structured import Route, RangeSum
from .sources import canonical

PROFILES = {
    "balanced": "Cover distinct semantic boundaries first. For each candidate identify a specific condition where its computed state could diverge from the specification.",
    "invariants": "Trace the smallest input on which an invariant changes. Contrast strict/non-strict comparison, empty/nonempty state, indexing and arithmetic width. Construct inputs that distinguish competing implementations.",
    "structure": "Vary structure while keeping constraints valid: ordering, repetition, disconnected components and overlapping ranges. Construct a pair differing in one relevant property. Include a larger legal instance only if asymptotic behavior motivates it.",
}
ROLES = ("Analyze specifications and submissions. Derive a hypothesis per remaining solution, then design complementary inputs.",
         "Critique the previous hypotheses using actual execution feedback. Target surviving solutions and previously uncovered conditions. Avoid replaying passing inputs.")
# Select reviewed generators only when their complete statement matches.
KNOWN = {
    "82eac74239fd0c39c10021004b122a7482b0b8d065afec89265e17435d6c1205": Route(),
    "671ffd25274360f21479fd14c13b564aed596766c354a069559dcdb8865b8fc9": RangeSum(),
}


def digest(s):
    return hashlib.sha256(s.encode()).hexdigest()


def normalized(s):
    return ' '.join(re.findall(r'\w+', s.casefold()))


def family(t):
    return str(t.metadata.get('family') or digest(normalized(t.statement)))


def public_task(t):
    # Explicit allowlist. Unknown origins, hidden dataset tests and imported hacks
    # are withheld from dev/test generation, retrieval and feedback.
    return replace(t, seeds=tuple(s for s in t.seeds if s.official and s.origin in
                                  {'sample', 'contest_sample', 'public_tests', 'statement_sample'}))


def corpus(path):
    tasks = list(load(path))
    ids = [t.id for t in tasks]
    if len(set(ids)) != len(ids):
        raise ValueError("duplicate task ids; normalize or merge before splitting")
    parent = list(range(len(tasks)))

    def root(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i
    owners = {}
    for i, t in enumerate(tasks):
        keys = [('statement', digest(normalized(t.statement))), ('family', family(t))]
        canonical_id = canonical(t)
        if canonical_id:
            keys.append(('canonical', canonical_id))
        keys.extend(('candidate', c.id) for c in t.candidates if len(c.code.strip()) >= 100)
        for key in keys:
            if key in owners:
                parent[root(i)] = root(owners[key])
            else:
                owners[key] = i
    groups = {}
    for i, t in enumerate(tasks):
        groups.setdefault(root(i), []).append(t)
    result = {'train': [], 'dev': [], 'test': []}
    for group in groups.values():
        labels = {str(t.metadata['split']).lower() for t in group if t.metadata.get('split')}
        labels = {'dev' if s in ('validation', 'val', 'valid') else s for s in labels}
        if labels - result.keys() or len(labels) > 1:
            raise ValueError(f"conflicting/unknown splits for {group[0].id}: {sorted(labels)}")
        group_key = min(family(t) for t in group)
        bucket = int(digest(group_key)[:8], 16) % 100
        split = next(iter(labels), 'train' if bucket < 70 else 'dev' if bucket < 85 else 'test')
        for t in group:
            result[split].append(replace(t, metadata={**t.metadata, 'group_key': group_key, 'split': split}))
    return result


def reviewed(task):
    return KNOWN.get(digest(task.statement))


def proposals(task, profile, seed):
    agent = GeneratorAgent()
    fmt = reviewed(task)
    if fmt:
        target = (Proposal(data.decode(), 'structure', key)
                  for key, items in fmt.targeted().items() for data in items)
        rng = random.Random(seed)
        rand = (Proposal(fmt.random_case(rng).decode(), 'structured_random', 'structure') for _ in range(128))
        yield from interleave((rand, target) if profile == 'structure' else (target, rand))
    domain = task.domain
    if domain:
        streams = {'edges': agent.edges(domain), 'small': agent.exhaustive(domain), 'mutate': agent.mutations(task),
                   'random': agent.random_cases(domain, seed), 'stress': ComplexityAgent().proposals(domain)}
        order = {'balanced': ['edges', 'small', 'mutate', 'random', 'stress'],
                 'invariants': ['small', 'edges', 'random', 'mutate', 'stress'],
                 'structure': ['mutate', 'random', 'edges', 'stress', 'small']}[profile]
        yield from interleave(streams[k] for k in order)


def few_shots(bank, statement, code, group=None, limit=3):
    banned = digest(normalized(statement))
    terms = set(normalized(statement + ' ' + code).split())
    frequency = Counter(word for row in bank for word in set(row['terms']))
    weights = {word: math.log1p((len(bank) + 0.5) / (freq + 0.5)) for word, freq in frequency.items()}
    choices = []
    for row in bank:
        if row['statement_key'] == banned or (group and row['group'] == group):
            continue
        words = set(row['terms'])
        score = sum(weights[w] for w in words & terms) / math.sqrt(max(1, len(words)))
        if score:
            choices.append((-score, len(row['input']), row['candidate'], row))
    used = set()
    found = []
    for _, __, ___, row in sorted(choices, key=lambda x: x[:3]):
        key = (row['group'], row['strategy'])
        if key in used:
            continue
        used.add(key)
        found.append({k: row[k] for k in ('statement', 'candidate_excerpt', 'language',
                     'strategy', 'input', 'verdict', 'expected', 'observed') if k in row})
        if len(found) >= limit:
            break
    return found


def read_policy(path):
    from .qwen import MODEL
    policy = json.loads(Path(path).read_text())
    if policy.get('schema') != 1 or policy.get('profile') not in PROFILES or policy.get('model') != MODEL:
        raise ValueError('incompatible Qwen policy')
    if policy.get('schedule', policy['profile']) not in PROFILES:
        raise ValueError('unknown local schedule')
    if not isinstance(policy.get('examples'), list):
        raise ValueError('missing examples')
    return policy


def enrich(context, profile, bank):
    from . import rag
    code = ' '.join(c.get('code', '') for c in context.get('candidates', []))
    statement = context.get('statement', '')
    round_num = max(1, int(context.get('round', 1)))
    # При каждом новом раунде сдвигаем окно через exclude_ids, чтобы модель получала свежие гипотезы
    excluded: set[str] = set()
    for _ in range(min(round_num - 1, 3)):
        prev = rag.retrieve(statement, code, top_k=3, exclude_ids=excluded)
        excluded.update(c.id for c in prev)
    rag_cards = rag.retrieve(statement, code, top_k=5, exclude_ids=excluded)
    return {
        **context,
        'role': context.get('specialist_mandate') or ROLES[min(round_num - 1, 1)],
        'search_instruction': PROFILES[profile],
        'rag_hypotheses': [{'id': c.id, 'category': c.category, 'title': c.title, 'hint': c.hint} for c in rag_cards],
        'training_examples': few_shots(bank, statement, code, context.get('group')),
        'example_use': 'These are analogies from other training problems. Derive fresh stdin matching the current specification.',
    }

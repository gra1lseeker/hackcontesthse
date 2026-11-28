"""Stream public competition corpora and join literal Codeforces hacks by problem identity."""
from __future__ import annotations

import ast
import itertools
import json
import re
from collections import Counter, defaultdict
from dataclasses import replace
from pathlib import Path

from .datasets import ADAPTERS, language, load, rows
from .models import Program, Seed

HUB = {
    'codecontests': ('deepmind/code_contests', 'default'),
    'codecontests-plus': ('ByteDance-Seed/Code-Contests-Plus', 'default'),
    'apps': ('codeparrot/apps', 'all'),
}


def cf_id(contest, index):
    if re.fullmatch(r'[1-9]\d*', str(contest)) and re.fullmatch(r'[A-Z][0-9A-Z]*', str(index).upper()):
        return f'cf/{contest}/{str(index).upper()}'
    return None


def canonical(task):
    if task.metadata.get('canonical_id'):
        return task.metadata['canonical_id']
    if task.id.startswith('codecontests/'):
        m = re.fullmatch(r'codecontests/(\d+)_?([A-Za-z][A-Za-z0-9]*)', task.id)
    else:
        m = re.fullmatch(r'codecontests-plus/codeforces/(\d+)_?([A-Za-z][A-Za-z0-9]*)', task.id, re.I)
    return cf_id(*m.groups()) if m else None


def record(task):
    return json.dumps(task.as_dict(), ensure_ascii=False) + '\n'


def fetch(args):
    from .__main__ import save_text
    try:
        from datasets import load_dataset
        from huggingface_hub import HfApi, hf_hub_url
    except ImportError as exc:
        raise ValueError('public corpus fetch requires pip install datasets huggingface_hub pyarrow') from exc
    repo, config = HUB[args.source]
    revision = HfApi().dataset_info(repo, revision=args.revision).sha
    if args.source == 'apps':
        if args.split not in {'train', 'test'}:
            raise ValueError('APPS provides train and test')
        url = hf_hub_url(repo, args.split + '.jsonl', repo_type='dataset', revision=revision)
        stream = load_dataset('json', data_files={args.split: url}, split=args.split, streaming=True)
    else:
        stream = load_dataset(repo, config, split=args.split, revision=revision, streaming=True)
    counts = Counter()

    def converted():
        for row in itertools.islice(stream, args.max_rows):
            counts['read'] += 1
            try:
                task = ADAPTERS[args.source](row, args.solution_cap)
            except (ValueError, TypeError, AttributeError, KeyError, OverflowError):
                counts['rejected'] += 1
                continue
            split = {'validation': 'dev', 'valid': 'dev', 'test': 'test', 'train': 'train'}.get(args.split)
            if not split:
                raise ValueError('source split needs an explicit train/dev/test assignment')
            meta = {**task.metadata, 'split': split, 'hf_repo': repo, 'hf_revision': revision}
            key = canonical(task)
            if key:
                meta['canonical_id'] = key
            counts['written'] += 1
            yield record(replace(task, metadata=meta))
        if not counts['written']:
            raise ValueError('no usable rows from source')
    save_text(args.out, converted())
    print(json.dumps({'repo': repo, 'revision': revision, **counts}))


def linked_candidate(row):
    code = row.get('source')
    number = str(row.get('submission_id', ''))
    if not isinstance(code, str) or not code.strip() or len(code.encode()) > 256 * 1024 or not number.isdigit():
        return None
    expected = f"https://codeforces.com/contest/{row['contest_id']}/submission/{number}"
    if row.get('source_url') != expected:
        return None
    lang = language(row.get('language'))
    if not lang and not row.get('language'):
        if re.search(r'^\s*#\s*include\s*[<"]', code, re.M):
            lang = 'cpp17'
        elif re.search(r'\b(?:input|print)\s*\(|\b(?:def|import)\s+', code):
            try:
                ast.parse(code)
                lang = 'python3'
            except (SyntaxError, ValueError, RecursionError):
                return None
    return Program(lang, code) if lang else None


def attach(args):
    from .__main__ import save_text
    by_id = defaultdict(dict)
    submissions = defaultdict(dict)
    counts = Counter()
    for row in rows(args.hacks):
        counts['read'] += 1
        key = cf_id(row.get('contest_id'), row.get('problem_index'))
        data = row.get('test_input')
        if (row.get('verdict') != 'HACK_SUCCESSFUL' or row.get('test_kind') != 'manual'
                or not key or not isinstance(data, str) or not data or len(data.encode()) > 4 * 1024 * 1024):
            counts['ineligible'] += 1
            continue
        by_id[key].setdefault(data, Seed(data, None, 'cf_hack/' + str(row.get('hack_id')), False))
        program = linked_candidate(row)
        if program:
            submissions[key][program] = row['source_url']
    matched = set()

    def joined():
        for task in load(args.dataset):
            key = canonical(task)
            if key in by_id:
                matched.add(key)
                additions = tuple(by_id[key].values())
                linked = submissions[key]
                provenance = dict(task.metadata.get('cf_submissions', {}))
                provenance.update({prog.id: url for prog, url in linked.items()})
                combined = tuple(dict.fromkeys((*task.candidates, *linked)))
                counts['added_candidates'] += len(combined) - len(task.candidates)
                task = replace(task, seeds=tuple(dict.fromkeys((*task.seeds, *additions))), candidates=combined,
                               metadata={**task.metadata, 'canonical_id': key, 'cf_submissions': provenance})
                counts['attached'] += len(additions)
            yield record(task)
    save_text(args.out, joined())
    print(json.dumps({**counts, 'unmatched_problem_ids': sorted(set(by_id) - matched)}))


def configure(commands, positive):
    p = commands.add_parser(
        'fetch-corpus',
        help='stream and normalize a public source at a resolved revision')
    p.add_argument('source', choices=HUB)
    p.add_argument('--split', default='train')
    p.add_argument('--revision', default='main')
    p.add_argument('--max-rows', type=positive, default=100)
    p.add_argument('--solution-cap', type=positive, default=8)
    p.add_argument('--out', type=Path, required=True)
    p.set_defaults(function=fetch)
    p = commands.add_parser(
        'attach-hacks',
        help='join previous cf-hacks JSONL with an existing problem corpus')
    p.add_argument('dataset', type=Path)
    p.add_argument('--hacks', type=Path, required=True)
    p.add_argument('--out', type=Path, required=True)
    p.set_defaults(function=attach)

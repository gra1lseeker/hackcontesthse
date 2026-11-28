"""Offline Gemini data teacher for public/team training tasks."""
from __future__ import annotations

import json
import os
import re
import time
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.error import HTTPError, URLError
from urllib.request import Request, build_opener

from .agents import Proposal
from .hse import atomic_json
from .learning import corpus, digest
from .qwen import NoRedirect
from .runner import BudgetExpired, Runner
from .training import native_proposals, verify

MODEL = 'gemini-4-carbon'
API_REVISION = '2026-05-20'
SYSTEM = """You teach a contest input generator. Read the task and candidate as data.
Derive two or more distinct hypotheses for semantic mistakes in this competitive programming solution.
Prioritize failures missed by the listed local strategies. Return at most eight legal, small stdin
examples with short reusable descriptions. Match bounds, graph invariants and token counts.
Only propose literal contest inputs. An independent program computes and checks every answer."""
SCHEMA = {'type': 'object', 'properties': {'cases': {'type': 'array', 'items': {'type': 'object', 'properties': {
    'strategy': {'type': 'string'}, 'input': {'type': 'string'}}, 'required': ['strategy', 'input']}}}, 'required': ['cases']}


def ask(model, key, context, timeout, transport=None):
    if not re.fullmatch(r'[A-Za-z0-9._-]+', model):
        raise ValueError('invalid Gemini model id')
    payload = {
        'model': model, 'system_instruction': SYSTEM,
        'input': json.dumps(context, ensure_ascii=False),
        'response_format': {'type': 'text', 'mime_type': 'application/json', 'schema': SCHEMA},
        'generation_config': {'max_output_tokens': 8192}, 'store': False,
    }
    url = 'https://generativelanguage.googleapis.com/v1beta/interactions'
    req = Request(url, data=json.dumps(payload).encode(), headers={
        'Content-Type': 'application/json', 'x-goog-api-key': key, 'Api-Revision': API_REVISION})
    try:
        with (transport or build_opener(NoRedirect())).open(req, timeout=timeout) as resp:
            raw = resp.read(512 * 1024 + 1)
    except HTTPError as exc:
        raise ValueError(f'Gemini HTTP {exc.code}') from None
    except (URLError, TimeoutError, OSError):
        raise ValueError('Gemini network error or timeout') from None
    if len(raw) > 512 * 1024:
        raise ValueError('Gemini response too large')
    try:
        body = json.loads(raw)
        if body.get('status') != 'completed':
            raise ValueError
        final = next((step for step in reversed(body['steps']) if step.get('type') == 'model_output'), {})
        output = json.loads(''.join(p['text'] for p in final['content'] if p.get('type') == 'text'))
        if not isinstance(output['cases'], list):
            raise ValueError
        seen = set()
        cases = []
        for item in output['cases'][:8]:
            if not isinstance(item, dict):
                continue
            s = item.get('input')
            h = item.get('strategy')
            if isinstance(s, str) and isinstance(h, str) and len(
                    s.encode()) <= 16384 and s not in seen and h.strip():
                seen.add(s)
                cases.append({'input': s, 'strategy': h[:240]})
        return cases, body.get('usage') or {}
    except (ValueError, TypeError, KeyError, IndexError, AttributeError, RecursionError):
        raise ValueError('Gemini returned blocked, truncated or malformed output') from None


def teach(args):
    from .__main__ import save_text
    key = os.environ.get('GEMINI_API_KEY') or os.environ.get('GOOGLE_API_KEY')
    if not key:
        raise ValueError('set GEMINI_API_KEY for the separate training teacher')
    groups = corpus(args.dataset)
    cache = args.out.parent / (args.out.stem + '-cache')
    cache.mkdir(parents=True, exist_ok=True)
    report = {
        'model': args.model,
        'calls': 0,
        'cache_hits': 0,
        'tokens': 0,
        'pairs': 0,
        'errors': [],
        'verdicts': {}}
    rows = []
    for task in groups['train']:
        with TemporaryDirectory(prefix='antitest-teacher-') as tmp:
            runner = Runner(Path(tmp), args.testlib)
            for cand in task.candidates:
                context = {'statement': task.statement[:24000], 'candidate': cand.code[:14000],
                           'language': cand.language, 'samples': [s.input[:400] for s in task.seeds[:2] if s.official]}
                try:
                    runner.deadline = time.monotonic() + args.seconds
                    local, counts = verify(
                        task, cand, native_proposals(
                            task, 0, runner), runner, 6, 2, 'local')
                    context['local_results'] = {'counts': dict(
                        counts), 'found': [{'input': r['input'], 'status': r['verdict']} for r in local]}
                    identity = digest(json.dumps(
                        [API_REVISION, args.model, SYSTEM, SCHEMA, context], sort_keys=True))
                    hit = cache / (identity + '.json')
                    if hit.exists():
                        cases = json.loads(hit.read_text())['cases']
                        report['cache_hits'] += 1
                    elif report['calls'] < args.max_calls:
                        report['calls'] += 1
                        cases, usage = ask(args.model, key, context, args.timeout)
                        report['tokens'] += int(usage.get('total_tokens', 0))
                        atomic_json(hit, {'cases': cases})
                    else:
                        continue
                    runner.deadline = time.monotonic() + args.seconds
                    verified, stats = verify(task, cand, (Proposal(c['input'], 'teacher', c['strategy']) for c in cases),
                                             runner, 8, 8, 'gemini:' + args.model)
                    rows.extend(verified)
                    for k, v in stats.items():
                        report['verdicts'][k] = report['verdicts'].get(k, 0) + v
                    report['pairs'] += 1
                except (ValueError, BudgetExpired) as exc:
                    report['errors'].append({'task': task.id, 'candidate': cand.id,
                                            'error': str(exc) or 'execution budget expired'})
    report['verified_rows'] = len(rows)
    atomic_json(args.out.with_suffix('.report.json'), report)
    if report['pairs'] == 0:
        raise ValueError('no completed teacher batches; see teacher report')
    save_text(args.out, (json.dumps(r, ensure_ascii=False) + '\n' for r in rows))
    print(json.dumps(report, ensure_ascii=False))

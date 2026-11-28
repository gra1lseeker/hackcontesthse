import io
import json
import os
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

from antitest.__main__ import main
from antitest.datasets import load
from antitest.gemini_teacher import API_REVISION, MODEL, ask
from antitest.learning import corpus, few_shots, public_task
from antitest.models import IntegerDomain, Program, Seed, Task

ROOT = Path(__file__).resolve().parents[1]


class Transport:
    def __init__(self, data):
        self.data = data
        self.request = None

    def open(self, request, timeout):
        self.request = request
        return io.BytesIO(json.dumps(self.data).encode())


class PipelineTests(unittest.TestCase):
    def test_gemini_wire_schema_and_parser(self):
        cases = [{'input': '1\n', 'strategy': 'singleton'}] * 2
        transport = Transport({'status': 'completed', 'steps': [{'type': 'thought'},
                                                                {'type': 'model_output', 'content': [{'type': 'text', 'text': json.dumps({'cases': cases})}]}],
                               'usage': {'total_tokens': 13}})
        result, usage = ask(MODEL, 'fixture', {'statement': 'a fixture'}, 2, transport)
        self.assertEqual(result, cases[:1])
        self.assertEqual(usage['total_tokens'], 13)
        req = transport.request
        self.assertEqual(req.full_url, 'https://generativelanguage.googleapis.com/v1beta/interactions')
        self.assertEqual(req.get_header('Api-revision'), API_REVISION)
        body = json.loads(req.data)
        self.assertEqual(body['model'], 'gemini-4-carbon')
        self.assertEqual(body['response_format']['mime_type'], 'application/json')
        self.assertFalse(body['store'])
        for invalid in [{'status': 'failed'}, {'status': 'completed', 'steps': []}]:
            with self.assertRaises(ValueError):
                ask(MODEL, 'fixture', {}, 2, Transport(invalid))

    def test_no_split_leakage(self):
        base = next(load(ROOT / 'data/benchmark.jsonl'))
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'tasks.jsonl'
            twin = replace(base, id='translated', metadata={'family': 'other', 'split': 'train'})
            path.write_text('\n'.join(json.dumps(t.as_dict()) for t in [base, twin]))
            with self.assertRaisesRegex(ValueError, 'conflicting'):
                corpus(path)
        self.assertFalse(public_task(base).seeds)
        groups = corpus(ROOT / 'data/benchmark.jsonl')
        assignments = [{t.metadata['group_key'] for t in ts} for ts in groups.values()]
        self.assertFalse(assignments[0] & assignments[1] or assignments[0] &
                         assignments[2] or assignments[1] & assignments[2])

    def test_join_cf_hacks_as_untrusted_training_seeds(self):
        task = next(load(ROOT / 'data/benchmark.jsonl'))
        task = replace(task, id='codecontests-plus/Codeforces/847_J', seeds=())
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            inp = d / 'input.jsonl'
            out = d / 'out.jsonl'
            hacks = d / 'hacks.jsonl'
            inp.write_text(json.dumps(task.as_dict()))
            common = {'verdict': 'HACK_SUCCESSFUL', 'contest_id': 847, 'problem_index': 'J', 'hack_id': 19,
                      'submission_id': 34, 'source_url': 'https://codeforces.com/contest/847/submission/34',
                      'source': 'print(int(input()) - 1)'}
            hacks.write_text('\n'.join(json.dumps(dict(common, **addition)) for addition in [
                {'test_kind': 'manual', 'test_input': '2\n'}, {'test_kind': 'generator', 'test_input': 'code'}]))
            self.cli('attach-hacks', inp, '--out', out, '--hacks', hacks)
            joined = next(load(out))
            self.assertEqual(joined.seeds, (Seed('2\n', None, 'cf_hack/19', False),))
            self.assertEqual(public_task(joined).seeds, ())
            self.assertIn(Program("python3", common["source"]), joined.candidates)

    def cli(self, *args):
        with patch.object(sys, 'argv', ['antitest', *map(str, args)]), redirect_stdout(io.StringIO()):
            self.assertEqual(main(), 0)

    def test_separate_teacher_and_qwen_pipeline(self):
        # Transports are controlled. Every solver, control, validator and reference
        # in this integration test is really run by Bubblewrap.
        ref = Program('python3', 'print(int(input()))')
        ref2 = Program('python3', 'import sys\nprint(int(sys.stdin.read()))')
        with tempfile.TemporaryDirectory() as tmp, patch.dict(os.environ, {'TEAM_API_KEY': 'fixture', 'GEMINI_API_KEY': 'fixture'}):
            d = Path(tmp)
            path = d / 'tasks.jsonl'
            teacher = d / 'teacher.jsonl'
            gen = []
            for i, split in enumerate(('train', 'dev', 'test')):
                st = f'Problem {i}. Return the provided integer in the range 0 through 5.'
                cand = Program('python3', f'x=int(input())\nprint(-1 if x in (0,4) else x)\n# version {i}')
                gen.append(Task(str(i), st, 'fixture', (cand,), (ref, ref2), (), domain=IntegerDomain('int_tuple', 0, 5, 1, 1),
                                comparison='tokens', metadata={'family': str(i), 'split': split}))
            path.write_text('\n'.join(json.dumps(t.as_dict()) for t in gen))

            def teacher_answer(model, key, context, timeout):
                self.assertIn('Problem 0.', context['statement'])
                return [{'input': '4\n', 'strategy': 'four'}, {
                    'input': '99\n', 'strategy': 'invalid'}], {'total_tokens': 15}
            with patch('antitest.gemini_teacher.ask', side_effect=teacher_answer) as teacher_api:
                self.cli('gemini-teacher', path, '--out', teacher)
                self.cli('gemini-teacher', path, '--out', teacher)
                self.assertEqual(teacher_api.call_count, 1)
            generated = [json.loads(s) for s in teacher.read_text().splitlines()]
            self.assertEqual([(r['input'], r['verdict']) for r in generated], [('4\n', 'WA')])
            completion = {'choices': [{'message': {'content': json.dumps({'tests': ['4\n'], 'strategy': 'boundary'})}}],
                          'usage': {'total_tokens': 17}}
            with patch('antitest.qwen.build_opener', return_value=Transport(completion)):
                self.cli('pipeline', path, '--mode', 'qwen', '--teacher', teacher, '--out', d / 'run',
                         '--profiles', 'balanced,invariants', '--tests', '4', '--rounds', '1', '--shrink-steps', '0')
            summary = json.loads((d / 'run/summary.json').read_text())
            self.assertEqual(summary['training_qwen_calls'], 1)
            self.assertEqual(summary['test']['qwen_tuned_teacher']['wa_re'], 1)
            self.assertEqual(summary['test']['qwen_tuned_teacher']['false_positives'], 0)
            self.assertFalse(summary['teacher_promoted_on_dev'])
            policy = json.loads((d / 'run/policy.json').read_text())
            self.assertEqual({r['group'] for r in policy['examples']}, {'0'})
            self.assertFalse(few_shots(policy['examples'], gen[0].statement, '', '0'))
            self.assertEqual(summary['paired']['gemini_added']['net_pairs'], 0)

import json
import tempfile
import unittest
from pathlib import Path

from custom_pipeline.cli import govern


class GovernanceTests(unittest.TestCase):
    def run_fixture(self, schema, rows, minhash=False):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        root = Path(temporary.name)
        source = root / 'input.jsonl'
        source.write_text(''.join(json.dumps(row) + '\n' for row in rows), encoding='utf-8')
        audit = govern(source, schema, root / 'first', minhash)
        govern(source, schema, root / 'second', minhash)
        for name in ('cleaned.jsonl', 'quarantine.jsonl', 'decisions.jsonl', 'audit.json', 'AUDIT_REPORT.md'):
            self.assertEqual((root / 'first' / name).read_bytes(), (root / 'second' / name).read_bytes())
        with self.assertRaises(FileExistsError):
            govern(source, schema, root / 'first', minhash)
        return audit, root

    def test_sft_redaction_duplicate_and_empty(self):
        def record(answer):
            return {'messages': [{'role': 'user', 'content': 'Explain stable sorting and why ties preserve their original order.'}, {'role': 'assistant', 'content': answer}]}
        audit, root = self.run_fixture('sft', [record('Contact person@example.test for an explanation.'), record('Another valid response.'), record('')], True)
        self.assertEqual(audit['funnel']['cleaned'], 1)
        self.assertEqual(audit['reason_counts']['exact_prompt_duplicate'], 1)
        self.assertEqual(audit['reason_counts']['assistant_reply_empty'], 1)
        self.assertNotIn('person@example.test', (root / 'first' / 'cleaned.jsonl').read_text())
        self.assertIn('[EMAIL_REDACTED]', (root / 'first' / 'cleaned.jsonl').read_text())

    def test_dpo(self):
        base = {'prompt': 'Explain recursion.', 'chosen': 'Correct answer.', 'rejected': 'Wrong response.', 'chosen_score': 0.9, 'rejected_score': 0.1}
        equal = {**base, 'chosen': 'same', 'rejected': 'same'}
        audit, _ = self.run_fixture('dpo', [base, equal])
        self.assertEqual(audit['funnel']['cleaned'], 1)
        self.assertEqual(audit['reason_counts']['chosen_equals_rejected'], 1)

    def test_rlvr(self):
        good = {'prompt': 'What is six times seven?', 'task_type': 'math', 'ground_truth': '42', 'pass_rate': 0.5}
        bad = {'prompt': 'Write a function.', 'task_type': 'code', 'tests': ['assert fn( == 2']}
        audit, _ = self.run_fixture('rlvr', [good, bad])
        self.assertEqual(audit['funnel']['cleaned'], 1)
        self.assertEqual(audit['reason_counts']['code_ast_invalid'], 1)

    def test_minhash_near_duplicate(self):
        first = ' '.join('unique_token_' + str(index) for index in range(80))
        second = first + ' extra'
        def record(prompt):
            return {'messages': [{'role': 'user', 'content': prompt}, {'role': 'assistant', 'content': 'A valid response.'}]}
        audit, _ = self.run_fixture('sft', [record(first), record(second)], True)
        self.assertEqual(audit['funnel']['after_exact'], 2)
        self.assertEqual(audit['funnel']['cleaned'], 1)
        self.assertEqual(audit['reason_counts']['minhash_prompt_duplicate'], 1)

    def test_nonfinite_dpo_is_rejected(self):
        from custom_pipeline.ops import DpoPairHygieneFilter
        validator = DpoPairHygieneFilter(auto_op_parallelism=False, num_proc=None)
        row = {'prompt': 'Explain recursion.', 'chosen': 'Correct answer.', 'rejected': 'Wrong response.', 'chosen_score': float('nan'), 'rejected_score': 0.1, '__dj__stats__': {}}
        validator.compute_stats_single(row)
        self.assertFalse(row['__dj__stats__']['dpo_pair_hygiene_keep'])

    def test_short_prompts_not_minhash_collapsed(self):
        rows = [{'messages': [{'role': 'user', 'content': prompt}, {'role': 'assistant', 'content': 'Valid response.'}]} for prompt in ('Explain recursion.', 'Define entropy.', '解释什么是递归。')]
        audit, _ = self.run_fixture('sft', rows, True)
        self.assertEqual(audit['funnel']['cleaned'], 3)

    def test_code_pii_requires_review(self):
        row = {'messages': [{'role': 'user', 'content': 'Write a function.'}, {'role': 'assistant', 'content': 'See code.'}], 'code_language': 'python', 'code': 'email = "person@example.test"'}
        audit, _ = self.run_fixture('sft', [row])
        self.assertEqual(audit['reason_counts']['pii_code_or_verifier_requires_review'], 1)

    def test_validation_boundaries(self):
        from custom_pipeline.ops import SftSchemaAstFilter, RlvrVerifiabilityFilter
        validator = SftSchemaAstFilter(auto_op_parallelism=False, num_proc=None)
        row = {'messages': [], '__dj__stats__': {'sft_schema_ast_keep': True}}
        validator.compute_stats_single(row)
        self.assertFalse(row['__dj__stats__']['sft_schema_ast_keep'])
        row = {'messages': [{'role': 'user', 'content': 'Code?'}, {'role': 'assistant', 'content': '```python\ndef broken(:\n```'}], '__dj__stats__': {}}
        validator.compute_stats_single(row)
        self.assertFalse(row['__dj__stats__']['sft_schema_ast_keep'])
        verifier = RlvrVerifiabilityFilter(auto_op_parallelism=False, num_proc=None)
        for fields in ({'task_type': 'math', 'ground_truth': 'maybe 3 or 4'}, {'task_type': 'code', 'tests': ['pass']}):
            row = {'prompt': 'Validate this task.', '__dj__stats__': {}, **fields}
            verifier.compute_stats_single(row)
            self.assertFalse(row['__dj__stats__']['rlvr_verifiability_keep'])

    def test_json_failure_does_not_create_output(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / 'broken.jsonl'
            source.write_text('{broken', encoding='utf-8')
            with self.assertRaises(json.JSONDecodeError):
                govern(source, 'sft', root / 'out')
            self.assertFalse((root / 'out').exists())


if __name__ == '__main__':
    unittest.main()

"""CPU-only JSONL governance command line interface."""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
from collections import Counter
from pathlib import Path


def file_hash(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_jsonl(path, rows):
    with path.open('w', encoding='utf-8', newline='\n') as output:
        for row in rows:
            output.write(json.dumps(row, ensure_ascii=True, sort_keys=True, allow_nan=False) + '\n')


def prompt_of(record, schema):
    if schema == 'sft':
        return '\n'.join(message['content'].strip() for message in record['messages'] if message['role'] == 'user')
    return record['prompt'].strip()


def govern(input_path, schema, output_root, use_minhash=True):
    from custom_pipeline.scripts.run_stage2_tri_state import install_text_only_core_namespace
    install_text_only_core_namespace()
    from data_juicer.utils.lazy_loader import LazyLoader
    def reject_install(cls, package_spec, pip_args=None):
        raise RuntimeError(f'Runtime dependency installation is disabled: {package_spec}')
    LazyLoader._install_package = classmethod(reject_install)
    from datasets import Dataset, disable_caching
    import data_juicer.ops.base_op as base_op
    from data_juicer.ops.mapper.pii_redaction_mapper import PiiRedactionMapper
    from data_juicer.ops.deduplicator.document_deduplicator import DocumentDeduplicator
    from data_juicer.ops.deduplicator.document_minhash_deduplicator import DocumentMinhashDeduplicator
    from custom_pipeline.ops import SftSchemaAstFilter, DpoPairHygieneFilter, RlvrVerifiabilityFilter

    disable_caching()
    base_op.free_models = lambda: None
    if output_root.exists() and any(output_root.iterdir()):
        raise FileExistsError('Output directory must be empty; existing evidence is never overwritten')
    rows = []
    with input_path.open(encoding='utf-8') as source:
        for line_number, line in enumerate(source, 1):
            if not line.strip():
                continue
            row = json.loads(line, parse_constant=lambda value: (_ for _ in ()).throw(ValueError('Non-finite JSON number')))
            if not isinstance(row, dict):
                raise ValueError(f'Line {line_number} is not a JSON object')
            rows.append((line_number, row))
    validators = {'sft': (SftSchemaAstFilter, 'sft_schema_ast'), 'dpo': (DpoPairHygieneFilter, 'dpo_pair_hygiene'), 'rlvr': (RlvrVerifiabilityFilter, 'rlvr_verifiability')}
    validator_type, stats_prefix = validators[schema]
    validator = validator_type(auto_op_parallelism=False, num_proc=None)
    mapper = PiiRedactionMapper(redact_keys=['messages', 'prompt', 'chosen', 'rejected', 'code', 'solution', 'tests', 'ground_truth'], auto_op_parallelism=False, num_proc=None)
    originals = {}
    quarantine = []
    candidates = []
    decisions = []
    pii_changed = 0
    for line_number, raw in rows:
        record = copy.deepcopy(raw)
        record.pop('__dj__stats__', None)
        before_redaction = copy.deepcopy(record)
        record = mapper.process_single(record)
        changed = record != before_redaction
        pii_changed += int(changed)
        structured_changed = any(record.get(key) != before_redaction.get(key) for key in ('code', 'solution', 'tests', 'ground_truth'))
        fenced_changed = changed and '```' in json.dumps(before_redaction, ensure_ascii=False)
        if structured_changed or fenced_changed:
            trace = {'input_line': line_number, 'sample_id': record.get('sample_id'), 'reason': 'pii_code_or_verifier_requires_review'}
            quarantine.append({**trace, 'record': record})
            decisions.append(trace)
            continue
        record['__dj__stats__'] = {}
        validator.compute_stats_single(record)
        stats = record.pop('__dj__stats__')
        keep = bool(stats[stats_prefix + '_keep'])
        reason = stats[stats_prefix + '_reason']
        trace = {'input_line': line_number, 'sample_id': record.get('sample_id'), 'reason': reason}
        if not keep:
            quarantine.append({**trace, 'record': record})
            decisions.append(trace)
            continue
        prompt = prompt_of(record, schema)
        if not prompt:
            quarantine.append({**trace, 'reason': 'prompt_empty', 'record': record})
            decisions.append({**trace, 'reason': 'prompt_empty'})
            continue
        originals[line_number] = record
        candidates.append({'_line': line_number, '_prompt': prompt})
    schema_valid = len(candidates)
    def deduplicate(items, operator, reason):
        if not items:
            return []
        result = operator.run(Dataset.from_list(items))
        kept = set(result['_line'])
        for item in items:
            if item['_line'] not in kept:
                record = originals[item['_line']]
                trace = {'input_line': item['_line'], 'sample_id': record.get('sample_id'), 'reason': reason}
                quarantine.append({**trace, 'record': record})
                decisions.append(trace)
        return [item for item in items if item['_line'] in kept]
    exact = DocumentDeduplicator(text_key='_prompt', lowercase=False, ignore_non_character=False, auto_op_parallelism=False, num_proc=None)
    candidates = deduplicate(candidates, exact, 'exact_prompt_duplicate')
    after_exact = len(candidates)
    if use_minhash:
        minhash = DocumentMinhashDeduplicator(text_key='_prompt', tokenization='space', window_size=5, num_permutations=64, num_bands=8, num_rows_per_band=8, lowercase=True, auto_op_parallelism=False, num_proc=None)
        eligible = [item for item in candidates if len(item['_prompt'].split()) >= 5]
        short = [item for item in candidates if len(item['_prompt'].split()) < 5]
        candidates = sorted(short + deduplicate(eligible, minhash, 'minhash_prompt_duplicate'), key=lambda item: item['_line'])
    cleaned = []
    for item in candidates:
        record = copy.deepcopy(originals[item['_line']])
        decisions.append({'input_line': item['_line'], 'sample_id': record.get('sample_id'), 'reason': 'keep'})
        for key in ('sample_id', 'injection_type', 'expected_valid', 'duplicate_kind', 'source_id'):
            record.pop(key, None)
        cleaned.append(record)
    quarantine.sort(key=lambda row: row['input_line'])
    decisions.sort(key=lambda row: row['input_line'])
    output_root.mkdir(parents=True, exist_ok=True)
    write_jsonl(output_root / 'cleaned.jsonl', cleaned)
    write_jsonl(output_root / 'quarantine.jsonl', quarantine)
    write_jsonl(output_root / 'decisions.jsonl', decisions)
    audit = {
        'schema_version': 1, 'status': 'completed', 'input_sha256': file_hash(input_path), 'schema': schema,
        'funnel': {'input': len(rows), 'schema_valid': schema_valid, 'after_exact': after_exact, 'cleaned': len(cleaned), 'quarantined': len(quarantine)},
        'pii_changed_records': pii_changed,
        'reason_counts': dict(sorted(Counter(row['reason'] for row in decisions).items())),
        'minhash_enabled': use_minhash,
        'outputs': {name: file_hash(output_root / name) for name in ('cleaned.jsonl', 'quarantine.jsonl', 'decisions.jsonl')},
        'limitations': ['Prompt deduplication keeps the first representative and may remove valid alternate solutions.', 'PII rules are heuristic; quarantine is sensitive and requires access control.', 'AST validation never executes code and does not establish correctness.', 'This command does not run semantic decontamination, IFD selection, API calls or GPU jobs.'],
    }
    (output_root / 'audit.json').write_text(json.dumps(audit, indent=2, sort_keys=True, allow_nan=False) + '\n', encoding='utf-8')
    report = '# Data Governance Audit\n\n' + '\n'.join(f'- {key}: {value}' for key, value in audit['funnel'].items()) + '\n\n## Scope and limitations\n\n' + '\n'.join('- ' + value for value in audit['limitations']) + '\n'
    (output_root / 'AUDIT_REPORT.md').write_text(report, encoding='utf-8', newline='\n')
    return audit


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='command', required=True)
    command = commands.add_parser('govern')
    command.add_argument('--input', required=True, type=Path)
    command.add_argument('--schema', required=True, choices=['sft', 'dpo', 'rlvr'])
    command.add_argument('--output-root', required=True, type=Path)
    command.add_argument('--no-minhash', action='store_true')
    args = parser.parse_args()
    audit = govern(args.input, args.schema, args.output_root, not args.no_minhash)
    print(json.dumps(audit, sort_keys=True))

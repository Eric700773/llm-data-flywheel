"""Field-aware validation filters for SFT, DPO, and RLVR records."""

from __future__ import annotations

import ast
import math
import re
from typing import Any

from data_juicer.ops.base_op import OPERATORS, Filter
from data_juicer.utils.constant import Fields


SFT_KEEP_KEY = "sft_schema_ast_keep"
SFT_REASON_KEY = "sft_schema_ast_reason"
DPO_KEEP_KEY = "dpo_pair_hygiene_keep"
DPO_REASON_KEY = "dpo_pair_hygiene_reason"
RLVR_KEEP_KEY = "rlvr_verifiability_keep"
RLVR_REASON_KEY = "rlvr_verifiability_reason"


def _set_decision(sample: dict[str, Any], keep_key: str, reason_key: str, keep: bool, reason: str):
    sample[Fields.stats][keep_key] = keep
    sample[Fields.stats][reason_key] = reason
    return sample


def _nonempty_string(value: Any) -> bool:
    return isinstance(value, str) and bool(value.strip())


@OPERATORS.register_module("sft_schema_ast_filter")
class SftSchemaAstFilter(Filter):
    """Validate chat role alternation, nonempty replies, and optional Python code."""

    def __init__(
        self,
        messages_key: str = "messages",
        code_key: str = "code",
        language_key: str = "code_language",
        *args,
        **kwargs,
    ):
        super().__init__(*args, **kwargs)
        self.messages_key = messages_key
        self.code_key = code_key
        self.language_key = language_key

    def compute_stats_single(self, sample, context=False):
        messages = sample.get(self.messages_key)
        if not isinstance(messages, list) or len(messages) < 2:
            return _set_decision(sample, SFT_KEEP_KEY, SFT_REASON_KEY, False, "messages_missing_or_short")
        if not all(isinstance(message, dict) for message in messages):
            return _set_decision(sample, SFT_KEEP_KEY, SFT_REASON_KEY, False, "message_not_object")

        offset = 1 if messages and messages[0].get("role") == "system" else 0
        if offset and not _nonempty_string(messages[0].get('content')):
            return _set_decision(sample, SFT_KEEP_KEY, SFT_REASON_KEY, False, 'system_content_empty_or_invalid')
        dialog = messages[offset:]
        if len(dialog) < 2 or len(dialog) % 2 != 0:
            return _set_decision(sample, SFT_KEEP_KEY, SFT_REASON_KEY, False, "dialog_turn_count_invalid")
        for index, message in enumerate(dialog):
            expected_role = "user" if index % 2 == 0 else "assistant"
            if message.get("role") != expected_role:
                return _set_decision(sample, SFT_KEEP_KEY, SFT_REASON_KEY, False, "role_alternation_invalid")
            if not _nonempty_string(message.get("content")):
                reason = "assistant_reply_empty" if expected_role == "assistant" else "user_prompt_empty"
                return _set_decision(sample, SFT_KEEP_KEY, SFT_REASON_KEY, False, reason)

        for message in dialog:
            if message['role'] != 'assistant':
                continue
            for block in re.findall(r'```(?:python|py)\s*\n(.*?)```', message['content'], flags=re.DOTALL | re.IGNORECASE):
                try:
                    if not block.strip():
                        raise ValueError('empty code')
                    ast.parse(block)
                except (SyntaxError, ValueError, TypeError):
                    return _set_decision(sample, SFT_KEEP_KEY, SFT_REASON_KEY, False, 'python_ast_invalid')
        code = sample.get(self.code_key)
        language = str(sample.get(self.language_key) or "").lower()
        if code is not None and language in {"py", "python"}:
            if not _nonempty_string(code):
                return _set_decision(sample, SFT_KEEP_KEY, SFT_REASON_KEY, False, "python_code_empty")
            try:
                ast.parse(code)
            except (SyntaxError, ValueError, TypeError):
                return _set_decision(sample, SFT_KEEP_KEY, SFT_REASON_KEY, False, "python_ast_invalid")
        return _set_decision(sample, SFT_KEEP_KEY, SFT_REASON_KEY, True, "keep")

    def process_single(self, sample):
        return bool(sample[Fields.stats][SFT_KEEP_KEY])


@OPERATORS.register_module("dpo_pair_hygiene_filter")
class DpoPairHygieneFilter(Filter):
    """Reject equal, empty, length-biased, or low-margin preference pairs."""

    def __init__(
        self,
        prompt_key: str = "prompt",
        chosen_key: str = "chosen",
        rejected_key: str = "rejected",
        chosen_score_key: str = "chosen_score",
        rejected_score_key: str = "rejected_score",
        max_length_ratio: float = 1.5,
        min_score_margin: float = 0.2,
        *args,
        **kwargs,
    ):
        super().__init__(*args, **kwargs)
        self.prompt_key = prompt_key
        self.chosen_key = chosen_key
        self.rejected_key = rejected_key
        self.chosen_score_key = chosen_score_key
        self.rejected_score_key = rejected_score_key
        self.max_length_ratio = max_length_ratio
        self.min_score_margin = min_score_margin

    def compute_stats_single(self, sample, context=False):
        prompt = sample.get(self.prompt_key)
        chosen = sample.get(self.chosen_key)
        rejected = sample.get(self.rejected_key)
        if not _nonempty_string(prompt):
            return _set_decision(sample, DPO_KEEP_KEY, DPO_REASON_KEY, False, "prompt_empty")
        if not _nonempty_string(chosen) or not _nonempty_string(rejected):
            return _set_decision(sample, DPO_KEEP_KEY, DPO_REASON_KEY, False, "response_empty")
        if chosen.strip() == rejected.strip():
            return _set_decision(sample, DPO_KEEP_KEY, DPO_REASON_KEY, False, "chosen_equals_rejected")

        shorter = min(len(chosen.strip()), len(rejected.strip()))
        longer = max(len(chosen.strip()), len(rejected.strip()))
        ratio = longer / shorter if shorter else float("inf")
        sample[Fields.stats]["dpo_length_ratio"] = ratio
        if ratio > self.max_length_ratio:
            return _set_decision(sample, DPO_KEEP_KEY, DPO_REASON_KEY, False, "length_ratio_exceeded")

        try:
            margin = float(sample[self.chosen_score_key]) - float(sample[self.rejected_score_key])
        except (KeyError, TypeError, ValueError):
            return _set_decision(sample, DPO_KEEP_KEY, DPO_REASON_KEY, False, "score_missing_or_invalid")
        if not math.isfinite(margin):
            return _set_decision(sample, DPO_KEEP_KEY, DPO_REASON_KEY, False, "score_missing_or_invalid")
        sample[Fields.stats]["dpo_score_margin"] = margin
        if margin < self.min_score_margin:
            return _set_decision(sample, DPO_KEEP_KEY, DPO_REASON_KEY, False, "score_margin_too_low")
        return _set_decision(sample, DPO_KEEP_KEY, DPO_REASON_KEY, True, "keep")

    def process_single(self, sample):
        return bool(sample[Fields.stats][DPO_KEEP_KEY])


_MATH_TRUTH_RE = re.compile(r"(?:\\boxed\{[^{}]+\}|[-+]?\d+(?:\.\d+)?(?:/\d+)?)")


@OPERATORS.register_module("rlvr_verifiability_filter")
class RlvrVerifiabilityFilter(Filter):
    """Require extractable math truth or syntactically valid code tests."""

    def __init__(
        self,
        task_type_key: str = "task_type",
        prompt_key: str = "prompt",
        ground_truth_key: str = "ground_truth",
        tests_key: str = "tests",
        solution_key: str = "solution",
        pass_rate_key: str = "pass_rate",
        min_pass_rate: float = 0.1,
        max_pass_rate: float = 0.9,
        *args,
        **kwargs,
    ):
        super().__init__(*args, **kwargs)
        self.task_type_key = task_type_key
        self.prompt_key = prompt_key
        self.ground_truth_key = ground_truth_key
        self.tests_key = tests_key
        self.solution_key = solution_key
        self.pass_rate_key = pass_rate_key
        self.min_pass_rate = min_pass_rate
        self.max_pass_rate = max_pass_rate

    def compute_stats_single(self, sample, context=False):
        if not _nonempty_string(sample.get(self.prompt_key)):
            return _set_decision(sample, RLVR_KEEP_KEY, RLVR_REASON_KEY, False, "prompt_empty")
        task_type = str(sample.get(self.task_type_key) or "").lower()
        if task_type == "math":
            truth = sample.get(self.ground_truth_key)
            if not _nonempty_string(truth) or not _MATH_TRUTH_RE.fullmatch(truth.strip()):
                return _set_decision(sample, RLVR_KEEP_KEY, RLVR_REASON_KEY, False, "math_truth_not_extractable")
        elif task_type == "code":
            tests = sample.get(self.tests_key)
            if not isinstance(tests, list) or not tests or not all(_nonempty_string(test) for test in tests):
                return _set_decision(sample, RLVR_KEEP_KEY, RLVR_REASON_KEY, False, "code_tests_missing")
            try:
                for test in tests:
                    tree = ast.parse(test)
                    if not any(isinstance(node, ast.Assert) for node in ast.walk(tree)):
                        return _set_decision(sample, RLVR_KEEP_KEY, RLVR_REASON_KEY, False, 'code_tests_have_no_assertion')
                solution = sample.get(self.solution_key)
                if solution is not None:
                    if not _nonempty_string(solution):
                        return _set_decision(sample, RLVR_KEEP_KEY, RLVR_REASON_KEY, False, 'code_solution_empty')
                    ast.parse(solution)
            except (SyntaxError, ValueError, TypeError):
                return _set_decision(sample, RLVR_KEEP_KEY, RLVR_REASON_KEY, False, "code_ast_invalid")
        else:
            return _set_decision(sample, RLVR_KEEP_KEY, RLVR_REASON_KEY, False, "task_type_unsupported")

        pass_rate = sample.get(self.pass_rate_key)
        if pass_rate is not None:
            try:
                pass_rate = float(pass_rate)
            except (TypeError, ValueError):
                return _set_decision(sample, RLVR_KEEP_KEY, RLVR_REASON_KEY, False, "pass_rate_invalid")
            sample[Fields.stats]["rlvr_pass_rate"] = pass_rate
            if not self.min_pass_rate <= pass_rate <= self.max_pass_rate:
                return _set_decision(sample, RLVR_KEEP_KEY, RLVR_REASON_KEY, False, "pass_rate_out_of_band")
        return _set_decision(sample, RLVR_KEEP_KEY, RLVR_REASON_KEY, True, "keep")

    def process_single(self, sample):
        return bool(sample[Fields.stats][RLVR_KEEP_KEY])

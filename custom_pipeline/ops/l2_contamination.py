"""Prompt-only contamination operators built on upstream Data-Juicer."""

from __future__ import annotations

import io
import re
import tokenize
import unicodedata

from data_juicer.ops.base_op import OPERATORS
from data_juicer.ops.filter.benchmark_contamination_filter import BenchmarkContaminationFilter


NORMALIZER_VERSION = "prompt-code-v1"
_COMMON_CODE_NAMES = {"solution", "solve", "main", "stdin", "stdout"}
_FENCE_RE = re.compile(r"```(?:python|py)?\s*([\s\S]*?)```", re.IGNORECASE)


def normalize_prompt(text: str) -> str:
    text = unicodedata.normalize("NFKC", str(text or ""))
    text = text.replace("\r\n", "\n").replace("\r", "\n")

    def normalize_python(match):
        code = match.group(1)
        try:
            tokens = []
            stream = io.StringIO(code).readline
            for token_info in tokenize.generate_tokens(stream):
                token_type, token_string, _, _, _ = token_info
                if token_type in {tokenize.COMMENT, tokenize.ENCODING, tokenize.NL, tokenize.NEWLINE, tokenize.INDENT, tokenize.DEDENT, tokenize.ENDMARKER}:
                    continue
                if token_type == tokenize.NAME and token_string.lower() in _COMMON_CODE_NAMES:
                    token_string = "<wrapper>"
                tokens.append(token_string)
            return " ".join(tokens)
        except (tokenize.TokenError, IndentationError):
            return re.sub(r"\s+", " ", code).strip()

    text = _FENCE_RE.sub(normalize_python, text)
    text = text.replace("```", " ")
    return re.sub(r"\s+", " ", text).strip().lower()


@OPERATORS.register_module("prompt_only_8gram_contamination_filter")
class PromptOnly8GramContaminationFilter(BenchmarkContaminationFilter):
    """Reuse upstream n-gram indexing while enforcing prompt-only normalization."""

    def __init__(self, prompt_key: str = "_governance_prompt", *args, **kwargs):
        kwargs.update(
            {
                "text_key": prompt_key,
                "ngram_size": 8,
                "tokenization": "word",
                "lowercase": False,
                "normalize_whitespace": False,
            }
        )
        self.prompt_key = prompt_key
        super().__init__(*args, **kwargs)

    def _normalize(self, text):
        return normalize_prompt(text)

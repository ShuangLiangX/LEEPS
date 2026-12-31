#!/usr/bin/env python3
"""Math-Verify reward wrapper for eval_benchmarks_rule.py.

Examples:
python eval/eval_benchmarks_rule.py --model_path /path/to/model --use_math_verify
python eval/eval_benchmarks_rule.py --model_list checkpoints.txt --parallel --sample_temperature 1.0 --use_math_verify

This wrapper uses the pip-installed Math-Verify package and exposes the
compute_score(solution_str, ground_truth, ...) interface used by
eval_benchmarks_rule.py.
"""

from __future__ import annotations

from typing import Any

import os

_MATH_VERIFY_API = None


def _ensure_local_math_verify_on_path() -> None:
    """Compatibility no-op: Math-Verify is resolved from the Python environment."""
    return None


def _load_math_verify_api():
    global _MATH_VERIFY_API
    if _MATH_VERIFY_API is not None:
        return _MATH_VERIFY_API

    _ensure_local_math_verify_on_path()
    try:
        from math_verify import ExprExtractionConfig, LatexExtractionConfig, parse, verify
    except ImportError as exc:
        raise ImportError(
            "Could not import pip-installed Math-Verify. Install Math-Verify "
            "with the ANTLR runtime that matches your environment, for example "
            "`pip install 'math-verify[antlr4_9_3]'` when using "
            "`antlr4-python3-runtime==4.9.3`."
        ) from exc

    _MATH_VERIFY_API = ExprExtractionConfig, LatexExtractionConfig, parse, verify
    return _MATH_VERIFY_API


def _boxed_ground_truth(ground_truth: Any) -> str:
    text = str(ground_truth)
    if "\\boxed" in text:
        return text
    return "\\boxed{" + text + "}"


def _json_safe(value: Any):
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    if isinstance(value, dict):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(item) for item in value]
    return str(value)


def compute_score(solution_str: str, ground_truth: Any, timeout_score: float = 0.0, **_kwargs):
    """Return a dict compatible with eval_benchmarks_rule.score_rollout."""
    boxed_ground_truth = _boxed_ground_truth(ground_truth)
    try:
        ExprExtractionConfig, LatexExtractionConfig, parse, verify = _load_math_verify_api()
        timeout_seconds = int(os.environ.get("MATH_VERIFY_TIMEOUT_SECONDS", "5"))
        gold = parse(
            boxed_ground_truth,
            extraction_config=(LatexExtractionConfig(),),
            parsing_timeout=timeout_seconds,
        )
        pred = parse(
            solution_str,
            extraction_config=(ExprExtractionConfig(), LatexExtractionConfig()),
            parsing_timeout=timeout_seconds,
        )
        pred_target = pred[0] if len(pred) == 1 else pred
        score = 1.0 if verify(gold, pred_target, timeout_seconds=timeout_seconds) else 0.0
        return {
            "acc": score,
            "score": score,
            "rule": "math_verify",
            "boxed_ground_truth": boxed_ground_truth,
            "extracted": {"gold": _json_safe(gold), "pred": _json_safe(pred)},
        }
    except ImportError:
        raise
    except Exception as exc:
        score = float(timeout_score)
        return {
            "acc": score,
            "score": score,
            "rule": "math_verify",
            "boxed_ground_truth": boxed_ground_truth,
            "error": str(exc),
        }

if  __name__ == "__main__":
    pass

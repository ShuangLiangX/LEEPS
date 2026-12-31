#!/usr/bin/env python3
"""Convert GPQA-Diamond, ARC-Challenge, and MMLU-Pro for OOD evaluation."""

from __future__ import annotations

import argparse
import hashlib
import json
import random
from pathlib import Path
from typing import Any


LETTERS = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
# Retained to reproduce the option ordering used by the paper experiments.
GPQA_SHUFFLE_SEED = "dynamic-sampling-ood-gpqa-v1"
BENCHMARKS = ("GPQA-diamond", "ARC-C", "MMLU-Pro")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--input_dir",
        type=Path,
        required=True,
        help="Directory containing GPQA-diamond/, ARC-C/, and MMLU-Pro/.",
    )
    parser.add_argument(
        "--output_dir",
        type=Path,
        default=Path(__file__).resolve().parent / "OOD" / "processed",
    )
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def clean_text(value: Any) -> str:
    return str(value).strip()


def stable_rng(key: str) -> random.Random:
    digest = hashlib.sha256(f"{GPQA_SHUFFLE_SEED}:{key}".encode("utf-8")).digest()
    return random.Random(int.from_bytes(digest[:8], "big"))


def build_item(
    *, source: str, item_id: str, question: str, choices: dict[str, str], answer: str, raw_answer: str
) -> dict[str, Any]:
    if not item_id or not question or not choices or answer not in choices:
        raise ValueError(f"Invalid {source} item: id={item_id!r}, answer={answer!r}")
    return {
        "id": item_id,
        "source": source,
        "question": question,
        "choices": choices,
        "answer": answer,
        "raw_answer": raw_answer,
    }


def convert_gpqa_row(row: dict[str, Any]) -> dict[str, Any]:
    item_id = clean_text(row.get("Record ID", ""))
    question = clean_text(row["Question"])
    correct = clean_text(row["Correct Answer"])
    options = [
        correct,
        clean_text(row["Incorrect Answer 1"]),
        clean_text(row["Incorrect Answer 2"]),
        clean_text(row["Incorrect Answer 3"]),
    ]
    indexed_options = list(enumerate(options))
    stable_rng(item_id or question).shuffle(indexed_options)
    choices = {
        LETTERS[new_index]: option
        for new_index, (_old_index, option) in enumerate(indexed_options)
    }
    answer = next(
        LETTERS[new_index]
        for new_index, (old_index, _option) in enumerate(indexed_options)
        if old_index == 0
    )
    return build_item(
        source="GPQA-diamond",
        item_id=item_id,
        question=question,
        choices=choices,
        answer=answer,
        raw_answer=correct,
    )


def convert_arc_row(row: Any) -> dict[str, Any]:
    labels = [clean_text(label) for label in row["choices"]["label"]]
    texts = [clean_text(text) for text in row["choices"]["text"]]
    choices = dict(zip(labels, texts))
    answer = clean_text(row["answerKey"])
    return build_item(
        source="ARC-C",
        item_id=clean_text(row["id"]),
        question=clean_text(row["question"]),
        choices=choices,
        answer=answer,
        raw_answer=choices[answer],
    )


def convert_mmlu_pro_row(row: Any) -> dict[str, Any]:
    options = [clean_text(option) for option in row["options"]]
    choices = {LETTERS[index]: option for index, option in enumerate(options)}
    answer = clean_text(row["answer"])
    expected_answer = LETTERS[int(row["answer_index"])]
    if answer != expected_answer:
        raise ValueError(
            f"MMLU-Pro row {row['question_id']} has answer={answer!r}, expected {expected_answer!r}"
        )
    return build_item(
        source="MMLU-Pro",
        item_id=clean_text(row["question_id"]),
        question=clean_text(row["question"]),
        choices=choices,
        answer=answer,
        raw_answer=choices[answer],
    )


def load_gpqa(path: Path) -> list[dict[str, Any]]:
    rows = []
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                rows.append(convert_gpqa_row(json.loads(line)))
    return rows


def load_arc(path: Path) -> list[dict[str, Any]]:
    import pandas as pd

    dataframe = pd.read_parquet(path)
    return [convert_arc_row(row) for _, row in dataframe.iterrows()]


def load_mmlu_pro(path: Path) -> list[dict[str, Any]]:
    import pandas as pd

    dataframe = pd.read_parquet(path)
    return [convert_mmlu_pro_row(row) for _, row in dataframe.iterrows()]


def write_jsonl(path: Path, rows: list[dict[str, Any]], overwrite: bool) -> None:
    if path.exists() and not overwrite:
        raise FileExistsError(f"Output already exists: {path}. Pass --overwrite to replace it.")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")


def prepare_ood(input_dir: Path, output_dir: Path, *, overwrite: bool = False) -> dict[str, int]:
    input_dir = input_dir.expanduser().resolve()
    output_dir = output_dir.expanduser().resolve()
    paths = {
        "GPQA-diamond": input_dir / "GPQA-diamond" / "train.jsonl",
        "ARC-C": input_dir / "ARC-C" / "test-00000-of-00001.parquet",
        "MMLU-Pro": input_dir / "MMLU-Pro" / "test-00000-of-00001.parquet",
    }
    missing = [str(path) for path in paths.values() if not path.is_file()]
    if missing:
        raise FileNotFoundError("Missing OOD source files: " + ", ".join(missing))

    datasets = {
        "GPQA-diamond": load_gpqa(paths["GPQA-diamond"]),
        "ARC-C": load_arc(paths["ARC-C"]),
        "MMLU-Pro": load_mmlu_pro(paths["MMLU-Pro"]),
    }
    output_paths = {name: output_dir / f"{name}.jsonl" for name in datasets}
    if not overwrite:
        existing = [str(path) for path in output_paths.values() if path.exists()]
        if existing:
            raise FileExistsError(
                "OOD outputs already exist; pass --overwrite to replace them: " + ", ".join(existing)
            )
    for name, rows in datasets.items():
        write_jsonl(output_paths[name], rows, overwrite)
    return {name: len(rows) for name, rows in datasets.items()}


def main() -> None:
    args = parse_args()
    counts = prepare_ood(args.input_dir, args.output_dir, overwrite=args.overwrite)
    for name in BENCHMARKS:
        print(f"{name}: {counts[name]}")
    print(f"Wrote processed OOD datasets to {args.output_dir.expanduser().resolve()}")


if __name__ == "__main__":
    main()

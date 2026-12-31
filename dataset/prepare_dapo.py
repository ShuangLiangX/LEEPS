#!/usr/bin/env python3
"""Deduplicate DAPO-Math-17K and keep only the original math questions."""

from __future__ import annotations

import argparse
import json
import runpy
from pathlib import Path
from typing import Any


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_EVAL_DIR = PROJECT_ROOT / "data"
# Reviewed pairs for the public DAPO-Math-17K release. Evaluation IDs are
# dataset IDs, not row numbers. Some questions have multiple DAPO variants.
REVIEWED_PAIRS = {
    ("AMC23", "4"): ("273daed8-850f-48d5-bc3e-132bcc548d8f", "a800a4c2-b468-4df2-beb6-4434f2f2b558"),
    ("AMC23", "5"): ("61b6424a-23fb-45a8-9b03-d57d10ad1b36",),
    ("AMC23", "7"): ("5bc6d5be-eb33-4fe3-ba31-24a42f8b7893", "b6b3e8b3-27c4-4255-965f-f360da2a320a"),
    ("AMC23", "10"): ("03397ac4-f821-471c-b44f-bc26cce8123f",),
    ("AMC23", "12"): ("ed4815a1-a56d-4eef-b533-2b5e3c1b7151",),
    ("AMC23", "14"): ("9af74819-3561-49ac-b0aa-cee1fde3982f",),
    ("AMC23", "22"): ("7b97bc7e-be56-4974-a2e6-ba2667c055f4", "c93c7898-c693-44a5-a8be-c01fba13e3e6"),
    ("AMC23", "46"): ("8e2f2bf9-0071-4417-a8c9-02ee8e493657",),
    ("AMC23", "48"): ("d1ebcd80-4a87-4bf6-80d9-a54420845d2c",),
    ("MATH-500", "test/intermediate_algebra/582.json"): ("40e3125a-4f8d-4117-93d5-a388d9e842ff",),
    ("OlympiadBench", "1697"): ("a3b3befa-8ba8-4087-8cfc-1e4fe1ba4bed",),
}
DAPO_PREFIX = (
    "Solve the following math problem step by step. The last line of your response "
    "should be of the form Answer: $Answer (without quotes) where $Answer is the "
    "answer to the problem.\n\n"
)
DAPO_SUFFIX = '\n\nRemember to put your answer on its own line after "Answer:".'


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Deduplicate raw DAPO parquet rows and remove the DAPO prompt wrapper."
    )
    parser.add_argument("--input", type=Path, required=True, help="Raw DAPO parquet file.")
    parser.add_argument("--output", type=Path, required=True, help="Prepared VERL parquet file.")
    source = parser.add_mutually_exclusive_group()
    source.add_argument(
        "--eval-dir", "--dataset_dir", dest="eval_dir", type=Path,
        help="Directory containing the six math benchmarks (default: <repo>/data).",
    )
    source.add_argument(
        "--exclude-eval", type=Path, nargs="+", action="extend",
        metavar="FILE", help="Use explicit evaluation files instead of the six benchmark loaders: JSON, JSONL or parquet files.",
    )
    source.add_argument(
        "--no-exclude-eval", dest="exclude_eval", action="store_const", const=[],
        help="Disable overlap filtering to reproduce the original ID-only preprocessing.",
    )
    parser.add_argument(
        "--overlap-mode", choices=("exact", "reviewed", "containment"), default="reviewed",
        help="Match full questions, also exclude reviewed pairs (default), or additionally "
             "remove training prompts containing an entire evaluation question.",
    )
    parser.add_argument(
        "--ignore-whitespace", action=argparse.BooleanOptionalAction, default=True,
        help="Ignore all whitespace (default). Use --no-ignore-whitespace to trim only.",
    )
    parser.add_argument(
        "--report",
        type=Path,
        default=None,
        help="Optional JSON report. Defaults to <output>.report.json.",
    )
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument(
        "--dry-run",
        "--dry_run",
        dest="dry_run",
        action="store_true",
        help="Validate and report without writing parquet.",
    )
    parser.add_argument("--compression", default="snappy")
    args = parser.parse_args()
    if not args.ignore_whitespace and args.exclude_eval == []:
        parser.error("--no-ignore-whitespace requires overlap filtering")
    return args


def extract_index(extra_info: Any) -> str | None:
    if hasattr(extra_info, "as_py"):
        extra_info = extra_info.as_py()
    if isinstance(extra_info, str):
        try:
            extra_info = json.loads(extra_info)
        except json.JSONDecodeError:
            return None
    if not isinstance(extra_info, dict):
        return None
    index = extra_info.get("index")
    return None if index is None else str(index)


def prompt_to_messages(prompt: Any) -> list[dict[str, Any]]:
    if hasattr(prompt, "tolist"):
        prompt = prompt.tolist()
    if isinstance(prompt, tuple):
        prompt = list(prompt)
    if not isinstance(prompt, list):
        raise ValueError(f"prompt must be list-like, got {type(prompt).__name__}")
    messages = []
    for message in prompt:
        if not isinstance(message, dict):
            raise ValueError(f"prompt message must be a dict, got {type(message).__name__}")
        messages.append(dict(message))
    return messages


def strip_dapo_wrapper(text: str) -> tuple[str, bool, bool]:
    prefix_removed = text.startswith(DAPO_PREFIX)
    if prefix_removed:
        text = text[len(DAPO_PREFIX) :]
    suffix_removed = text.endswith(DAPO_SUFFIX)
    if suffix_removed:
        text = text[: -len(DAPO_SUFFIX)]
    return text.strip(), prefix_removed, suffix_removed


def clean_prompt(prompt: Any) -> tuple[list[dict[str, str]], bool, bool]:
    messages = prompt_to_messages(prompt)
    user_messages = [
        message
        for message in messages
        if message.get("role") == "user" and isinstance(message.get("content"), str)
    ]
    if not user_messages:
        raise ValueError("prompt does not contain a user message with string content")
    question, prefix_removed, suffix_removed = strip_dapo_wrapper(user_messages[0]["content"])
    if not question:
        raise ValueError("prompt is empty after removing the DAPO wrapper")
    return [{"role": "user", "content": question}], prefix_removed, suffix_removed


def select_unique_rows(input_path: Path) -> tuple[Any, dict[str, int]]:
    try:
        import pyarrow as pa
        import pyarrow.parquet as pq
    except ImportError as exc:
        raise RuntimeError("pyarrow is required to prepare DAPO data") from exc

    parquet = pq.ParquetFile(input_path)
    column_names = parquet.schema_arrow.names
    if "extra_info" not in column_names:
        raise ValueError("Input parquet must contain extra_info.index")
    required = {"data_source", "prompt", "ability", "reward_model", "extra_info"}
    missing_columns = sorted(required.difference(column_names))
    if missing_columns:
        raise ValueError(f"Input parquet is missing required columns: {missing_columns}")

    seen: set[str] = set()
    selected_batches = []
    input_rows = 0
    missing_indices = 0

    for batch in parquet.iter_batches(batch_size=8192):
        extra_info_values = batch.column(batch.schema.get_field_index("extra_info")).to_pylist()
        keep_positions = []
        for row_pos, extra_info in enumerate(extra_info_values):
            input_rows += 1
            prompt_id = extract_index(extra_info)
            if prompt_id is None:
                missing_indices += 1
                continue
            if prompt_id not in seen:
                seen.add(prompt_id)
                keep_positions.append(row_pos)
        if keep_positions:
            selected_batches.append(batch.take(pa.array(keep_positions, type=pa.int64())))

    if missing_indices:
        raise ValueError(f"Found {missing_indices} rows without extra_info.index")
    if not selected_batches:
        raise ValueError("No rows were selected from the input parquet")

    table = pa.Table.from_batches(selected_batches)
    stats = {
        "input_rows": input_rows,
        "unique_prompt_ids": len(seen),
        "output_rows": table.num_rows,
        "removed_duplicate_rows": input_rows - table.num_rows,
    }
    return table, stats


def clean_prompts(table: Any) -> tuple[Any, dict[str, int]]:
    dataframe = table.to_pandas()
    cleaned_prompts = []
    prefix_removed = 0
    suffix_removed = 0

    for row_idx, prompt in enumerate(dataframe["prompt"]):
        try:
            cleaned, removed_prefix, removed_suffix = clean_prompt(prompt)
        except ValueError as exc:
            raise ValueError(f"Invalid prompt at prepared row {row_idx}: {exc}") from exc
        cleaned_prompts.append(cleaned)
        prefix_removed += int(removed_prefix)
        suffix_removed += int(removed_suffix)

    dataframe["prompt"] = cleaned_prompts
    if prefix_removed != len(dataframe) or suffix_removed != len(dataframe):
        raise ValueError(
            "Not every selected prompt contained the expected DAPO wrapper: "
            f"rows={len(dataframe)}, prefix={prefix_removed}, suffix={suffix_removed}"
        )
    return dataframe, {
        "prefix_removed": prefix_removed,
        "suffix_removed": suffix_removed,
    }


def evaluation_questions(path: Path):
    if path.is_dir():
        # Reuse the evaluator's subset selection, including OlympiadBench single answers.
        loaders = runpy.run_path(str(PROJECT_ROOT / "eval" / "eval_benchmarks_rule.py"))["BENCHMARKS"]
        for name, load in loaders.items():
            rows = load(path)
            if not rows:
                raise ValueError(f"Empty evaluation benchmark: {name}")
            for row in rows:
                yield {**row, "benchmark": name}
        return
    suffix = path.suffix.lower()
    if suffix == ".jsonl":
        with path.open(encoding="utf-8-sig") as stream:
            for line in stream:
                if line.strip():
                    yield json.loads(line)
    elif suffix == ".json":
        rows = json.loads(path.read_text(encoding="utf-8-sig"))
        if isinstance(rows, dict):
            rows = rows.get("details", rows.get("data"))
        if not isinstance(rows, list):
            raise ValueError(f"{path}: expected a list of questions or a details/data array")
        yield from rows
    elif suffix == ".parquet":
        import pyarrow.parquet as pq
        for batch in pq.ParquetFile(path).iter_batches(batch_size=1024):
            yield from batch.to_pylist()
    else:
        raise ValueError(f"Unsupported evaluation file: {path}")


def exclude_eval_questions(dataframe, paths: list[Path], ignore_whitespace: bool,
                           overlap_mode: str = "reviewed"):
    if overlap_mode not in {"exact", "reviewed", "containment"}:
        raise ValueError(f"Unknown overlap mode: {overlap_mode}")

    def key(text: str) -> str:
        return "".join(text.split()) if ignore_whitespace else text.strip()

    excluded = set()
    reviewed = {}
    for path in paths:
        count = 0
        for count, row in enumerate(evaluation_questions(path), start=1):
            if not isinstance(row, dict):
                raise ValueError(f"{path}: invalid row {count}")
            text = next((row[k] for k in ("problem", "question", "prompt")
                         if isinstance(row.get(k), str) and row[k].strip()), None)
            if text is None and row.get("prompt") is not None:
                text = clean_prompt(row["prompt"])[0][0]["content"]
            if not text:
                raise ValueError(f"{path}: missing question at row {count}")
            question = key(strip_dapo_wrapper(text)[0])
            if not question:
                raise ValueError(f"{path}: empty question at row {count}")
            excluded.add(question)
            if overlap_mode != "exact":
                benchmark = row.get("benchmark", path.stem)
                item_id = str(row.get("id", row.get("unique_id", "")))
                for train_id in REVIEWED_PAIRS.get((benchmark, item_id), ()):
                    reviewed[train_id] = question
        if not count:
            raise ValueError(f"Empty evaluation file: {path}")

    keys = dataframe["prompt"].map(lambda msgs: key(msgs[0]["content"]))
    ids = dataframe["extra_info"].map(extract_index)
    exact = keys.isin(excluded)
    reviewed_only = ids.isin(reviewed) & ~exact
    matched = exact | reviewed_only
    matched_questions = set(keys[exact])
    matched_questions.update(reviewed[i] for i in ids[reviewed_only])
    if overlap_mode == "containment":
        for index, train_text in keys[~matched].items():
            for question in excluded:
                if question in train_text:
                    matched.at[index] = True
                    matched_questions.add(question)
    if matched.all():
        raise ValueError("Overlap filter would remove the entire training set")
    filtered = dataframe.loc[~matched].reset_index(drop=True)
    return filtered, {
        "exclude_eval": [str(p) for p in paths],
        "ignore_whitespace": ignore_whitespace,
        "overlap_mode": overlap_mode,
        "matched_questions": len(matched_questions),
        "exact_rows": int(exact.sum()),
        "reviewed_extra_rows": int(reviewed_only.sum()),
        "containment_extra_rows": int((matched & ~(exact | reviewed_only)).sum()),
        "removed_overlap_rows": int(matched.sum()),
        "removed_prompt_ids": [extract_index(v) for v in dataframe.loc[matched, "extra_info"]],
        "output_rows": len(filtered),
    }


def write_report(path: Path, report: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def prepare_dapo(
    input_path: Path,
    output_path: Path,
    *,
    report_path: Path | None = None,
    overwrite: bool = False,
    dry_run: bool = False,
    compression: str = "snappy",
    eval_dir: Path | None = None,
    exclude_eval: list[Path] | None = None,
    ignore_whitespace: bool = True,
    overlap_mode: str = "reviewed",
) -> dict[str, Any]:
    input_path = input_path.expanduser().resolve()
    output_path = output_path.expanduser().resolve()
    report_path = (
        report_path.expanduser().resolve()
        if report_path is not None
        else output_path.with_suffix(output_path.suffix + ".report.json")
    )
    if not input_path.is_file():
        raise FileNotFoundError(f"Input parquet not found: {input_path}")
    if eval_dir is not None and exclude_eval is not None:
        raise ValueError("Choose either eval_dir or exclude_eval")
    if exclude_eval is None:
        directory = (eval_dir or DEFAULT_EVAL_DIR).expanduser().resolve()
        if not directory.is_dir():
            raise FileNotFoundError(
                f"Missing math benchmark directory: {directory}. Provide --eval-dir, "
                "--exclude-eval FILE ... or explicitly disable filtering with --no-exclude-eval."
            )
        exclude_eval = [directory]
    paths = [Path(p).expanduser().resolve() for p in exclude_eval]
    for path in paths:
        if not (path.is_file() or path.is_dir()):
            raise FileNotFoundError(f"Missing evaluation input: {path}")
    if len({output_path, report_path}) != 2 or {input_path, *paths} & {output_path, report_path}:
        raise ValueError("Output and report must be distinct from each other and all inputs")
    if output_path.exists() and not overwrite and not dry_run:
        raise FileExistsError(f"Output already exists: {output_path}. Pass --overwrite to replace it.")

    table, dedup_stats = select_unique_rows(input_path)
    dataframe, prompt_stats = clean_prompts(table)
    if paths:
        dataframe, overlap_stats = exclude_eval_questions(dataframe, paths, ignore_whitespace, overlap_mode)
        dedup_stats.update(overlap_stats)
    report = {
        "input": str(input_path),
        "output": str(output_path),
        **dedup_stats,
        **prompt_stats,
    }
    write_report(report_path, report)

    if not dry_run:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        dataframe.to_parquet(output_path, index=False, compression=compression)

    return report


def main() -> None:
    args = parse_args()
    report = prepare_dapo(
        args.input,
        args.output,
        report_path=args.report,
        overwrite=args.overwrite,
        dry_run=args.dry_run,
        compression=args.compression,
        eval_dir=args.eval_dir,
        exclude_eval=args.exclude_eval,
        ignore_whitespace=args.ignore_whitespace,
        overlap_mode=args.overlap_mode,
    )
    print(
        f"input_rows={report['input_rows']} output_rows={report['output_rows']} "
        f"removed_duplicates={report['removed_duplicate_rows']}"
    )
    print(
        f"prefix_removed={report['prefix_removed']} "
        f"suffix_removed={report['suffix_removed']}"
    )
    if "matched_questions" in report:
        print(f"matched_questions={report['matched_questions']} "
              f"removed_overlap_rows={report['removed_overlap_rows']}")
    if args.dry_run:
        print("Dry run completed; parquet was not written.")
    else:
        print(f"Wrote prepared DAPO parquet to {report['output']}")


if __name__ == "__main__":
    main()

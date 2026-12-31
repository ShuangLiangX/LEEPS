#!/usr/bin/env python3
"""Evaluate OOD multiple-choice benchmarks with pass@1.
python eval/eval_ood.py --model_path /path/to/model
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import re
import tempfile
import time
import traceback
from pathlib import Path
from typing import Any

try:
    from tqdm import tqdm
except ImportError:
    def tqdm(iterable, **_kwargs):
        return iterable


DEFAULT_BENCHMARKS = ["GPQA-diamond", "ARC-C", "MMLU-Pro"]
DEFAULT_SYSTEM_PROMPT = "Please reason step by step, and only put your final choice within \\boxed{}."
ANSWER_FALLBACK_PATTERN = re.compile(
    r"(?im)\banswer[ \t]*:[ \t]*\$?([A-Z0-9])\$?[ \t]*[.!]?[ \t]*\r?$"
)


def parse_csv_arg(value: str | None) -> list[str] | None:
    if value is None:
        return None
    items = [item.strip() for item in value.split(",")]
    return [item for item in items if item]


def parse_model_info(model_path: str) -> dict[str, Any]:
    path = model_path.rstrip("/")
    parts = path.split("/")
    leaf = parts[-1] if parts else path

    if leaf == "hf_merged" and len(parts) >= 3:
        step_dir = parts[-2]
        method = parts[-3]
        match = re.fullmatch(r"global_step_(\d+)", step_dir)
        if match:
            step = int(match.group(1))
            model_key = f"{method}_{step}"
            return {
                "model_path": model_path,
                "method": method,
                "step": step,
                "model_key": model_key,
            }

    return {
        "model_path": model_path,
        "method": leaf,
        "step": None,
        "model_key": leaf,
    }


def choice_sort_key(choice: str) -> int:
    choice = str(choice).strip().upper()
    if choice.isdecimal():
        return int(choice)
    if len(choice) == 1 and "A" <= choice <= "Z":
        return ord(choice) - ord("A")
    return 10_000


def build_user_prompt(item: dict[str, Any]) -> str:
    lines = [str(item["question"]).strip(), ""]
    choices = item["choices"]
    for letter in sorted(choices, key=choice_sort_key):
        lines.append(f"{letter}. {str(choices[letter]).strip()}")
    return "\n".join(lines).strip()


def build_messages(item: dict[str, Any], system_prompt: str = DEFAULT_SYSTEM_PROMPT) -> list[dict[str, str]]:
    return [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": build_user_prompt(item)},
    ]


def last_boxed_only_string(text: str) -> str | None:
    idx = text.rfind("\\boxed")
    if idx < 0:
        return None
    brace_idx = text.find("{", idx)
    if brace_idx < 0:
        return None

    depth = 0
    for pos in range(brace_idx, len(text)):
        char = text[pos]
        if char == "{":
            depth += 1
        elif char == "}":
            depth -= 1
            if depth == 0:
                return text[idx : pos + 1]
    return None


def remove_boxed(boxed: str) -> str:
    left = "\\boxed"
    if not boxed.startswith(left):
        raise ValueError(f"not a boxed expression: {boxed}")
    brace_idx = boxed.find("{")
    if brace_idx < 0 or not boxed.endswith("}"):
        raise ValueError(f"malformed boxed expression: {boxed}")
    return boxed[brace_idx + 1 : -1]


def normalize_choice_text(text: str) -> str:
    cleaned = str(text).strip()
    cleaned = cleaned.replace("$", "").strip()
    cleaned = re.sub(r"\\(?:text|mathrm|mathbf)\{([^{}]*)\}", r"\1", cleaned)
    cleaned = cleaned.strip("{}[]() \t\n\r.:")
    match = re.fullmatch(r"(?:OPTION\s+)?([A-Z0-9])", cleaned.upper())
    return match.group(1) if match else ""


def extract_choice(response: str) -> str | None:
    tail = str(response)[-1000:]
    boxed = last_boxed_only_string(tail)
    if boxed is not None:
        choice = normalize_choice_text(remove_boxed(boxed))
        if choice:
            return choice

    matches = ANSWER_FALLBACK_PATTERN.findall(tail)
    if matches:
        return matches[-1].upper()
    return None


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    rows = []
    with path.open(encoding="utf-8") as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def load_datasets(dataset_dir: Path | str, benchmarks: list[str], limit: int | None = None) -> dict[str, list[dict[str, Any]]]:
    dataset_dir = Path(dataset_dir)
    datasets = {}
    for name in benchmarks:
        path = dataset_dir / f"{name}.jsonl"
        if not path.exists():
            available = ", ".join(p.stem for p in sorted(dataset_dir.glob("*.jsonl")))
            raise FileNotFoundError(f"Missing benchmark file: {path}. Available: {available}")
        rows = load_jsonl(path)
        if limit is not None:
            rows = rows[:limit]
        datasets[name] = rows
    return datasets


def score_dataset(
    bench_name: str,
    dataset: list[dict[str, Any]],
    responses: list[str],
    time_s: float,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    details = []
    correct = 0
    n = len(dataset)
    if len(responses) != n:
        raise ValueError(f"{bench_name}: expected {n} responses, got {len(responses)}")
    for item, response in zip(dataset, responses):
        pred = extract_choice(response)
        gold = str(item["answer"]).strip().upper()
        is_correct = pred == gold
        correct += int(is_correct)
        details.append(
            {
                "id": item["id"],
                "question": item["question"],
                "choices": item["choices"],
                "ground_truth": gold,
                "pred": pred,
                "correct": is_correct,
                "response": response,
            }
        )
    accuracy = correct / n if n else 0.0
    return (
        {
            "total": n,
            "correct": correct,
            "accuracy": accuracy,
            "pass@1": accuracy,
            "pass@1_correct": correct,
            "time_s": round(time_s, 1),
            "primary_metric": "pass@1",
        },
        details,
    )


def mean_accuracy(summary: dict[str, dict[str, Any]], benchmark_names: list[str]) -> float:
    values = [summary[name]["accuracy"] for name in benchmark_names if name in summary]
    return sum(values) / len(values) if values else 0.0


def build_results_payload(
    results: list[tuple[dict[str, Any], dict[str, dict[str, Any]], dict[str, list[dict[str, Any]]]]],
    benchmark_names: list[str],
) -> tuple[dict[str, Any], dict[str, Any], list[dict[str, Any]]]:
    models: dict[str, Any] = {}
    details: dict[str, Any] = {}
    rows: list[dict[str, Any]] = []
    summary_by_method: dict[str, Any] = {}

    for model_info, summary, model_details in results:
        avg = mean_accuracy(summary, benchmark_names)
        model_key = model_info["model_key"]
        method = model_info["method"]
        model_record = {
            "method": method,
            "step": model_info["step"],
            "model_path": model_info["model_path"],
            "benchmarks": summary,
            "avg": avg,
        }
        models[model_key] = model_record
        details[model_key] = model_details

        row = {
            "method": method,
            "step": model_info["step"],
            "model_key": model_key,
            "avg": avg,
            "is_best_for_method": False,
        }
        for name in benchmark_names:
            row[name] = summary.get(name, {}).get("accuracy")
        rows.append(row)

        method_summary = summary_by_method.setdefault(method, {"checkpoints": []})
        method_summary["checkpoints"].append(
            {
                "model_key": model_key,
                "step": model_info["step"],
                "model_path": model_info["model_path"],
                "avg": avg,
                "benchmarks": {
                    name: summary[name]["accuracy"]
                    for name in benchmark_names
                    if name in summary
                },
            }
        )

    best_ckpt = None
    if rows:
        best_row = max(rows, key=lambda row: row["avg"])
        best_ckpt = {
            "model_key": best_row["model_key"],
            "method": best_row["method"],
            "step": best_row["step"],
            "avg": best_row["avg"],
            "benchmarks": {
                name: best_row[name]
                for name in benchmark_names
                if name in best_row
            },
        }

    for method, method_summary in summary_by_method.items():
        best = max(method_summary["checkpoints"], key=lambda item: item["avg"])
        method_summary["best_ckpt_avg"] = best
        for row in rows:
            if row["method"] == method and row["model_key"] == best["model_key"]:
                row["is_best_for_method"] = True

    accuracy = {
        "models": models,
        "summary_by_method": summary_by_method,
        "best_ckpt_avg": best_ckpt,
    }
    return accuracy, details, rows


def load_existing_results(
    output_dir: Path | str,
) -> list[tuple[dict[str, Any], dict[str, dict[str, Any]], dict[str, list[dict[str, Any]]]]]:
    output_dir = Path(output_dir)
    accuracy_path = output_dir / "eval_ood_accuracy.json"
    details_path = output_dir / "eval_ood_details.json"

    if not accuracy_path.exists():
        return []

    with accuracy_path.open(encoding="utf-8") as f:
        accuracy = json.load(f)
    if details_path.exists():
        with details_path.open(encoding="utf-8") as f:
            details = json.load(f)
    else:
        details = {}

    results = []
    for model_key, record in accuracy.get("models", {}).items():
        model_info = {
            "model_key": model_key,
            "method": record.get("method"),
            "step": record.get("step"),
            "model_path": record.get("model_path"),
        }
        results.append(
            (
                model_info,
                record.get("benchmarks", {}),
                details.get(model_key, {}),
            )
        )
    return results


def merge_result(
    results: list[tuple[dict[str, Any], dict[str, dict[str, Any]], dict[str, list[dict[str, Any]]]]],
    result: tuple[dict[str, Any], dict[str, dict[str, Any]], dict[str, list[dict[str, Any]]]],
) -> None:
    model_info, summary, model_details = result
    model_key = model_info["model_key"]
    for idx, (old_info, old_summary, old_details) in enumerate(results):
        if old_info["model_key"] != model_key:
            continue
        merged_summary = dict(old_summary)
        merged_summary.update(summary)
        merged_details = dict(old_details)
        merged_details.update(model_details)
        results[idx] = (model_info, merged_summary, merged_details)
        return
    results.append(result)


def is_model_evaluated(
    model_path: str,
    results: list[tuple[dict[str, Any], dict[str, dict[str, Any]], dict[str, list[dict[str, Any]]]]],
    benchmark_names: list[str] | None = None,
) -> bool:
    model_key = parse_model_info(model_path)["model_key"]
    for model_info, summary, _details in results:
        if model_info["model_key"] != model_key:
            continue
        if not benchmark_names:
            return True
        return all(name in summary for name in benchmark_names)
    return False


def collect_model_paths(args: argparse.Namespace) -> list[str]:
    paths: list[str] = []
    if args.model_path:
        paths.append(args.model_path)
    if args.model_paths:
        paths.extend(parse_csv_arg(args.model_paths) or [])
    if args.model_list:
        with Path(args.model_list).expanduser().open(encoding="utf-8") as f:
            paths.extend(line.strip() for line in f if line.strip() and not line.lstrip().startswith("#"))
    unique_paths = []
    seen = set()
    for path in paths:
        if path not in seen:
            unique_paths.append(path)
            seen.add(path)
    if not unique_paths:
        raise ValueError("Provide at least one model via --model_path, --model_paths, or --model_list.")
    return unique_paths


def run_inference(
    model_path: str,
    datasets: dict[str, list[dict[str, Any]]],
    args: argparse.Namespace,
) -> tuple[dict[str, Any], dict[str, list[str]], dict[str, float]]:
    from vllm import LLM, SamplingParams

    model_info = parse_model_info(model_path)
    print(f"\n{'#' * 80}")
    print(f"# Model: {model_info['model_key']}")
    print(f"# Path:  {model_path}")
    print(f"{'#' * 80}")

    llm = LLM(
        model=model_path,
        tensor_parallel_size=args.tp,
        trust_remote_code=True,
        gpu_memory_utilization=args.gpu_memory_utilization,
    )
    tokenizer = llm.get_tokenizer()
    sampling_params = SamplingParams(temperature=0.0, max_tokens=args.max_tokens, n=1)

    responses_by_benchmark: dict[str, list[str]] = {}
    times_by_benchmark: dict[str, float] = {}
    for bench_name, dataset in datasets.items():
        print(f"\n[{bench_name}] Formatting {len(dataset)} prompts")
        prompts = []
        for item in tqdm(dataset, desc=f"Formatting {bench_name}"):
            text = tokenizer.apply_chat_template(
                build_messages(item, args.system_prompt),
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=True,
            )
            prompts.append(text)

        t0 = time.time()
        outputs = llm.generate(prompts, sampling_params)
        elapsed = time.time() - t0
        responses_by_benchmark[bench_name] = [output.outputs[0].text for output in outputs]
        times_by_benchmark[bench_name] = elapsed
        throughput = len(prompts) / elapsed if elapsed > 0 else 0.0
        print(f"[{bench_name}] Greedy inference: {elapsed:.1f}s ({throughput:.1f} prompts/s)")

    del llm
    try:
        import gc
        import torch

        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except ImportError:
        pass

    return model_info, responses_by_benchmark, times_by_benchmark


def evaluate_model(
    model_path: str,
    datasets: dict[str, list[dict[str, Any]]],
    args: argparse.Namespace,
) -> tuple[dict[str, Any], dict[str, dict[str, Any]], dict[str, list[dict[str, Any]]]]:
    model_info, responses_by_benchmark, times_by_benchmark = run_inference(model_path, datasets, args)
    summary = {}
    details = {}
    for bench_name, responses in responses_by_benchmark.items():
        bench_summary, bench_details = score_dataset(
            bench_name,
            datasets[bench_name],
            responses,
            times_by_benchmark[bench_name],
        )
        summary[bench_name] = bench_summary
        details[bench_name] = bench_details
        print(
            f"[{model_info['model_key']}] {bench_name}: "
            f"{bench_summary['correct']}/{bench_summary['total']} = {bench_summary['accuracy']:.2%}"
        )
    avg = mean_accuracy(summary, list(datasets.keys()))
    print(f"[{model_info['model_key']}] avg: {avg:.2%}")
    return model_info, summary, details


def parallel_eval_worker(
    model_path: str,
    datasets: dict[str, list[dict[str, Any]]],
    args: argparse.Namespace,
    gpu_id: int,
    result_queue: Any,
    evaluate_fn=evaluate_model,
) -> None:
    try:
        os.environ["CUDA_VISIBLE_DEVICES"] = str(gpu_id)
        model_info, summary, details = evaluate_fn(model_path, datasets, args)
        out = {
            "model_info": model_info,
            "summary": summary,
            "details": details,
        }
        tmp = tempfile.NamedTemporaryFile(
            mode="w",
            suffix=".json",
            prefix=f"eval_ood_{model_info['model_key']}_",
            delete=False,
            encoding="utf-8",
        )
        json.dump(out, tmp, ensure_ascii=False)
        tmp.close()
        result_queue.put((model_info["model_key"], tmp.name, None))
    except Exception as exc:
        result_queue.put((None, None, (str(exc), traceback.format_exc())))


def run_parallel_evaluation(
    model_paths: list[str],
    datasets: dict[str, list[dict[str, Any]]],
    args: argparse.Namespace,
    gpu_ids: list[int],
    benchmark_names: list[str] | None = None,
    output_dir: Path | str | None = None,
    initial_results: list[tuple[dict[str, Any], dict[str, dict[str, Any]], dict[str, list[dict[str, Any]]]]] | None = None,
    process_cls=None,
    queue_cls=None,
    evaluate_fn=evaluate_model,
) -> list[tuple[dict[str, Any], dict[str, dict[str, Any]], dict[str, list[dict[str, Any]]]]]:
    if not gpu_ids:
        raise ValueError("At least one GPU id is required for parallel evaluation.")

    if process_cls is None or queue_cls is None:
        import multiprocessing as mp

        process_cls = process_cls or mp.Process
        queue_cls = queue_cls or mp.Queue

    all_results = list(initial_results or [])
    n_gpus = len(gpu_ids)
    for batch_start in range(0, len(model_paths), n_gpus):
        batch_paths = model_paths[batch_start : batch_start + n_gpus]
        batch_end = batch_start + len(batch_paths)
        print(
            f"\n{'=' * 80}\n"
            f"Parallel batch [{batch_start + 1}-{batch_end}] / {len(model_paths)} "
            f"({len(batch_paths)} models on {len(batch_paths)} GPUs)\n"
            f"{'=' * 80}"
        )

        result_queue = queue_cls()
        procs = []
        for i, model_path in enumerate(batch_paths):
            gpu_id = gpu_ids[i % n_gpus]
            proc = process_cls(
                target=parallel_eval_worker,
                args=(model_path, datasets, args, gpu_id, result_queue, evaluate_fn),
            )
            proc.start()
            procs.append(proc)

        for _ in procs:
            model_key, result_path, error = result_queue.get()
            if error:
                print(f"\n[ERROR] OOD evaluation failed: {error[0]}")
                print(error[1])
                continue
            with open(result_path, encoding="utf-8") as f:
                data = json.load(f)
            os.remove(result_path)
            result = (data["model_info"], data["summary"], data["details"])
            if benchmark_names is not None and output_dir is not None:
                append_result_and_save(all_results, result, benchmark_names, output_dir)
            else:
                all_results.append(result)
            print(f"Collected result for {model_key}")

        for proc in procs:
            proc.join()

    return all_results


def save_results(
    output_dir: Path | str,
    accuracy: dict[str, Any],
    details: dict[str, Any],
    rows: list[dict[str, Any]],
    benchmark_names: list[str],
) -> None:
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    accuracy_path = output_dir / "eval_ood_accuracy.json"
    details_path = output_dir / "eval_ood_details.json"
    csv_path = output_dir / "eval_ood_summary.csv"

    write_text_atomic(accuracy_path, json.dumps(accuracy, indent=4, ensure_ascii=False))
    write_text_atomic(details_path, json.dumps(details, indent=4, ensure_ascii=False))

    fieldnames = ["method", "step", "model_key", "avg"] + benchmark_names + ["is_best_for_method"]
    tmp_csv = tempfile.NamedTemporaryFile(
        mode="w",
        newline="",
        encoding="utf-8",
        dir=output_dir,
        prefix=f".{csv_path.name}.",
        suffix=".tmp",
        delete=False,
    )
    try:
        f = tmp_csv
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in sorted(rows, key=lambda r: (r["method"], -1 if r["step"] is None else r["step"])):
            writer.writerow({key: row.get(key) for key in fieldnames})
        f.close()
        os.replace(tmp_csv.name, csv_path)
    except Exception:
        tmp_csv.close()
        try:
            os.unlink(tmp_csv.name)
        except FileNotFoundError:
            pass
        raise

    print(f"\nResults saved to {output_dir}")
    print(f"  {accuracy_path}")
    print(f"  {details_path}")
    print(f"  {csv_path}")
    if accuracy.get("best_ckpt_avg"):
        best = accuracy["best_ckpt_avg"]
        print(
            "Best checkpoint by avg: "
            f"{best['model_key']} avg={best['avg']:.2%}"
        )


def write_text_atomic(path: Path, text: str) -> None:
    tmp = tempfile.NamedTemporaryFile(
        mode="w",
        encoding="utf-8",
        dir=path.parent,
        prefix=f".{path.name}.",
        suffix=".tmp",
        delete=False,
    )
    try:
        tmp.write(text)
        tmp.close()
        os.replace(tmp.name, path)
    except Exception:
        tmp.close()
        try:
            os.unlink(tmp.name)
        except FileNotFoundError:
            pass
        raise


def append_result_and_save(
    results: list[tuple[dict[str, Any], dict[str, dict[str, Any]], dict[str, list[dict[str, Any]]]]],
    result: tuple[dict[str, Any], dict[str, dict[str, Any]], dict[str, list[dict[str, Any]]]],
    benchmark_names: list[str],
    output_dir: Path | str,
) -> tuple[dict[str, Any], dict[str, Any], list[dict[str, Any]]]:
    merge_result(results, result)
    accuracy, details, rows = build_results_payload(results, benchmark_names)
    save_results(output_dir, accuracy, details, rows, benchmark_names)
    return accuracy, details, rows


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model_path", type=str, default=None, help="Single model/checkpoint path.")
    parser.add_argument("--model_paths", type=str, default=None, help="Comma-separated model/checkpoint paths.")
    parser.add_argument("--model_list", type=str, default=None, help="Text file with one model/checkpoint path per line.")
    parser.add_argument(
        "--benchmarks",
        type=str,
        default=",".join(DEFAULT_BENCHMARKS),
        help="Comma-separated OOD benchmarks to evaluate.",
    )
    parser.add_argument(
        "--dataset_dir",
        type=str,
        default=str(Path(__file__).resolve().parents[1] / "dataset" / "OOD" / "processed"),
    )
    parser.add_argument("--output_dir", type=str, default="eval_ood")
    parser.add_argument("--tp", type=int, default=1)
    parser.add_argument("--max_tokens", type=int, default=3072)
    parser.add_argument("--gpu_memory_utilization", type=float, default=0.7)
    parser.add_argument("--parallel", action="store_true", help="Evaluate checkpoints in parallel across GPUs.")
    parser.add_argument("--gpus", type=str, default="0,1,2,3,4,5,6,7", help="Comma-separated GPU ids for --parallel.")
    parser.add_argument("--limit", type=int, default=None, help="Optional per-benchmark limit for smoke tests.")
    parser.add_argument("--force", action="store_true", help="Re-evaluate models even if requested benchmark results already exist.")
    parser.add_argument(
        "--system_prompt",
        type=str,
        default=DEFAULT_SYSTEM_PROMPT,
        help="System prompt used for every OOD multiple-choice question.",
    )
    args = parser.parse_args()
    try:
        collect_model_paths(args)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    return args


def main() -> None:
    args = parse_args()
    benchmark_names = parse_csv_arg(args.benchmarks) or DEFAULT_BENCHMARKS
    datasets = load_datasets(args.dataset_dir, benchmark_names, args.limit)
    print("Loaded OOD datasets:")
    for name, rows in datasets.items():
        print(f"  {name}: {len(rows)}")

    model_paths = collect_model_paths(args)

    results = load_existing_results(args.output_dir)
    if results:
        print(f"\nFound existing OOD results in {args.output_dir}: {len(results)} models")
    if not args.force and results:
        pending_paths = []
        skipped = []
        for model_path in model_paths:
            model_key = parse_model_info(model_path)["model_key"]
            if is_model_evaluated(model_path, results, benchmark_names):
                skipped.append(model_key)
            else:
                pending_paths.append(model_path)
        if skipped:
            print(f"  Skipping models with requested benchmark results: {skipped}")
        model_paths = pending_paths

    if not model_paths:
        if results:
            accuracy, details, rows = build_results_payload(results, benchmark_names)
            save_results(args.output_dir, accuracy, details, rows, benchmark_names)
            print("No pending OOD models to evaluate.")
            return
        raise ValueError("No OOD models to evaluate.")

    if args.parallel:
        gpu_ids = [int(gpu.strip()) for gpu in args.gpus.split(",") if gpu.strip()]
        results = run_parallel_evaluation(
            model_paths,
            datasets,
            args,
            gpu_ids,
            benchmark_names=benchmark_names,
            output_dir=args.output_dir,
            initial_results=results,
        )
    else:
        for model_path in model_paths:
            result = evaluate_model(model_path, datasets, args)
            append_result_and_save(results, result, benchmark_names, args.output_dir)


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""
Math benchmark evaluation script.

Usage:
    # Default eval: pass@1 for most benchmarks; configured benchmarks also run avg@16.
    python eval/eval_benchmarks_rule.py --model_path /path/to/model

    # Parallel eval.
    python eval/eval_benchmarks_rule.py --model_list checkpoints.txt --parallel

    # Re-run only one benchmark and merge it into existing eval_accuracy/eval_details.
    python eval/eval_benchmarks_rule.py --model_path /path/to/model --benchmarks AIME24 --force

    # Use Math-Verify scoring instead of the default boxed-string rule.
    python eval/eval_benchmarks_rule.py --model_list checkpoints.txt \
        --parallel --use_math_verify --output_dir outputs/eval_math_verify --force

    # Use training rollout temperature instead of validation temperature.
    python eval/eval_benchmarks_rule.py --model_list checkpoints.txt --parallel \
        --sample_temperature 1.0 --output_dir ./outputs/eval_results-2.5-temp1

    python eval/eval_benchmarks_rule.py --model_path /path/to/model \
        --benchmarks OlympiadBench --force --use_math_verify \
        --output_dir outputs/eval_olympiad_math_verify
Features:
    - Auto-skip models that already have results in eval_accuracy.json
    - Supports more models than GPUs (will run sequentially on each GPU)
    - Inference can run in parallel across GPUs; scoring uses a local reward function
    - Configured sampled evaluation reports pass@16 and avg@16 alongside pass@1
    - Can re-run selected benchmarks without dropping existing benchmark results
"""

import argparse
import importlib.util
import json
import os
import time
from pathlib import Path

try:
    from tqdm import tqdm
except ImportError:
    def tqdm(iterable, **_kwargs):
        return iterable


EVAL_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = EVAL_DIR.parent
DEFAULT_DATASET_DIR = PROJECT_ROOT / "data"
DEFAULT_SYSTEM_PROMPT = "Please reason step by step, and put your final answer within \\boxed{}."
DEFAULT_REWARD_FILE = PROJECT_ROOT / "recipe" / "leeps" / "reward_func" / "math_reward.py"
MATH_VERIFY_REWARD_FILE = EVAL_DIR / "reward_math_verify.py"
_BOXED_HELPERS = None


def build_messages(problem, system_prompt=DEFAULT_SYSTEM_PROMPT):
    return [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": str(problem)},
    ]


# ---------------------------------------------------------------------------
# Local reward/helper loading
# ---------------------------------------------------------------------------

def _load_python_module(module_path, module_name):
    path = Path(module_path).expanduser()
    if not path.is_absolute():
        path = EVAL_DIR / path
    path = path.resolve()
    if not path.is_file():
        raise FileNotFoundError(f"Python module not found: {path}")

    spec = importlib.util.spec_from_file_location(module_name, path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Could not load Python module: {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module, path


def load_boxed_helpers():
    global _BOXED_HELPERS
    if _BOXED_HELPERS is None:
        module, reward_path = _load_python_module(DEFAULT_REWARD_FILE, "leeps_math_reward_helpers")
        missing = [
            name
            for name in ("last_boxed_only_string", "remove_boxed")
            if not hasattr(module, name)
        ]
        if missing:
            raise RuntimeError(
                f"Reward file {reward_path} is missing boxed helper(s): {', '.join(missing)}"
            )
        _BOXED_HELPERS = module.last_boxed_only_string, module.remove_boxed
    return _BOXED_HELPERS


# ---------------------------------------------------------------------------
# Dataset loaders
# ---------------------------------------------------------------------------

def load_math500(base_dir):
    path = os.path.join(base_dir, "MATH-500", "test.jsonl")
    data = []
    with open(path) as f:
        for line in f:
            d = json.loads(line)
            data.append({
                "id": d.get("unique_id", str(len(data))),
                "problem": d["problem"],
                "answer": d["answer"],
            })
    return data


def load_minerva_math(base_dir):
    import pandas as pd
    last_boxed_only_string, remove_boxed = load_boxed_helpers()
    path = os.path.join(base_dir, "Minerva-Math", "data", "train-00000-of-00001.parquet")
    df = pd.read_parquet(path)
    data = []
    for _, row in df.iterrows():
        boxed = last_boxed_only_string(row["solution"])
        if boxed is None:
            continue
        answer = remove_boxed(boxed)
        data.append({
            "id": str(row.get("idx", len(data))),
            "problem": row["problem"],
            "answer": answer,
        })
    return data


def load_amc23(base_dir):
    import pandas as pd
    path = os.path.join(base_dir, "amc23", "data", "test-00000-of-00001.parquet")
    df = pd.read_parquet(path)
    data = []
    for _, row in df.iterrows():
        answer = str(row["answer"])
        if answer.endswith(".0"):
            answer = answer[:-2]
        data.append({
            "id": str(row["id"]),
            "problem": row["question"],
            "answer": answer,
        })
    return data


def load_aime24(base_dir):
    import pandas as pd
    last_boxed_only_string, remove_boxed = load_boxed_helpers()
    path = os.path.join(base_dir, "aime24", "test-00000-of-00001.parquet")
    df = pd.read_parquet(path)
    data = []
    for _, row in df.iterrows():
        boxed = last_boxed_only_string(row["solution"])
        answer = remove_boxed(boxed) if boxed else row["solution"]
        data.append({
            "id": str(row["id"]),
            "problem": row["problem"],
            "answer": answer,
        })
    return data


def load_aime25(base_dir):
    path = os.path.join(base_dir, "aime25", "test.jsonl")
    data = []
    with open(path) as f:
        for line in f:
            d = json.loads(line)
            data.append({
                "id": str(d["id"]),
                "problem": d["problem"],
                "answer": str(d["answer"]),
            })
    return data
def load_olympiad_bench(base_dir):
    import pandas as pd
    import numpy as np
    ob_dir = os.path.join(base_dir, "OlympiadBench", "OlympiadBench")
    subset = "OE_TO_maths_en_COMP"
    path = os.path.join(ob_dir, subset, f"{subset}.parquet")
    df = pd.read_parquet(path)
    df = df[df["is_multiple_answer"] == False].reset_index(drop=True)
    data = []
    for _, row in df.iterrows():
        fa = row["final_answer"]
        if fa is None or (isinstance(fa, np.ndarray) and len(fa) == 0):
            continue
        answer = str(fa[0]) if isinstance(fa, np.ndarray) else str(fa)
        answer = answer.strip().strip("$").strip()
        data.append({
            "id": str(row["id"]),
            "problem": row["question"],
            "answer": answer,
        })
    return data


BENCHMARKS = {
    "MATH-500":       load_math500,
    "Minerva-Math":   load_minerva_math,
    "AMC23":          load_amc23,
    "AIME24":         load_aime24,
    "AIME25":         load_aime25,
    "OlympiadBench":  load_olympiad_bench,
}


def parse_csv_arg(value):
    if value is None:
        return None
    items = [item.strip() for item in value.split(",")]
    return [item for item in items if item]


def collect_model_paths(args):
    paths = []
    if args.model_path:
        paths.append(args.model_path)
    if args.model_paths:
        paths.extend(parse_csv_arg(args.model_paths) or [])
    if args.model_list:
        with Path(args.model_list).expanduser().open(encoding="utf-8") as f:
            paths.extend(
                line.strip()
                for line in f
                if line.strip() and not line.lstrip().startswith("#")
            )

    unique_paths = []
    seen = set()
    for path in paths:
        expanded = str(Path(path).expanduser())
        if expanded not in seen:
            unique_paths.append(expanded)
            seen.add(expanded)

    if not unique_paths:
        raise ValueError(
            "Provide at least one model via --model_path, --model_paths, or --model_list."
        )
    return unique_paths


def select_benchmark_loaders(benchmarks_arg, available_benchmarks=None):
    available_benchmarks = available_benchmarks or BENCHMARKS
    requested = parse_csv_arg(benchmarks_arg)
    if not requested:
        return dict(available_benchmarks)

    unknown = [name for name in requested if name not in available_benchmarks]
    if unknown:
        available = ", ".join(available_benchmarks.keys())
        raise ValueError(
            f"Unknown benchmark(s): {', '.join(unknown)}. Available benchmarks: {available}"
        )

    selected = {}
    for name in requested:
        selected.setdefault(name, available_benchmarks[name])
    return selected


# Benchmarks that use pass@k evaluation (generate k responses, correct if any is right).
# Keep every benchmark explicit so the evaluation protocol is visible in one place.
PASS_AT_K_BENCHMARKS = {
    "MATH-500": 1,
    "Minerva-Math": 1,
    "AMC23": 16,
    "AIME24": 16,
    "AIME25": 16,
    "OlympiadBench": 1,
}


def get_pass_at_k(bench_name):
    return PASS_AT_K_BENCHMARKS[bench_name]


def resolve_reward_file(args):
    if getattr(args, "reward_file", None):
        return args.reward_file
    if getattr(args, "use_math_verify", False):
        return MATH_VERIFY_REWARD_FILE
    return DEFAULT_REWARD_FILE


def configure_math_verify_timeout(args):
    timeout = getattr(args, "math_verify_timeout", None)
    if timeout is not None:
        os.environ["MATH_VERIFY_TIMEOUT_SECONDS"] = str(timeout)


# ---------------------------------------------------------------------------
# Scoring (rule function, run sequentially in main process)
# ---------------------------------------------------------------------------

def load_compute_score(reward_file):
    module, reward_path = _load_python_module(reward_file, "eval_reward_func")
    if not hasattr(module, "compute_score"):
        raise RuntimeError(f"Reward file does not define compute_score: {reward_path}")
    return module.compute_score, reward_path


def score_rollout(compute_score, rollout, ground_truth):
    result = compute_score(solution_str=rollout, ground_truth=ground_truth)
    if isinstance(result, dict):
        score = result.get("acc", result.get("score", 0.0))
    else:
        score = result
    return float(score), result


def score_responses(dataset, responses, compute_score, pass_at_k=1):
    """Score model responses using a rule compute_score function.

    If pass_at_k > 1, responses is a list of lists (k responses per problem).
    A problem is correct if ANY of the k responses is correct.
    avg@k is the mean rollout-level correctness across the same k responses.
    """
    if not isinstance(pass_at_k, int) or pass_at_k < 1:
        raise ValueError("pass_at_k must be a positive integer")
    n = len(dataset)
    if len(responses) != n:
        raise ValueError(f"Expected responses for {n} questions, got {len(responses)}")
    for idx, response in enumerate(responses):
        if pass_at_k == 1:
            valid = isinstance(response, str)
        else:
            valid = (isinstance(response, (list, tuple)) and len(response) == pass_at_k
                     and all(isinstance(text, str) for text in response))
        if not valid:
            received = len(response) if isinstance(response, (list, tuple)) else type(response).__name__
            raise ValueError(
                f"Question {idx} (id={dataset[idx]['id']}): expected {pass_at_k} text response(s), got {received}"
            )

    if pass_at_k > 1:
        results = []
        correct = 0
        sample_correct = 0

        for idx in range(n):
            item = dataset[idx]
            item_responses = responses[idx]
            scores_and_results = [
                score_rollout(compute_score, resp, item["answer"])
                for resp in item_responses
            ]
            scores = [score for score, _ in scores_and_results]
            raw_results = [raw for _, raw in scores_and_results]

            # pass@k: correct if any response is correct
            is_correct = any(score >= 1.0 for score in scores)
            correct += int(is_correct)

            # Count how many of k responses are correct
            n_correct = sum(int(score >= 1.0) for score in scores)
            sample_correct += n_correct

            results.append({
                "id": item["id"],
                "problem": item["problem"],
                "ground_truth": item["answer"],
                "correct": is_correct,
                "n_correct_of_k": n_correct,
                "pass_at_k": pass_at_k,
                "scores": scores,
                "raw_results": raw_results,
                "responses": item_responses,
                "avg_correct_rate": n_correct / pass_at_k if pass_at_k > 0 else 0.0,
            })

        sample_total = n * pass_at_k
        pass_accuracy = correct / n if n > 0 else 0
        return {
            "total": n,
            "correct": correct,
            "accuracy": pass_accuracy,
            "pass_accuracy": pass_accuracy,
            "pass_at_k": pass_at_k,
            "sample_correct": sample_correct,
            "sample_total": sample_total,
            "avg_at_k": sample_correct / sample_total if sample_total > 0 else 0,
            "details": results,
        }

    results = []
    correct = 0

    for idx in range(n):
        item = dataset[idx]
        response = responses[idx]
        score, raw_result = score_rollout(compute_score, response, item["answer"])

        is_correct = score >= 1.0
        correct += int(is_correct)

        results.append({
            "id": item["id"],
            "problem": item["problem"],
            "ground_truth": item["answer"],
            "score": score,
            "raw_result": raw_result,
            "correct": is_correct,
            "response": response,
        })

    return {
        "total": n,
        "correct": correct,
        "accuracy": correct / n if n > 0 else 0,
        "details": results,
    }


# ---------------------------------------------------------------------------
# Inference only (run in parallel on GPUs)
# ---------------------------------------------------------------------------

def run_inference(model_path, all_datasets, args, gpu_id=None):
    """Run inference only, return raw responses (no scoring)."""
    if gpu_id is not None:
        os.environ["CUDA_VISIBLE_DEVICES"] = str(gpu_id)

    from vllm import LLM, SamplingParams

    model_name = get_model_key(model_path)
    gpu_info = f" (GPU {gpu_id})" if gpu_id is not None else ""
    print(f"\n{'#' * 70}")
    print(f"# Model: {model_name}{gpu_info}")
    print(f"# Path:  {model_path}")
    print(f"{'#' * 70}")

    llm = LLM(
        model=model_path,
        tensor_parallel_size=args.tp,
        trust_remote_code=True,
        gpu_memory_utilization=args.gpu_memory_utilization,
    )
    tokenizer = llm.get_tokenizer()

    # pass@1 is always greedy so it remains comparable with previous runs.
    sampling_params_greedy = SamplingParams(
        temperature=0.0,
        max_tokens=args.max_tokens,
        n=1,
    )
    all_responses = {}
    bench_list = list(all_datasets.items())
    for bi, (bench_name, dataset) in enumerate(bench_list, 1):
        pass_k = get_pass_at_k(bench_name)
        print(f"\n{'=' * 150}")
        print(f"  [{bi}/{len(bench_list)}] {bench_name} ({len(dataset)} problems) [pass@1]"
              + (f" + [pass@{pass_k}/avg@{pass_k}]" if pass_k > 1 else ""))
        print(f"{'=' * 150}")
        # dataset = [dataset[0]]
        # Build prompts
        formatted = []
        for item in tqdm(dataset, desc="  Formatting prompts"):
            system_prompt = getattr(args, "system_prompt", None)
            if system_prompt is None:
                messages = [{"role": "user", "content": str(item["problem"])}]
            else:
                messages = build_messages(item["problem"], system_prompt)
            text = tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=True,
            )
            formatted.append(text)

        # Greedy inference for pass@1.
        t0 = time.time()
        outputs = llm.generate(formatted, sampling_params_greedy)
        elapsed = time.time() - t0
        throughput = len(formatted) / elapsed if elapsed > 0 else 0.0
        print(f"  Greedy inference: {elapsed:.1f}s ({throughput:.1f} prompts/s)")

        responses = [o.outputs[0].text for o in outputs]
        bench_responses = {
            "responses": responses,
            "time_s": round(elapsed, 1),
        }

        if pass_k > 1:
            sampling_params_sample = SamplingParams(
                temperature=args.sample_temperature,
                top_p=args.top_p,
                top_k=args.top_k,
                max_tokens=args.max_tokens,
                n=pass_k,
            )
            t0 = time.time()
            sample_outputs = llm.generate(formatted, sampling_params_sample)
            sample_elapsed = time.time() - t0
            sample_throughput = len(formatted) / sample_elapsed if sample_elapsed > 0 else 0.0
            print(
                f"  Sampled inference n={pass_k}: "
                f"{sample_elapsed:.1f}s ({sample_throughput:.1f} prompts/s)"
            )
            bench_responses.update({
                "sample_responses": [[o.text for o in out.outputs] for out in sample_outputs],
                "sample_time_s": round(sample_elapsed, 1),
            })

        all_responses[bench_name] = bench_responses

    # Cleanup
    del llm
    import gc, torch
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    return model_name, all_responses


# ---------------------------------------------------------------------------
# Check existing results
# ---------------------------------------------------------------------------

def load_existing_results(output_dir):
    """Load existing evaluation results from output directory."""
    accuracy_path = os.path.join(output_dir, "eval_accuracy.json")
    details_path = os.path.join(output_dir, "eval_details.json")

    existing = {}
    if os.path.exists(accuracy_path):
        with open(accuracy_path) as f:
            existing["accuracy"] = json.load(f)
    if os.path.exists(details_path):
        with open(details_path) as f:
            existing["details"] = json.load(f)

    return existing


def get_model_key(model_path):
    """Get a unique key for the model."""
    import re
    path = model_path.rstrip("/")
    parts = path.split("/")

    if parts[-1] == "hf_merged":
        global_step_dir = parts[-2] if len(parts) >= 2 else ""
        task_name = parts[-3] if len(parts) >= 3 else "unknown"
        match = re.match(r"global_step_(\d+)", global_step_dir)
        if match:
            return f"{task_name}_{match.group(1)}"
        return f"{task_name}_{global_step_dir}"

    return parts[-1]


def is_model_evaluated(model_path, existing_results, benchmark_names=None):
    """Check if a model already has results for the requested benchmarks."""
    if "accuracy" not in existing_results:
        return False
    model_key = get_model_key(model_path)
    if model_key not in existing_results["accuracy"]:
        return False
    if not benchmark_names:
        return True

    benchmarks = existing_results["accuracy"][model_key].get("benchmarks", {})
    return all(name in benchmarks for name in benchmark_names)


# ---------------------------------------------------------------------------
# Save results
# ---------------------------------------------------------------------------

def save_results(output_dir, all_results):
    """Save all results, merging with existing if any."""
    os.makedirs(output_dir, exist_ok=True)

    existing = load_existing_results(output_dir)
    accuracy_data = existing.get("accuracy", {})
    details_data = existing.get("details", {})

    for model_name, summary, _run_overall, all_details in all_results:
        model_accuracy = dict(accuracy_data.get(model_name, {}))
        merged_summary = dict(model_accuracy.get("benchmarks", {}))
        merged_summary.update(summary)
        model_accuracy["benchmarks"] = merged_summary
        model_accuracy["overall"] = build_overall_metrics(merged_summary)
        accuracy_data[model_name] = model_accuracy

        model_details = dict(details_data.get(model_name, {}))
        model_details.update(all_details)
        details_data[model_name] = model_details

    accuracy_path = os.path.join(output_dir, "eval_accuracy.json")
    with open(accuracy_path, "w") as f:
        json.dump(accuracy_data, f, indent=4, ensure_ascii=False)

    details_path = os.path.join(output_dir, "eval_details.json")
    with open(details_path, "w") as f:
        json.dump(details_data, f, indent=4, ensure_ascii=False)

    print(f"\n{'=' * 150}")
    print(f"  Results saved:")
    print(f"    {accuracy_path}")
    print(f"    {details_path}")
    print(f"{'=' * 150}")


def score_benchmark_outputs(bench_name, dataset, bench_data, compute_score, args, log_prefix=""):
    """Score greedy pass@1 and configured sampled pass@k from one inference batch."""
    pass_k = get_pass_at_k(bench_name)
    greedy_result = score_responses(
        dataset,
        bench_data["responses"],
        compute_score=compute_score,
        pass_at_k=1,
    )
    print(
        f"  {log_prefix}[{bench_name}] Pass@1: "
        f"{greedy_result['correct']}/{greedy_result['total']} = {greedy_result['accuracy']:.2%}"
    )

    summary = {
        "total": greedy_result["total"],
        "correct": greedy_result["correct"],
        "accuracy": greedy_result["accuracy"],
        "primary_metric": "pass@1",
        "problem_total": greedy_result["total"],
        "pass@1": greedy_result["accuracy"],
        "pass@1_correct": greedy_result["correct"],
        "time_s": bench_data["time_s"],
    }
    details = greedy_result["details"]

    if pass_k > 1:
        if "sample_responses" not in bench_data:
            raise ValueError(f"{bench_name}: missing sampled responses for avg@{pass_k}")
        sample_result = score_responses(
            dataset,
            bench_data["sample_responses"],
            compute_score=compute_score,
            pass_at_k=pass_k,
        )
        pass_key = f"pass@{pass_k}"
        avg_key = f"avg@{pass_k}"
        summary.update({
            "total": sample_result["sample_total"],
            "correct": sample_result["sample_correct"],
            "accuracy": sample_result["avg_at_k"],
            "primary_metric": avg_key,
            pass_key: sample_result["pass_accuracy"],
            avg_key: sample_result["avg_at_k"],
            f"{pass_key}_correct": sample_result["correct"],
            "sample_correct": sample_result["sample_correct"],
            "sample_total": sample_result["sample_total"],
            "sample_n": pass_k,
            "sample_temperature": args.sample_temperature,
            "top_p": args.top_p,
            "top_k": args.top_k,
            f"time_s_sample{pass_k}": bench_data["sample_time_s"],
        })

        # Keep the old detail list shape and attach sampled rollout fields.
        for greedy_detail, sample_detail in zip(details, sample_result["details"]):
            greedy_detail.update({
                "sample_pass_at_k": pass_k,
                "sample_correct": sample_detail["correct"],
                "sample_n_correct_of_k": sample_detail["n_correct_of_k"],
                "sample_scores": sample_detail["scores"],
                "sample_responses": sample_detail["responses"],
                "sample_avg_correct_rate": sample_detail["avg_correct_rate"],
            })

        print(
            f"  {log_prefix}[{bench_name}] {pass_key}: "
            f"{sample_result['correct']}/{sample_result['total']} = {sample_result['pass_accuracy']:.2%}; "
            f"{avg_key}: {sample_result['sample_correct']}/{sample_result['sample_total']} = "
            f"{sample_result['avg_at_k']:.2%}"
        )

    return summary, details


def build_overall_metrics(summary):
    """Simple mean of each benchmark's primary accuracy."""
    if not summary:
        return 0
    return sum(s["accuracy"] for s in summary.values()) / len(summary)


def format_metric(value):
    if value is None:
        return "-"
    return f"{value:.1%}"


def get_overall_metric(overall, key):
    if isinstance(overall, dict):
        return overall.get(key)
    if key == "pass@1":
        return overall
    return None


# ---------------------------------------------------------------------------
# Worker: full pipeline (inference + scoring) on a single GPU
# ---------------------------------------------------------------------------

def _full_eval_worker(model_path, all_datasets, args, gpu_id, result_queue):
    """Worker that runs the full pipeline on one GPU:
       1. vLLM inference  →  release GPU
       2. Rule-based scoring via reward_file.compute_score
       3. Write results to temp file, send path via queue.
    """
    import tempfile
    try:
        # ---- Step 1: Inference ----
        model_name, all_responses = run_inference(model_path, all_datasets, args, gpu_id)
        reward_compute_score, reward_path = load_compute_score(args.reward_file)
        print(f"  [GPU {gpu_id}] Loaded reward function from {reward_path}")

        # ---- Step 2: Score every benchmark ----
        summary = {}
        all_details = {}

        for bench_name, bench_data in all_responses.items():
            dataset = all_datasets[bench_name]

            print(f"\n  [GPU {gpu_id}] [{bench_name}] Scoring...")
            bench_summary, bench_details = score_benchmark_outputs(
                bench_name,
                dataset,
                bench_data,
                compute_score=reward_compute_score,
                args=args,
                log_prefix=f"[GPU {gpu_id}] ",
            )
            summary[bench_name] = bench_summary
            all_details[bench_name] = bench_details

        avg_acc = build_overall_metrics(summary)

        # ---- Step 3: Write results to temp file ----
        out = {
            "model_name": model_name,
            "summary": summary,
            "avg_acc": avg_acc,
            "details": all_details,
        }
        tmp = tempfile.NamedTemporaryFile(
            mode="w", suffix=".json", prefix=f"eval_{model_name}_", delete=False
        )
        json.dump(out, tmp, ensure_ascii=False)
        tmp.close()
        result_queue.put((model_name, tmp.name, None))

    except Exception as e:
        import traceback
        result_queue.put((None, None, (str(e), traceback.format_exc())))


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description="Math Benchmark Evaluation")
    parser.add_argument("--model_path", type=str, default=None, help="Single model/checkpoint path.")
    parser.add_argument(
        "--model_paths",
        type=str,
        default=None,
        help="Comma-separated model/checkpoint paths.",
    )
    parser.add_argument(
        "--model_list",
        type=str,
        default=None,
        help="Text file with one model/checkpoint path per line.",
    )
    parser.add_argument("--dataset_dir", type=str, default=str(DEFAULT_DATASET_DIR))
    parser.add_argument("--output_dir", type=str, default="./outputs/eval_results-2.5")
    parser.add_argument("--tp", type=int, default=1)
    parser.add_argument("--max_tokens", type=int, default=3072)
    parser.add_argument("--gpu_memory_utilization", type=float, default=0.7)
    parser.add_argument("--parallel", action="store_true")
    parser.add_argument("--gpus", type=str, default='0,1,2,3,4,5,6,7')
    parser.add_argument("--force", action="store_true")
    parser.add_argument(
        "--benchmarks",
        type=str,
        default=None,
        help=(
            "Comma-separated benchmark names to run, e.g. AIME24 or "
            "MATH-500,AIME24. Default: run all benchmarks."
        ),
    )
    parser.add_argument(
        "--sample_temperature",
        type=float,
        default=0.6,
        help="Sampled eval temperature; defaults to the training validation temperature.",
    )
    parser.add_argument("--top_p", type=float, default=1.0, help="Sampled eval nucleus sampling value.")
    parser.add_argument("--top_k", type=int, default=-1, help="Sampled eval top-k value; -1 matches vLLM configs.")
    parser.add_argument(
        "--use_math_verify",
        action="store_true",
        help="Use local Math-Verify scoring via reward_math_verify.py unless --reward_file is set.",
    )
    parser.add_argument("--math_verify_timeout", type=int, default=30)
    parser.add_argument(
        "--reward_file",
        type=str,
        default=None,
        help="Reward function file. It must expose compute_score(solution_str, ground_truth, ...).",
    )
    parser.add_argument(
        "--system_prompt",
        type=str,
        default=DEFAULT_SYSTEM_PROMPT,
        help="System prompt prepended to every benchmark question.",
    )
    args = parser.parse_args()
    args.reward_file = resolve_reward_file(args)
    configure_math_verify_timeout(args)
    try:
        selected_benchmark_loaders = select_benchmark_loaders(args.benchmarks)
    except ValueError as exc:
        parser.error(str(exc))
    selected_benchmark_names = list(selected_benchmark_loaders.keys())

    args.dataset_dir = os.path.abspath(args.dataset_dir)
    args.output_dir = os.path.abspath(args.output_dir)

    try:
        model_paths = collect_model_paths(args)
    except ValueError as exc:
        parser.error(str(exc))

    # Load datasets
    print("Loading datasets...")
    all_datasets = {}
    for name, loader in selected_benchmark_loaders.items():
        data = loader(args.dataset_dir)
        all_datasets[name] = data
        print(f"  {name}: {len(data)} problems")
    reward_compute_score, reward_path = load_compute_score(args.reward_file)
    print(f"Loaded reward function from {reward_path}")

    # Check existing results
    existing_results = load_existing_results(args.output_dir)
    if not args.force and existing_results:
        print(f"\nFound existing results in {args.output_dir}")
        models_to_eval = []
        skipped = []
        for path in model_paths:
            if is_model_evaluated(path, existing_results, selected_benchmark_names):
                skipped.append(get_model_key(path))
            else:
                models_to_eval.append(path)
        if skipped:
            print(f"  Skipping models with requested benchmark results: {skipped}")
        model_paths = models_to_eval
        if not model_paths:
            print("\nAll requested benchmark results already exist. Use --force to re-evaluate.")
            return

    # Determine GPU assignment
    gpu_ids = [int(g) for g in args.gpus.split(",")] if args.gpus else list(range(len(model_paths)))

    all_results = []

    if args.parallel and len(model_paths) > 0:
        # ---- Parallel: each GPU runs full pipeline (inference + scoring) ----
        import multiprocessing as mp

        n_models = len(model_paths)
        n_gpus = len(gpu_ids)

        for batch_start in range(0, n_models, n_gpus):
            batch_end = min(batch_start + n_gpus, n_models)
            batch_paths = model_paths[batch_start:batch_end]

            print(f"\n{'=' * 70}")
            print(f"  BATCH [{batch_start+1}-{batch_end}] / {n_models}  "
                  f"({len(batch_paths)} models on {len(batch_paths)} GPUs)")
            print(f"{'=' * 70}")

            result_queue = mp.Queue()
            procs = []
            for i, model_path in enumerate(batch_paths):
                gpu_id = gpu_ids[(batch_start + i) % n_gpus]
                p = mp.Process(
                    target=_full_eval_worker,
                    args=(model_path, all_datasets, args, gpu_id, result_queue),
                )
                p.start()
                procs.append(p)

            # Collect results
            for _ in range(len(procs)):
                model_name, result_file, error = result_queue.get()
                if error:
                    print(f"\n[ERROR] Evaluation failed: {error[0]}")
                    print(error[1])
                else:
                    with open(result_file) as f:
                        data = json.load(f)
                    os.remove(result_file)

                    mn = data["model_name"]
                    summary = data["summary"]
                    avg_acc = data["avg_acc"]
                    details = data["details"]

                    all_results.append((mn, summary, avg_acc, details))
                    save_results(args.output_dir, [(mn, summary, avg_acc, details)])

            for p in procs:
                p.join()

    elif len(model_paths) > 0:
        # ---- Sequential: inference + scoring for each model ----
        for mi, model_path in enumerate(model_paths, 1):
            print(f"\n[Model {mi}/{len(model_paths)}]")

            # Inference (vLLM auto-released at end of run_inference)
            model_name, all_responses = run_inference(model_path, all_datasets, args)

            # Scoring (rule function loaded from reward_file)
            summary = {}
            all_details = {}

            for bench_name, bench_data in all_responses.items():
                dataset = all_datasets[bench_name]
                bench_summary, bench_details = score_benchmark_outputs(
                    bench_name,
                    dataset,
                    bench_data,
                    compute_score=reward_compute_score,
                    args=args,
                )
                summary[bench_name] = bench_summary
                all_details[bench_name] = bench_details

            avg_acc = build_overall_metrics(summary)

            all_results.append((model_name, summary, avg_acc, all_details))
            save_results(args.output_dir, [(model_name, summary, avg_acc, all_details)])

    # Final comparison
    final_results = load_existing_results(args.output_dir)
    if final_results.get("accuracy"):
        bench_names = selected_benchmark_names
        print(f"\n\n{'=' * 90}")
        print(f"COMPARISON (all evaluated models)")
        print(f"{'=' * 90}")

        header = f"  {'Model':<30}"
        for b in bench_names:
            header += f" {b:>12}"
        header += f" {'Overall':>10}"
        print(header)
        print(f"  {'-'*30}" + f" {'-'*12}" * len(bench_names) + f" {'-'*10}")

        for model_name, data in final_results["accuracy"].items():
            summary = data.get("benchmarks", {})
            avg_acc = data.get("overall", 0)
            row = f"  {model_name:<30}"
            for b in bench_names:
                s = summary.get(b, {})
                row += f" {format_metric(s.get('accuracy')):>12}"
            row += f" {format_metric(avg_acc):>10}"
            print(row)

        print(f"  {'-'*30}" + f" {'-'*12}" * len(bench_names) + f" {'-'*10}")


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Generate and score multiple math rollouts with vLLM."""

from __future__ import annotations

import argparse
import gc
import importlib.util
import json
import os
from pathlib import Path
from typing import Any, Callable


SYSTEM_PROMPT = "Please reason step by step, and put your final answer within \\boxed{}."
DEFAULT_REWARD_FILE = (
    Path(__file__).resolve().parents[2]
    / "recipe"
    / "leeps"
    / "reward_func"
    / "math_reward.py"
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate multiple math rollouts with vLLM and score them with math_reward.py."
    )
    parser.add_argument("--model_path", type=Path, required=True)
    parser.add_argument("--data_path", type=Path, required=True, help="Input JSONL containing user_input and answer/solution.")
    parser.add_argument("--output_dir", type=Path, required=True)
    parser.add_argument("--gpus", type=str, default="0,1,2,3,4,5,6,7")
    parser.add_argument("--tp_size", type=int, default=8, help="vLLM tensor-parallel size.")
    parser.add_argument("--n_rollouts", type=int, default=8)
    parser.add_argument(
        "--reward_file",
        type=Path,
        default=DEFAULT_REWARD_FILE,
        help="Python file exposing compute_score(solution_str, ground_truth, ...).",
    )
    return parser.parse_args()


def load_compute_score(reward_file: Path) -> tuple[Callable[..., Any], Path]:
    reward_path = reward_file.expanduser()
    if not reward_path.is_absolute():
        reward_path = Path.cwd() / reward_path
    reward_path = reward_path.resolve()
    if not reward_path.is_file():
        raise FileNotFoundError(f"Reward function file does not exist: {reward_path}")

    spec = importlib.util.spec_from_file_location("leeps_qa_reward_func", reward_path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Could not load reward function: {reward_path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    compute_score = getattr(module, "compute_score", None)
    if not callable(compute_score):
        raise RuntimeError(f"Reward file does not define compute_score: {reward_path}")
    return compute_score, reward_path


def load_jsonl(data_path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with data_path.open("r", encoding="utf-8") as handle:
        for line_no, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            item = json.loads(line)
            if "user_input" not in item:
                raise ValueError(f"{data_path}:{line_no} missing 'user_input'")
            rows.append(item)
    if not rows:
        raise ValueError(f"No rows found in {data_path}")
    return rows


def get_ground_truth(item: dict[str, Any]) -> str:
    answer = item.get("answer")
    if answer is not None and str(answer).strip():
        return str(answer)
    return str(item.get("solution", ""))


def score_rollout(compute_score: Callable[..., Any], rollout: str, ground_truth: str) -> float:
    result = compute_score(solution_str=rollout, ground_truth=ground_truth)
    if isinstance(result, dict):
        result = result.get("acc", result.get("score", 0.0))
    return float(result)


def build_messages(problem: str) -> list[dict[str, str]]:
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": problem},
    ]


def model_output_tag(model_path: Path) -> str:
    name = model_path.expanduser().name or "model"
    return name.replace("/", "_").replace("\\", "_")


def write_results(
    data: list[dict[str, Any]],
    outputs: list[Any],
    compute_score: Callable[..., Any],
    rollout_path: Path,
    scored_path: Path,
) -> tuple[int, int]:
    total_correct = 0
    total_responses = 0
    with rollout_path.open("w", encoding="utf-8") as rollout_handle, scored_path.open(
        "w", encoding="utf-8"
    ) as scored_handle:
        for idx, (item, output) in enumerate(zip(data, outputs)):
            rollouts = [response.text for response in output.outputs]
            rollout_lengths = [len(text) for text in rollouts]
            ground_truth = get_ground_truth(item)
            rollout_scores = [score_rollout(compute_score, text, ground_truth) for text in rollouts]
            correct_count = sum(score >= 1.0 for score in rollout_scores)
            accuracy = correct_count / len(rollout_scores) if rollout_scores else 0.0
            avg_rollout_length = (
                sum(rollout_lengths) / len(rollout_lengths) if rollout_lengths else 0.0
            )
            total_correct += correct_count
            total_responses += len(rollout_scores)

            common = {
                "task_id": item.get("task_id", f"task_{idx}"),
                "user_input": item["user_input"],
                "solution": ground_truth,
                "rollout_scores": rollout_scores,
                "correct_count": correct_count,
                "accuracy": accuracy,
                "rollout_lengths": rollout_lengths,
                "avg_rollout_length": avg_rollout_length,
            }
            rollout_handle.write(json.dumps({**common, "rollouts": rollouts}, ensure_ascii=False) + "\n")
            scored_handle.write(json.dumps(common, ensure_ascii=False) + "\n")
    return total_correct, total_responses


def main() -> None:
    args = parse_args()
    if args.tp_size <= 0:
        raise ValueError("--tp_size must be positive")
    if args.n_rollouts <= 0:
        raise ValueError("--n_rollouts must be positive")
    if args.gpus:
        os.environ["CUDA_VISIBLE_DEVICES"] = args.gpus

    data_path = args.data_path.expanduser().resolve()
    model_path = args.model_path.expanduser().resolve()
    output_dir = args.output_dir.expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    data = load_jsonl(data_path)
    compute_score, reward_path = load_compute_score(args.reward_file)

    # Import after CUDA_VISIBLE_DEVICES is configured so --help remains lightweight.
    from vllm import LLM, SamplingParams

    print(f"Loaded {len(data)} questions from {data_path}")
    print(f"Loaded reward function from {reward_path}")
    print(f"Initializing {model_path} on GPUs {args.gpus} with TP={args.tp_size}")
    llm = LLM(
        model=str(model_path),
        tensor_parallel_size=args.tp_size,
        dtype="auto",
        trust_remote_code=True,
        gpu_memory_utilization=0.90,
        max_num_seqs=256,
        enable_prefix_caching=True,
    )
    tokenizer = llm.get_tokenizer()
    prompts = [
        tokenizer.apply_chat_template(
            build_messages(str(item["user_input"])),
            tokenize=False,
            add_generation_prompt=True,
        )
        for item in data
    ]
    sampling_params = SamplingParams(
        n=args.n_rollouts,
        temperature=1.0,
        top_p=0.7,
        max_tokens=8192,
    )
    outputs = llm.generate(prompts, sampling_params)

    tag = model_output_tag(model_path)
    rollout_path = output_dir / f"rollouts_{tag}.jsonl"
    scored_path = output_dir / f"scored_data_{tag}.jsonl"
    total_correct, total_responses = write_results(
        data, outputs, compute_score, rollout_path, scored_path
    )
    overall_accuracy = total_correct / total_responses if total_responses else 0.0
    print(f"Rollouts saved to {rollout_path}")
    print(f"Scored data saved to {scored_path}")
    print(f"Overall rollout accuracy: {total_correct}/{total_responses} = {overall_accuracy:.4f}")

    del llm, tokenizer
    gc.collect()
    import torch

    if torch.cuda.is_available():
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()

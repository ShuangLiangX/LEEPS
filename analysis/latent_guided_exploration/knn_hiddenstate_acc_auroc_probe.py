#!/usr/bin/env python3
"""Evaluate prompt hidden-state layers for non-trivial rollout prediction.

The probe estimates each query prompt's success rate from similarity-weighted
nearest-neighbor rollout accuracies, converts it to ``1 - 2 * abs(p - 0.5)``,
and evaluates that score against the label ``0 < accuracy < 1``. Prompt
representations always use last-token pooling.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
from pathlib import Path
from typing import Any

import numpy as np


SYSTEM_PROMPT = "Please reason step by step, and put your final answer within \\boxed{}."
CHAT_TEMPLATE_PROMPT_FORMAT = "system_user_chat_template_v1"
POOLING = "last"


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)


def infer_dataset_name(path: Path) -> str:
    parts = path.parts
    if "dataset" in parts:
        idx = parts.index("dataset")
        if idx + 1 < len(parts):
            return parts[idx + 1]
    return path.parent.parent.name if path.parent.name == "eval_results" else path.stem


def text_hashes(texts: list[str]) -> np.ndarray:
    return np.array([hashlib.sha1(text.encode("utf-8")).hexdigest() for text in texts])


def load_embedding_tokenizer(model_name_or_path: str, trust_remote_code: bool) -> Any:
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(model_name_or_path, trust_remote_code=trust_remote_code)
    if tokenizer.pad_token is None and tokenizer.eos_token is not None:
        tokenizer.pad_token = tokenizer.eos_token
    return tokenizer


def resolve_chat_template(tokenizer: Any) -> str:
    template: Any = None
    get_chat_template = getattr(tokenizer, "get_chat_template", None)
    if callable(get_chat_template):
        try:
            template = get_chat_template()
        except (AttributeError, ValueError, TypeError):
            template = None
    if not template:
        template = getattr(tokenizer, "chat_template", None)
    if not isinstance(template, str) or not template.strip():
        raise ValueError("Embedding tokenizer does not define a usable chat template")
    return template


def format_embedding_texts(texts: list[str], tokenizer: Any) -> tuple[list[str], str]:
    template = resolve_chat_template(tokenizer)
    apply_chat_template = getattr(tokenizer, "apply_chat_template", None)
    if not callable(apply_chat_template):
        raise ValueError("Embedding tokenizer does not support apply_chat_template")

    rendered: list[str] = []
    for text in texts:
        messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": text},
        ]
        formatted = apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
        )
        if not isinstance(formatted, str):
            raise ValueError("tokenizer.apply_chat_template(..., tokenize=False) must return a string")
        rendered.append(formatted)
    template_hash = hashlib.sha1(template.encode("utf-8")).hexdigest()
    return rendered, template_hash


def parse_layer_indices(value: str | None) -> list[int] | None:
    if value is None or not value.strip():
        return None
    indices = []
    for part in value.split(","):
        part = part.strip()
        if part:
            indices.append(int(part))
    return indices


def load_scored_rows(
    scored_files: list[Path],
    text_key: str,
    accuracy_key: str,
) -> tuple[list[dict[str, Any]], list[str], list[str]]:
    rows: list[dict[str, Any]] = []
    texts: list[str] = []
    row_ids: list[str] = []

    for scored_path in scored_files:
        dataset = infer_dataset_name(scored_path)
        with scored_path.open("r", encoding="utf-8") as handle:
            for line_no, line in enumerate(handle, start=1):
                if not line.strip():
                    continue
                obj = json.loads(line)
                if text_key not in obj:
                    raise ValueError(f"{scored_path}:{line_no} missing text key {text_key!r}")
                if accuracy_key not in obj:
                    raise ValueError(f"{scored_path}:{line_no} missing accuracy key {accuracy_key!r}")

                text = str(obj[text_key])
                task_id = str(obj.get("task_id", obj.get("id", f"{dataset}_{len(rows):06d}")))
                rows.append(
                    {
                        "dataset": dataset,
                        "source_file": str(scored_path),
                        "source_line": line_no,
                        "task_id": task_id,
                        "accuracy": float(obj[accuracy_key]),
                        "correct_count": obj.get("correct_count"),
                        "avg_rollout_length": obj.get("avg_rollout_length"),
                        "raw_text_hash": hashlib.sha1(text.encode("utf-8")).hexdigest(),
                        "text_hash": hashlib.sha1(text.encode("utf-8")).hexdigest(),
                    }
                )
                texts.append(text)
                row_ids.append(f"{dataset}:{task_id}:{line_no}")

    if not rows:
        raise ValueError("No rows loaded from scored files")
    return rows, texts, row_ids


def resolve_device(device_arg: str) -> Any:
    import torch

    if device_arg != "auto":
        return torch.device(device_arg)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def resolve_dtype(dtype_arg: str, device: Any) -> Any:
    import torch

    if dtype_arg == "auto":
        return torch.float16 if device.type == "cuda" else None
    return {
        "float32": torch.float32,
        "float16": torch.float16,
        "bfloat16": torch.bfloat16,
    }[dtype_arg]


def last_token_pool(last_hidden_state: Any, attention_mask: Any) -> Any:
    import torch

    lengths = attention_mask.sum(dim=1).clamp(min=1) - 1
    batch_idx = torch.arange(last_hidden_state.shape[0], device=last_hidden_state.device)
    return last_hidden_state[batch_idx, lengths]


def compute_embeddings(
    texts: list[str],
    model_name_or_path: str,
    batch_size: int,
    max_length: int,
    device_arg: str,
    dtype_arg: str,
    trust_remote_code: bool,
    tokenizer: Any | None = None,
) -> np.ndarray:
    import torch
    from transformers import AutoModel

    device = resolve_device(device_arg)
    dtype = resolve_dtype(dtype_arg, device)
    print(f"[embed] model={model_name_or_path}, device={device}, dtype={dtype}")

    if tokenizer is None:
        tokenizer = load_embedding_tokenizer(model_name_or_path, trust_remote_code)

    model_kwargs: dict[str, Any] = {"trust_remote_code": trust_remote_code}
    if dtype is not None:
        model_kwargs["torch_dtype"] = dtype
    model = AutoModel.from_pretrained(model_name_or_path, **model_kwargs)
    model.to(device)
    model.eval()

    outputs: list[np.ndarray] = []
    for start in range(0, len(texts), batch_size):
        batch_texts = texts[start : start + batch_size]
        encoded = tokenizer(
            batch_texts,
            padding=True,
            truncation=True,
            max_length=max_length,
            return_tensors="pt",
        )
        encoded = {key: value.to(device) for key, value in encoded.items()}
        with torch.no_grad():
            out = model(**encoded)
            pooled = last_token_pool(out.last_hidden_state, encoded["attention_mask"])
        outputs.append(pooled.float().cpu().numpy())
        print(f"[embed] {min(start + batch_size, len(texts))}/{len(texts)}", flush=True)

    embeddings = np.concatenate(outputs, axis=0).astype(np.float32)
    del pooled, out, encoded, model
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return embeddings


def compute_all_layer_embeddings(
    texts: list[str],
    model_name_or_path: str,
    batch_size: int,
    max_length: int,
    device_arg: str,
    dtype_arg: str,
    trust_remote_code: bool,
    requested_layer_indices: list[int] | None,
    tokenizer: Any | None = None,
) -> tuple[np.ndarray, list[int]]:
    import torch
    from transformers import AutoModel

    device = resolve_device(device_arg)
    dtype = resolve_dtype(dtype_arg, device)
    print(f"[embed] model={model_name_or_path}, device={device}, dtype={dtype}, all_layers=True")

    if tokenizer is None:
        tokenizer = load_embedding_tokenizer(model_name_or_path, trust_remote_code)

    model_kwargs: dict[str, Any] = {"trust_remote_code": trust_remote_code}
    if dtype is not None:
        model_kwargs["torch_dtype"] = dtype
    model = AutoModel.from_pretrained(model_name_or_path, **model_kwargs)
    model.to(device)
    model.eval()

    layer_outputs: list[list[np.ndarray]] | None = None
    layer_indices: list[int] | None = None
    for start in range(0, len(texts), batch_size):
        batch_texts = texts[start : start + batch_size]
        encoded = tokenizer(
            batch_texts,
            padding=True,
            truncation=True,
            max_length=max_length,
            return_tensors="pt",
        )
        encoded = {key: value.to(device) for key, value in encoded.items()}
        with torch.no_grad():
            out = model(**encoded, output_hidden_states=True)
            hidden_states = out.hidden_states
            if hidden_states is None:
                raise RuntimeError("Model output did not include hidden_states")
            if layer_indices is None:
                num_layers = len(hidden_states)
                layer_indices = requested_layer_indices if requested_layer_indices is not None else list(range(num_layers))
                layer_indices = [idx if idx >= 0 else num_layers + idx for idx in layer_indices]
                invalid = [idx for idx in layer_indices if idx < 0 or idx >= num_layers]
                if invalid:
                    raise ValueError(f"Invalid layer indices {invalid}; model returned {num_layers} hidden-state layers")
                layer_outputs = [[] for _ in layer_indices]

            assert layer_outputs is not None
            assert layer_indices is not None
            for out_idx, layer_idx in enumerate(layer_indices):
                pooled = last_token_pool(hidden_states[layer_idx], encoded["attention_mask"])
                layer_outputs[out_idx].append(pooled.float().cpu().numpy())
        print(f"[embed] {min(start + batch_size, len(texts))}/{len(texts)}", flush=True)

    if layer_outputs is None or layer_indices is None:
        raise ValueError("No texts were embedded")
    embeddings = np.stack([np.concatenate(chunks, axis=0) for chunks in layer_outputs], axis=0)
    embeddings = embeddings.astype(np.float32)
    del pooled, hidden_states, out, encoded, model
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return embeddings, layer_indices


def load_or_compute_embeddings(
    args: argparse.Namespace,
    source_texts: list[str],
    embedding_texts: list[str],
    row_ids: list[str],
    tokenizer: Any,
    chat_template_hash: str,
) -> np.ndarray:
    if args.embeddings_npy is not None:
        embeddings = np.load(args.embeddings_npy)
        if embeddings.shape[0] != len(source_texts):
            raise ValueError(f"Embedding rows {embeddings.shape[0]} != scored rows {len(source_texts)}")
        return embeddings.astype(np.float32)

    cache_path = (
        Path(args.embedding_cache)
        if args.embedding_cache
        else Path(args.output_dir) / "hiddenstate_embeddings_last.npz"
    )
    source_hashes = text_hashes(source_texts)
    current_hashes = text_hashes(embedding_texts)
    if cache_path.exists() and not args.force_recompute_embeddings:
        with np.load(cache_path, allow_pickle=False) as payload:
            required = {
                "embeddings",
                "row_ids",
                "source_text_hashes",
                "text_hashes",
                "pooling",
                "prompt_format",
                "chat_template_hash",
            }
            if required.issubset(payload.files):
                metadata_matches = (
                    np.array_equal(payload["row_ids"].astype(str), np.asarray(row_ids).astype(str))
                    and np.array_equal(payload["source_text_hashes"].astype(str), source_hashes.astype(str))
                    and np.array_equal(payload["text_hashes"].astype(str), current_hashes.astype(str))
                    and str(payload["pooling"]) == POOLING
                    and str(payload["prompt_format"]) == CHAT_TEMPLATE_PROMPT_FORMAT
                    and str(payload["chat_template_hash"]) == chat_template_hash
                )
                if metadata_matches:
                    embeddings = payload["embeddings"].astype(np.float32)
                    if embeddings.shape[0] == len(source_texts):
                        print(f"[embed] loaded cached embeddings from {cache_path}")
                        return embeddings
        print("[embed] cache exists but does not match current scored rows; recomputing")

    embeddings = compute_embeddings(
        texts=embedding_texts,
        model_name_or_path=args.embedding_model,
        batch_size=args.batch_size,
        max_length=args.max_length,
        device_arg=args.device,
        dtype_arg=args.dtype,
        trust_remote_code=args.trust_remote_code,
        tokenizer=tokenizer,
    )

    cache_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        cache_path,
        embeddings=embeddings,
        row_ids=np.array(row_ids),
        source_text_hashes=source_hashes,
        text_hashes=current_hashes,
        pooling=np.array(POOLING),
        prompt_format=np.array(CHAT_TEMPLATE_PROMPT_FORMAT),
        chat_template_hash=np.array(chat_template_hash),
    )
    print(f"[embed] saved embeddings to {cache_path}")
    return embeddings


def load_or_compute_all_layer_embeddings(
    args: argparse.Namespace,
    source_texts: list[str],
    embedding_texts: list[str],
    row_ids: list[str],
    tokenizer: Any,
    chat_template_hash: str,
) -> tuple[np.ndarray, list[int]]:
    requested_layer_indices = parse_layer_indices(args.layer_indices)
    if args.embeddings_npy is not None:
        embeddings = np.load(args.embeddings_npy)
        if embeddings.ndim != 3:
            raise ValueError("--all_layers with --embeddings_npy expects a [L, N, D] array")
        if embeddings.shape[1] != len(source_texts):
            raise ValueError(f"Embedding rows {embeddings.shape[1]} != scored rows {len(source_texts)}")
        if requested_layer_indices is None:
            layer_indices = list(range(embeddings.shape[0]))
        elif len(requested_layer_indices) == embeddings.shape[0]:
            layer_indices = requested_layer_indices
        else:
            raise ValueError("--layer_indices length must match first dimension of --embeddings_npy")
        return embeddings.astype(np.float32), layer_indices

    cache_path = (
        Path(args.embedding_cache)
        if args.embedding_cache
        else Path(args.output_dir) / "all_layer_hiddenstate_embeddings_last.npz"
    )
    source_hashes = text_hashes(source_texts)
    current_hashes = text_hashes(embedding_texts)
    if cache_path.exists() and not args.force_recompute_embeddings:
        with np.load(cache_path, allow_pickle=False) as payload:
            required = {
                "embeddings",
                "layer_indices",
                "row_ids",
                "source_text_hashes",
                "text_hashes",
                "pooling",
                "prompt_format",
                "chat_template_hash",
            }
            if required.issubset(payload.files):
                cached_layer_indices = [int(value) for value in payload["layer_indices"].tolist()]
                layer_match = requested_layer_indices is None or cached_layer_indices == requested_layer_indices
                metadata_matches = (
                    np.array_equal(payload["row_ids"].astype(str), np.asarray(row_ids).astype(str))
                    and np.array_equal(payload["source_text_hashes"].astype(str), source_hashes.astype(str))
                    and np.array_equal(payload["text_hashes"].astype(str), current_hashes.astype(str))
                    and str(payload["pooling"]) == POOLING
                    and str(payload["prompt_format"]) == CHAT_TEMPLATE_PROMPT_FORMAT
                    and str(payload["chat_template_hash"]) == chat_template_hash
                    and layer_match
                )
                if metadata_matches:
                    embeddings = payload["embeddings"].astype(np.float32)
                    if embeddings.ndim == 3 and embeddings.shape[1] == len(source_texts):
                        print(f"[embed] loaded cached all-layer embeddings from {cache_path}")
                        return embeddings, cached_layer_indices
        print("[embed] all-layer cache exists but does not match current config; recomputing")

    embeddings, layer_indices = compute_all_layer_embeddings(
        texts=embedding_texts,
        model_name_or_path=args.embedding_model,
        batch_size=args.batch_size,
        max_length=args.max_length,
        device_arg=args.device,
        dtype_arg=args.dtype,
        trust_remote_code=args.trust_remote_code,
        requested_layer_indices=requested_layer_indices,
        tokenizer=tokenizer,
    )

    cache_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        cache_path,
        embeddings=embeddings,
        layer_indices=np.array(layer_indices, dtype=np.int64),
        row_ids=np.array(row_ids),
        source_text_hashes=source_hashes,
        text_hashes=current_hashes,
        pooling=np.array(POOLING),
        prompt_format=np.array(CHAT_TEMPLATE_PROMPT_FORMAT),
        chat_template_hash=np.array(chat_template_hash),
    )
    print(f"[embed] saved all-layer embeddings to {cache_path}")
    return embeddings, layer_indices


def is_zero_variance_accuracy(accuracy: float, tol: float) -> bool:
    return accuracy <= tol or accuracy >= 1.0 - tol


def is_nontrivial_accuracy(accuracy: float, tol: float) -> bool:
    return not is_zero_variance_accuracy(accuracy, tol)


def nontrivial_probability(p: Any, num_rollouts: int) -> Any:
    """Return triangular uncertainty; num_rollouts is retained for API compatibility."""
    if int(num_rollouts) <= 0:
        raise ValueError("num_rollouts must be positive")
    values = np.clip(np.asarray(p, dtype=np.float64), 0.0, 1.0)
    scores = 1.0 - np.abs(values - 0.5) * 2.0
    scores = np.clip(scores, 0.0, 1.0)
    if np.isscalar(p):
        return float(scores)
    return scores

def stratified_train_test_split(accuracies: np.ndarray, test_ratio: float, seed: int) -> tuple[np.ndarray, np.ndarray]:
    if not 0.0 < test_ratio < 1.0:
        raise ValueError("--test_ratio must be between 0 and 1")

    rng = np.random.RandomState(seed)
    train_blocks: list[np.ndarray] = []
    test_blocks: list[np.ndarray] = []
    rounded = np.round(accuracies.astype(np.float64), 12)

    for value in np.unique(rounded):
        idx = np.where(rounded == value)[0]
        rng.shuffle(idx)
        if len(idx) < 2:
            train_blocks.append(idx)
            continue
        n_test = max(1, int(round(len(idx) * test_ratio)))
        if n_test >= len(idx):
            n_test = len(idx) - 1
        test_blocks.append(idx[:n_test])
        train_blocks.append(idx[n_test:])

    train_idx = np.concatenate(train_blocks) if train_blocks else np.array([], dtype=np.int64)
    test_idx = np.concatenate(test_blocks) if test_blocks else np.array([], dtype=np.int64)
    if len(train_idx) == 0 or len(test_idx) == 0:
        raise ValueError("Train/test split is empty; provide more scored rows or adjust --test_ratio")
    rng.shuffle(train_idx)
    rng.shuffle(test_idx)
    return train_idx.astype(np.int64), test_idx.astype(np.int64)


def l2_normalize(values: np.ndarray) -> np.ndarray:
    values = values.astype(np.float32, copy=False)
    norm = np.linalg.norm(values, axis=1, keepdims=True)
    return values / np.maximum(norm, 1e-12)


def binary_auc(labels: list[int] | np.ndarray, scores: list[float] | np.ndarray) -> float | None:
    y = np.asarray(labels, dtype=np.int64)
    s = np.asarray(scores, dtype=np.float64)
    n_pos = int((y == 1).sum())
    n_neg = int((y == 0).sum())
    if n_pos == 0 or n_neg == 0:
        return None

    order = np.argsort(s, kind="mergesort")
    sorted_scores = s[order]
    ranks = np.empty(len(s), dtype=np.float64)
    start = 0
    while start < len(s):
        end = start + 1
        while end < len(s) and sorted_scores[end] == sorted_scores[start]:
            end += 1
        avg_rank = (start + 1 + end) / 2.0
        ranks[order[start:end]] = avg_rank
        start = end

    pos_rank_sum = float(ranks[y == 1].sum())
    return float((pos_rank_sum - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg))


def neighbor_weights(nn_sims: np.ndarray) -> np.ndarray:
    weights = np.maximum(nn_sims, 0.0).astype(np.float32, copy=False)
    weight_sums = weights.sum(axis=1, keepdims=True)
    uniform = np.full_like(weights, 1.0 / weights.shape[1])
    return np.where(weight_sums > 1e-12, weights / np.maximum(weight_sums, 1e-12), uniform)


def compute_knn_statistics_numpy(
    rows: list[dict[str, Any]],
    embeddings: np.ndarray,
    train_idx: np.ndarray,
    test_idx: np.ndarray,
    k: int,
    zero_variance_tol: float,
) -> dict[str, Any]:
    if k <= 0:
        raise ValueError("--k must be positive")
    if len(train_idx) == 0 or len(test_idx) == 0:
        raise ValueError("train_idx and test_idx must be non-empty")

    x = l2_normalize(embeddings)
    x_train = x[train_idx]
    x_test = x[test_idx]
    train_acc = np.asarray([rows[int(idx)]["accuracy"] for idx in train_idx], dtype=np.float32)
    train_zero = np.asarray(
        [is_zero_variance_accuracy(float(acc), zero_variance_tol) for acc in train_acc],
        dtype=np.float32,
    )

    kk = min(int(k), len(train_idx))
    similarities = x_test @ x_train.T
    neighbor_local = np.argpartition(-similarities, kth=kk - 1, axis=1)[:, :kk]
    neighbor_sims = np.take_along_axis(similarities, neighbor_local, axis=1)
    weights = neighbor_weights(neighbor_sims)
    neighbor_acc = train_acc[neighbor_local]
    neighbor_zero = train_zero[neighbor_local]
    return {
        "k_effective": int(kk),
        "expected_acc_score": (weights * neighbor_acc).sum(axis=1),
        "zero_variance_score": (weights * neighbor_zero).sum(axis=1),
        "neighbor_acc_mean": neighbor_acc.mean(axis=1),
        "neighbor_zero_variance_ratio": neighbor_zero.mean(axis=1),
        "mean_similarity": neighbor_sims.mean(axis=1),
        "max_similarity": neighbor_sims.max(axis=1),
    }


def compute_knn_statistics_torch(
    rows: list[dict[str, Any]],
    embeddings: np.ndarray,
    train_idx: np.ndarray,
    test_idx: np.ndarray,
    k: int,
    zero_variance_tol: float,
    device: Any,
    query_chunk_size: int,
) -> dict[str, Any]:
    import torch
    import torch.nn.functional as F

    if k <= 0:
        raise ValueError("--k must be positive")
    if query_chunk_size <= 0:
        raise ValueError("query_chunk_size must be positive")
    if len(train_idx) == 0 or len(test_idx) == 0:
        raise ValueError("train_idx and test_idx must be non-empty")

    device = device if isinstance(device, torch.device) else torch.device(str(device))
    kk = min(int(k), len(train_idx))
    train_acc_np = np.asarray([rows[int(idx)]["accuracy"] for idx in train_idx], dtype=np.float32)
    train_zero_np = np.asarray(
        [is_zero_variance_accuracy(float(acc), zero_variance_tol) for acc in train_acc_np],
        dtype=np.float32,
    )
    outputs = {
        "expected_acc_score": np.empty(len(test_idx), dtype=np.float32),
        "zero_variance_score": np.empty(len(test_idx), dtype=np.float32),
        "neighbor_acc_mean": np.empty(len(test_idx), dtype=np.float32),
        "neighbor_zero_variance_ratio": np.empty(len(test_idx), dtype=np.float32),
        "mean_similarity": np.empty(len(test_idx), dtype=np.float32),
        "max_similarity": np.empty(len(test_idx), dtype=np.float32),
    }

    try:
        with torch.inference_mode():
            train_values = np.ascontiguousarray(embeddings[train_idx], dtype=np.float32)
            x_train = torch.from_numpy(train_values).to(device)
            x_train = F.normalize(x_train, p=2, dim=1, eps=1e-12)
            train_acc = torch.from_numpy(train_acc_np).to(device)
            train_zero = torch.from_numpy(train_zero_np).to(device)
            del train_values

            for start in range(0, len(test_idx), query_chunk_size):
                end = min(start + query_chunk_size, len(test_idx))
                test_values = np.ascontiguousarray(embeddings[test_idx[start:end]], dtype=np.float32)
                x_test = torch.from_numpy(test_values).to(device)
                x_test = F.normalize(x_test, p=2, dim=1, eps=1e-12)
                similarities = x_test @ x_train.T
                neighbor_sims, neighbor_local = torch.topk(
                    similarities,
                    k=kk,
                    dim=1,
                    largest=True,
                    sorted=False,
                )
                positive_weights = torch.clamp_min(neighbor_sims, 0.0)
                weight_sums = positive_weights.sum(dim=1, keepdim=True)
                uniform = torch.full_like(positive_weights, 1.0 / float(kk))
                weights = torch.where(
                    weight_sums > 1e-12,
                    positive_weights / weight_sums.clamp_min(1e-12),
                    uniform,
                )
                neighbor_acc = train_acc[neighbor_local]
                neighbor_zero = train_zero[neighbor_local]
                chunk_values = {
                    "expected_acc_score": (weights * neighbor_acc).sum(dim=1),
                    "zero_variance_score": (weights * neighbor_zero).sum(dim=1),
                    "neighbor_acc_mean": neighbor_acc.mean(dim=1),
                    "neighbor_zero_variance_ratio": neighbor_zero.mean(dim=1),
                    "mean_similarity": neighbor_sims.mean(dim=1),
                    "max_similarity": neighbor_sims.max(dim=1).values,
                }
                for key, value in chunk_values.items():
                    outputs[key][start:end] = value.float().cpu().numpy()
                del test_values, x_test, similarities, neighbor_sims, neighbor_local
    except RuntimeError as exc:
        if device.type == "cuda" and "out of memory" in str(exc).lower():
            torch.cuda.empty_cache()
            raise RuntimeError(
                "CUDA out of memory during KNN evaluation; reduce --knn_query_chunk_size"
            ) from exc
        raise

    return {"k_effective": int(kk), **outputs}


def coerce_knn_device(device_arg: Any) -> Any:
    import torch

    if isinstance(device_arg, torch.device):
        return device_arg
    return resolve_device(str(device_arg))


def rank_test_samples(
    rows: list[dict[str, Any]],
    embeddings: np.ndarray,
    train_idx: np.ndarray,
    test_idx: np.ndarray,
    k: int,
    zero_variance_tol: float,
    num_rollouts: int,
    device_arg: Any = "cpu",
    query_chunk_size: int = 512,
) -> list[dict[str, Any]]:
    if k <= 0:
        raise ValueError("--k must be positive")
    if num_rollouts <= 0:
        raise ValueError("--num_rollouts must be positive")

    device = coerce_knn_device(device_arg)
    if device.type == "cpu":
        statistics = compute_knn_statistics_numpy(
            rows=rows,
            embeddings=embeddings,
            train_idx=train_idx,
            test_idx=test_idx,
            k=k,
            zero_variance_tol=zero_variance_tol,
        )
    else:
        statistics = compute_knn_statistics_torch(
            rows=rows,
            embeddings=embeddings,
            train_idx=train_idx,
            test_idx=test_idx,
            k=k,
            zero_variance_tol=zero_variance_tol,
            device=device,
            query_chunk_size=query_chunk_size,
        )

    ranked: list[dict[str, Any]] = []
    for row_pos, source_idx in enumerate(test_idx):
        row = dict(rows[int(source_idx)])
        row["is_zero_variance"] = is_zero_variance_accuracy(float(row["accuracy"]), zero_variance_tol)
        row["is_nontrivial"] = is_nontrivial_accuracy(float(row["accuracy"]), zero_variance_tol)
        expected_acc_score = float(statistics["expected_acc_score"][row_pos])
        row["expected_acc_score"] = expected_acc_score
        row["nontrivial_score"] = float(nontrivial_probability(expected_acc_score, num_rollouts))
        row["zero_variance_score"] = float(statistics["zero_variance_score"][row_pos])
        row["neighbor_acc_mean"] = float(statistics["neighbor_acc_mean"][row_pos])
        row["neighbor_zero_variance_ratio"] = float(statistics["neighbor_zero_variance_ratio"][row_pos])
        row["neighbor_nontrivial_ratio"] = float(1.0 - row["neighbor_zero_variance_ratio"])
        row["mean_similarity"] = float(statistics["mean_similarity"][row_pos])
        row["max_similarity"] = float(statistics["max_similarity"][row_pos])
        row["k_effective"] = int(statistics["k_effective"])
        ranked.append(row)

    ranked.sort(
        key=lambda item: (
            -float(item["nontrivial_score"]),
            -float(item["mean_similarity"]),
            str(item["task_id"]),
        )
    )
    for rank, row in enumerate(ranked, start=1):
        row["rank"] = rank
    return ranked


def evaluate_embeddings(
    rows: list[dict[str, Any]],
    embeddings: np.ndarray,
    train_idx: np.ndarray,
    test_idx: np.ndarray,
    k: int,
    zero_variance_tol: float,
    num_rollouts: int,
    device_arg: Any = "cpu",
    query_chunk_size: int = 512,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    ranked = rank_test_samples(
        rows=rows,
        embeddings=embeddings,
        train_idx=train_idx,
        test_idx=test_idx,
        k=k,
        zero_variance_tol=zero_variance_tol,
        num_rollouts=num_rollouts,
        device_arg=device_arg,
        query_chunk_size=query_chunk_size,
    )
    nontrivial_labels = [1 if row["is_nontrivial"] else 0 for row in ranked]
    zero_labels = [1 if row["is_zero_variance"] else 0 for row in ranked]
    nontrivial_scores = [float(row["nontrivial_score"]) for row in ranked]
    zero_scores = [float(row["zero_variance_score"]) for row in ranked]
    expected_acc_scores = [float(row["expected_acc_score"]) for row in ranked]
    metrics = {
        "test_auroc_nontrivial": binary_auc(nontrivial_labels, nontrivial_scores),
        "test_auroc_zero_variance": binary_auc(zero_labels, zero_scores),
        "nontrivial_score_min": float(min(nontrivial_scores)) if nontrivial_scores else math.nan,
        "nontrivial_score_max": float(max(nontrivial_scores)) if nontrivial_scores else math.nan,
        "zero_variance_score_min": float(min(zero_scores)) if zero_scores else math.nan,
        "zero_variance_score_max": float(max(zero_scores)) if zero_scores else math.nan,
        "expected_acc_score_min": float(min(expected_acc_scores)) if expected_acc_scores else math.nan,
        "expected_acc_score_max": float(max(expected_acc_scores)) if expected_acc_scores else math.nan,
    }
    return ranked, metrics


def evaluate_embedding_layers(
    rows: list[dict[str, Any]],
    layer_embeddings: np.ndarray,
    layer_indices: list[int],
    train_idx: np.ndarray,
    test_idx: np.ndarray,
    k: int,
    zero_variance_tol: float,
    num_rollouts: int,
    device_arg: Any = "cpu",
    query_chunk_size: int = 512,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    if layer_embeddings.ndim != 3:
        raise ValueError("layer_embeddings must have shape [L, N, D]")
    if layer_embeddings.shape[0] != len(layer_indices):
        raise ValueError("layer_indices length must match layer_embeddings first dimension")

    metrics_rows: list[dict[str, Any]] = []
    best: dict[str, Any] | None = None
    device = coerce_knn_device(device_arg)
    for layer_pos, layer_index in enumerate(layer_indices):
        print(
            f"[knn] layer={layer_index} ({layer_pos + 1}/{len(layer_indices)}), "
            f"device={device}, query_chunk_size={query_chunk_size}",
            flush=True,
        )
        ranked, metrics = evaluate_embeddings(
            rows=rows,
            embeddings=layer_embeddings[layer_pos],
            train_idx=train_idx,
            test_idx=test_idx,
            k=k,
            zero_variance_tol=zero_variance_tol,
            num_rollouts=num_rollouts,
            device_arg=device,
            query_chunk_size=query_chunk_size,
        )
        layer_metrics = {
            "layer_index": int(layer_index),
            "num_train": int(len(train_idx)),
            "num_test": int(len(test_idx)),
            **metrics,
        }
        metrics_rows.append(layer_metrics)
        score = metrics["test_auroc_nontrivial"]
        best_score = None if best is None else best["metrics"]["test_auroc_nontrivial"]
        if score is not None and (best is None or best_score is None or score > best_score):
            best = {"metrics": layer_metrics, "ranked": ranked}

    if best is None:
        best = {"metrics": metrics_rows[0], "ranked": []}
    return metrics_rows, best


def print_layer_auroc_table(layer_metrics: list[dict[str, Any]]) -> None:
    print("\n[layer-auroc]")
    print("layer  nontriv_auroc  nontriv_min  nontriv_max")
    for row in layer_metrics:
        nontriv_auroc = row["test_auroc_nontrivial"]
        nontriv_text = "NA" if nontriv_auroc is None else f"{nontriv_auroc:.6f}"
        print(
            f"{row['layer_index']:<6d} "
            f"{nontriv_text:<14s} "
            f"{row['nontrivial_score_min']:.6f}     "
            f"{row['nontrivial_score_max']:.6f}"
        )


def save_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, ensure_ascii=False, indent=2)


def save_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def to_jsonable(value: Any) -> Any:
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, np.floating):
        return float(value)
    if isinstance(value, list):
        return [to_jsonable(item) for item in value]
    if isinstance(value, tuple):
        return [to_jsonable(item) for item in value]
    if isinstance(value, dict):
        return {str(key): to_jsonable(item) for key, item in value.items()}
    return value


RUN_EXAMPLES = """\
All-layer example:
  python analysis/latent_guided_exploration/knn_hiddenstate_acc_auroc_probe.py \\
    --scored_files outputs/latent_guided_exploration/scored_data_MODEL.jsonl \\
    --embedding_model /path/to/model \\
    --output_dir outputs/latent_guided_exploration/auroc \\
    --all_layers \\
    --k 64

Main outputs:
  summary.json
  ranked_test_samples.jsonl
  layer_metrics.jsonl  (only with --all_layers)
"""


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Hidden-state KNN probe for nontrivial rollout AUROC.",
        epilog=RUN_EXAMPLES,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--scored_files", type=Path, nargs="+", required=True)
    parser.add_argument("--output_dir", type=Path, default=Path("outputs/knn_hiddenstate_acc_auroc_probe"))
    parser.add_argument("--text_key", type=str, default="user_input")
    parser.add_argument("--accuracy_key", type=str, default="accuracy")
    parser.add_argument("--zero_variance_tol", type=float, default=1e-12)
    parser.add_argument(
        "--num_rollouts",
        type=int,
        default=8,
        help="Retained for backward-compatible output; the triangular uncertainty score is independent of n.",
    )

    parser.add_argument("--embedding_model", type=str, default="Qwen/Qwen2.5-Math-1.5B-Instruct")
    parser.add_argument("--embeddings_npy", type=Path, default=None, help="Optional precomputed [N, D] or [L, N, D] .npy embeddings.")
    parser.add_argument("--embedding_cache", type=Path, default=None, help="Optional .npz cache path.")
    parser.add_argument("--force_recompute_embeddings", action="store_true")
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--max_length", type=int, default=1024)
    parser.add_argument("--all_layers", action="store_true")
    parser.add_argument("--layer_indices", type=str, default=None, help="Comma-separated hidden-state layer indices.")
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--dtype", type=str, default="auto", choices=["auto", "float32", "float16", "bfloat16"])
    parser.add_argument("--trust_remote_code", action="store_true")

    parser.add_argument("--k", type=int, default=64)
    parser.add_argument(
        "--knn_query_chunk_size",
        type=int,
        default=512,
        help="Number of test embeddings per GPU KNN chunk; reduce this if CUDA runs out of memory.",
    )
    parser.add_argument("--test_ratio", type=float, default=0.25)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    args.pooling = POOLING
    if args.knn_query_chunk_size <= 0:
        raise ValueError("--knn_query_chunk_size must be positive")
    set_seed(args.seed)
    args.output_dir.mkdir(parents=True, exist_ok=True)

    rows, source_texts, row_ids = load_scored_rows(
        args.scored_files,
        args.text_key,
        args.accuracy_key,
    )
    tokenizer = load_embedding_tokenizer(args.embedding_model, args.trust_remote_code)
    embedding_texts, chat_template_hash = format_embedding_texts(source_texts, tokenizer)
    print(
        f"[prompt] format={CHAT_TEMPLATE_PROMPT_FORMAT}, "
        f"chat_template_hash={chat_template_hash}, rows={len(embedding_texts)}"
    )
    accuracies = np.array([row["accuracy"] for row in rows], dtype=np.float32)
    zero_labels_all = np.array(
        [is_zero_variance_accuracy(float(acc), args.zero_variance_tol) for acc in accuracies],
        dtype=bool,
    )
    nontrivial_labels_all = ~zero_labels_all
    print(
        "[data] "
        f"rows={len(rows)}, zero_variance={int(zero_labels_all.sum())}/{len(rows)} "
        f"({float(zero_labels_all.mean()):.4f}), "
        f"nontrivial={int(nontrivial_labels_all.sum())}/{len(rows)} "
        f"({float(nontrivial_labels_all.mean()):.4f})"
    )

    train_idx, test_idx = stratified_train_test_split(accuracies, args.test_ratio, args.seed)
    print(f"[split] train={len(train_idx)}, test={len(test_idx)}")
    knn_device = resolve_device(args.device)
    print(f"[knn] evaluation_device={knn_device}, query_chunk_size={args.knn_query_chunk_size}")

    train_zero = zero_labels_all[train_idx]
    test_zero = zero_labels_all[test_idx]
    train_nontrivial = nontrivial_labels_all[train_idx]
    test_nontrivial = nontrivial_labels_all[test_idx]
    common_summary = {
        "args": to_jsonable(vars(args)),
        "num_rows": int(len(rows)),
        "num_train": int(len(train_idx)),
        "num_test": int(len(test_idx)),
        "k_requested": int(args.k),
        "k_effective": int(min(args.k, len(train_idx))),
        "num_rollouts": int(args.num_rollouts),
        "prompt_format": CHAT_TEMPLATE_PROMPT_FORMAT,
        "chat_template_hash": chat_template_hash,
        "knn_device": str(knn_device),
        "knn_query_chunk_size": int(args.knn_query_chunk_size),
        "train_zero_variance_count": int(train_zero.sum()),
        "train_zero_variance_base_rate": float(train_zero.mean()),
        "test_zero_variance_count": int(test_zero.sum()),
        "test_zero_variance_base_rate": float(test_zero.mean()),
        "train_nontrivial_count": int(train_nontrivial.sum()),
        "train_nontrivial_base_rate": float(train_nontrivial.mean()),
        "test_nontrivial_count": int(test_nontrivial.sum()),
        "test_nontrivial_base_rate": float(test_nontrivial.mean()),
    }

    ranked_path = args.output_dir / "ranked_test_samples.jsonl"
    if args.all_layers:
        layer_embeddings, layer_indices = load_or_compute_all_layer_embeddings(
            args,
            source_texts=source_texts,
            embedding_texts=embedding_texts,
            row_ids=row_ids,
            tokenizer=tokenizer,
            chat_template_hash=chat_template_hash,
        )
        layer_metrics, best = evaluate_embedding_layers(
            rows=rows,
            layer_embeddings=layer_embeddings,
            layer_indices=layer_indices,
            train_idx=train_idx,
            test_idx=test_idx,
            k=args.k,
            zero_variance_tol=args.zero_variance_tol,
            num_rollouts=args.num_rollouts,
            device_arg=knn_device,
            query_chunk_size=args.knn_query_chunk_size,
        )
        save_jsonl(args.output_dir / "layer_metrics.jsonl", layer_metrics)
        save_jsonl(ranked_path, best["ranked"])
        print_layer_auroc_table(layer_metrics)
        best_metrics = best["metrics"]
        auroc = best_metrics["test_auroc_nontrivial"]
        if auroc is None:
            print("\n[best-layer] layer=NA nontrivial_auroc=NA")
        else:
            print(f"\n[best-layer] layer={best_metrics['layer_index']} nontrivial_auroc={auroc:.6f}")
        summary = {
            **common_summary,
            "layer_metrics": layer_metrics,
            "best_layer_by_nontrivial_auroc": best_metrics,
            "ranked_test_samples": str(ranked_path),
        }
    else:
        embeddings = load_or_compute_embeddings(
            args,
            source_texts=source_texts,
            embedding_texts=embedding_texts,
            row_ids=row_ids,
            tokenizer=tokenizer,
            chat_template_hash=chat_template_hash,
        )
        ranked, metrics = evaluate_embeddings(
            rows=rows,
            embeddings=embeddings,
            train_idx=train_idx,
            test_idx=test_idx,
            k=args.k,
            zero_variance_tol=args.zero_variance_tol,
            num_rollouts=args.num_rollouts,
            device_arg=knn_device,
            query_chunk_size=args.knn_query_chunk_size,
        )
        auroc = metrics["test_auroc_nontrivial"]
        if auroc is None:
            print("[warn] test split contains only one class; AUROC is undefined")
        else:
            print(f"[metrics] nontrivial_auroc={auroc:.6f}")
        save_jsonl(ranked_path, ranked)
        summary = {
            **common_summary,
            **metrics,
            "ranked_test_samples": str(ranked_path),
        }
    save_json(args.output_dir / "summary.json", summary)
    print(f"[done] wrote ranked test samples and summary to {args.output_dir}")


if __name__ == "__main__":
    main()

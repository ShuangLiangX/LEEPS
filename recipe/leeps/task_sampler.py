# Source: baselines/DPS/recipe/knn_test1/task_sampler.py
# Public-release adaptation: source annotation only; runtime behavior is unchanged
import hashlib
import json
import os
from typing import Any

import numpy as np
import torch


SAMPLER_STATE_FILE = "knn_test1_sampler.json"
NEIGHBOR_CACHE_FILE = "knn_test1_neighbors.json"
NEIGHBOR_CACHE_SCHEMA = 4


def _cfg_get(obj, name, default=None):
    if obj is None:
        return default
    if isinstance(obj, dict):
        return obj.get(name, default)
    return getattr(obj, name, default)


def _tasksampler_cfg(args):
    return _cfg_get(args, "tasksampler", {})


def _as_float(value):
    if isinstance(value, torch.Tensor) and hasattr(value, "detach"):
        return float(value.detach().cpu().item())
    if isinstance(value, np.generic):
        return float(value.item())
    return float(value)


def _as_bool(value):
    if isinstance(value, str):
        return value.strip().lower() in {"1", "true", "yes", "y", "on"}
    return bool(value)


def _normalize_id(index):
    if hasattr(index, "as_py"):
        index = index.as_py()
    return str(index)


def _to_numpy_indices(indices):
    return np.array(indices, dtype=np.int64)


def _slice_value(value, positions):
    pos = _to_numpy_indices(positions)
    if isinstance(value, torch.Tensor):
        return value[pos]
    if isinstance(value, np.ndarray):
        return value[pos]
    if hasattr(value, "iloc"):
        return value.iloc[pos]
    if isinstance(value, list):
        return [value[int(i)] for i in pos]
    try:
        return value[pos]
    except Exception:
        return [value[int(i)] for i in pos]


def resolve_layer_index(layer_index, num_layers):
    resolved = int(layer_index)
    if resolved < 0:
        resolved = int(num_layers) + resolved
    if resolved < 0 or resolved >= int(num_layers):
        raise ValueError(f"Invalid knn_layer_index={layer_index}; model returned {num_layers} hidden-state layers")
    return resolved


def cache_metadata_matches(actual, expected):
    if not isinstance(actual, dict) or not isinstance(expected, dict):
        return False
    for key, value in expected.items():
        if actual.get(key) != value:
            return False
    return True


def text_hashes(texts):
    return [hashlib.sha1(str(text).encode("utf-8")).hexdigest() for text in texts]


def combined_prompt_hash(texts):
    digest = hashlib.sha1()
    for value in text_hashes(texts):
        digest.update(value.encode("ascii"))
        digest.update(b"\n")
    return digest.hexdigest()


def combined_id_hash(prompt_ids):
    digest = hashlib.sha1()
    for prompt_id in prompt_ids:
        digest.update(_normalize_id(prompt_id).encode("utf-8"))
        digest.update(b"\n")
    return digest.hexdigest()


def l2_normalize(values):
    values = values.astype(np.float32, copy=False)
    norm = np.linalg.norm(values, axis=1, keepdims=True)
    return values / np.maximum(norm, 1e-12)


def _to_embedding_matrix(embeddings):
    embeddings = np.asarray(embeddings, dtype=np.float32)
    if embeddings.ndim != 2:
        raise ValueError("prompt_embeddings must be a 2D array")
    return l2_normalize(embeddings)


def build_knn_neighbors_from_embeddings(prompt_ids, embeddings, knn_k, query_chunk_size=1024):
    prompt_ids = [_normalize_id(index) for index in prompt_ids]
    if len(prompt_ids) != len(set(prompt_ids)):
        raise ValueError("Duplicate prompt ids found while building KNN neighbors")
    if len(prompt_ids) != int(embeddings.shape[0]):
        raise ValueError(f"Embedding rows {embeddings.shape[0]} != prompt ids {len(prompt_ids)}")

    n_rows = len(prompt_ids)
    if n_rows == 0:
        return {}, {}
    kk = min(int(knn_k), max(0, n_rows - 1))
    if kk == 0:
        return {prompt_id: [] for prompt_id in prompt_ids}, {prompt_id: [] for prompt_id in prompt_ids}

    vectors = l2_normalize(np.asarray(embeddings, dtype=np.float32))
    neighbors = {}
    neighbor_sims = {}
    chunk_size = max(1, int(query_chunk_size))
    for start in range(0, n_rows, chunk_size):
        end = min(start + chunk_size, n_rows)
        sims = vectors[start:end] @ vectors.T
        row_indices = np.arange(start, end)
        sims[np.arange(end - start), row_indices] = -np.inf
        local = np.argpartition(-sims, kth=kk - 1, axis=1)[:, :kk]
        local_sims = np.take_along_axis(sims, local, axis=1)
        order = np.argsort(-local_sims, axis=1)
        sorted_local = np.take_along_axis(local, order, axis=1)
        sorted_sims = np.take_along_axis(local_sims, order, axis=1)
        for row_offset, source_index in enumerate(range(start, end)):
            neighbors[prompt_ids[source_index]] = [prompt_ids[int(nn)] for nn in sorted_local[row_offset]]
            neighbor_sims[prompt_ids[source_index]] = [float(sim) for sim in sorted_sims[row_offset]]
    return neighbors, neighbor_sims


def resolve_device(device_arg):
    if device_arg != "auto":
        return torch.device(device_arg)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def resolve_dtype(dtype_arg, device):
    if dtype_arg == "auto":
        return torch.float16 if device.type == "cuda" else torch.float32
    return {
        "float32": torch.float32,
        "float16": torch.float16,
        "bfloat16": torch.bfloat16,
    }[str(dtype_arg)]


def last_token_pool(hidden_state, attention_mask):
    lengths = attention_mask.sum(dim=1).clamp(min=1) - 1
    batch_idx = torch.arange(hidden_state.shape[0], device=hidden_state.device)
    return hidden_state[batch_idx, lengths]


def compute_layer_last_token_embeddings(
    texts,
    model_path,
    layer_index=-1,
    batch_size=16,
    max_length=1024,
    device_arg="auto",
    dtype_arg="auto",
    trust_remote_code=False,
):
    from transformers import AutoModel, AutoTokenizer

    device = resolve_device(str(device_arg))
    dtype = resolve_dtype(str(dtype_arg), device)
    tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=trust_remote_code)
    if tokenizer.pad_token is None and tokenizer.eos_token is not None:
        tokenizer.pad_token = tokenizer.eos_token

    model_kwargs = {"trust_remote_code": trust_remote_code}
    if dtype is not None:
        model_kwargs["torch_dtype"] = dtype
    model = AutoModel.from_pretrained(model_path, **model_kwargs)
    model.to(device)
    model.eval()

    outputs = []
    resolved_layer = None
    batch_size = max(1, int(batch_size))
    for start in range(0, len(texts), batch_size):
        batch_texts = texts[start : start + batch_size]
        encoded = tokenizer(
            batch_texts,
            padding=True,
            truncation=True,
            max_length=int(max_length),
            return_tensors="pt",
        )
        encoded = {key: value.to(device) for key, value in encoded.items()}
        with torch.no_grad():
            out = model(**encoded, output_hidden_states=True)
            hidden_states = out.hidden_states
            if hidden_states is None:
                raise RuntimeError("Model output did not include hidden_states")
            if resolved_layer is None:
                resolved_layer = resolve_layer_index(layer_index, len(hidden_states))
            pooled = last_token_pool(hidden_states[resolved_layer], encoded["attention_mask"])
            outputs.append(pooled.float().cpu().numpy())

    del model
    if device.type == "cuda":
        torch.cuda.empty_cache()
    if not outputs:
        return np.empty((0, 0), dtype=np.float32)
    return np.concatenate(outputs, axis=0).astype(np.float32)


def _contiguous_shards(length, num_shards):
    length = int(length)
    if length <= 0:
        return []
    shard_count = min(max(1, int(num_shards)), length)
    base_size, remainder = divmod(length, shard_count)
    ranges = []
    start = 0
    for shard_index in range(shard_count):
        shard_size = base_size + (1 if shard_index < remainder else 0)
        end = start + shard_size
        ranges.append((start, end))
        start = end
    return ranges


def _embedding_worker_count(num_workers):
    try:
        return max(1, int(float(num_workers)))
    except (TypeError, ValueError):
        return 1


def _resolve_local_model_path(model_path):
    try:
        from verl.utils.fs import copy_to_local

        return copy_to_local(str(model_path))
    except Exception:
        return str(model_path)


def _parallel_embedding_ray_module(num_workers, device_arg, ray_module=None):
    worker_count = _embedding_worker_count(num_workers)
    if worker_count <= 1 or str(device_arg).lower() != "auto":
        return None, worker_count
    if ray_module is None:
        try:
            import ray as ray_module
        except Exception:
            return None, worker_count
    try:
        if ray_module.is_initialized():
            return ray_module, worker_count
    except Exception:
        return None, worker_count
    return None, worker_count


def _compute_layer_last_token_embeddings_worker(
    texts,
    model_path,
    layer_index=-1,
    batch_size=16,
    max_length=1024,
    device_arg="auto",
    dtype_arg="auto",
    trust_remote_code=False,
):
    return compute_layer_last_token_embeddings(
        texts=texts,
        model_path=_resolve_local_model_path(model_path),
        layer_index=layer_index,
        batch_size=batch_size,
        max_length=max_length,
        device_arg=device_arg,
        dtype_arg=dtype_arg,
        trust_remote_code=trust_remote_code,
    )


def compute_parallel_layer_last_token_embeddings(
    texts,
    model_path,
    layer_index=-1,
    batch_size=16,
    max_length=1024,
    device_arg="auto",
    dtype_arg="auto",
    trust_remote_code=False,
    num_workers=1,
    ray_module=None,
):
    texts = list(texts)
    ray_module, worker_count = _parallel_embedding_ray_module(num_workers, device_arg, ray_module=ray_module)
    if ray_module is None:
        if worker_count > 1 and str(device_arg).lower() != "auto":
            print("KNN-TEST1 multi-GPU embedding requires knn_device=auto; falling back to single embedding worker")
        return compute_layer_last_token_embeddings(
            texts=texts,
            model_path=_resolve_local_model_path(model_path),
            layer_index=layer_index,
            batch_size=batch_size,
            max_length=max_length,
            device_arg=device_arg,
            dtype_arg=dtype_arg,
            trust_remote_code=trust_remote_code,
        )

    shards = _contiguous_shards(len(texts), worker_count)
    if not shards:
        return np.empty((0, 0), dtype=np.float32)

    remote_embedding = ray_module.remote(num_gpus=1)(_compute_layer_last_token_embeddings_worker)
    refs = [
        remote_embedding.remote(
            texts=texts[start:end],
            model_path=model_path,
            layer_index=layer_index,
            batch_size=batch_size,
            max_length=max_length,
            device_arg=device_arg,
            dtype_arg=dtype_arg,
            trust_remote_code=trust_remote_code,
        )
        for start, end in shards
    ]
    outputs = ray_module.get(refs)
    if not outputs:
        return np.empty((0, 0), dtype=np.float32)
    return np.concatenate(outputs, axis=0).astype(np.float32)


def load_neighbor_cache(cache_path, expected_metadata, expected_prompt_ids=None):
    if not cache_path or not os.path.exists(cache_path):
        return None
    try:
        with open(cache_path, "r", encoding="utf-8") as handle:
            payload = json.load(handle)
    except (OSError, json.JSONDecodeError) as exc:
        print(f"Ignoring invalid KNN-TEST1 neighbor cache at {cache_path}: {exc}")
        return None
    metadata = payload.get("metadata", {})
    if not cache_metadata_matches(metadata, expected_metadata):
        return None
    if "neighbor_sims" not in payload:
        return None
    if "prompt_embeddings" not in payload:
        return None
    neighbors = {str(key): [str(item) for item in value] for key, value in payload.get("neighbors", {}).items()}
    neighbor_sims = {str(key): [float(item) for item in value] for key, value in payload.get("neighbor_sims", {}).items()}
    prompt_embeddings = np.asarray(payload.get("prompt_embeddings", []), dtype=np.float32)
    if prompt_embeddings.ndim != 2:
        return None
    if set(neighbor_sims.keys()) != set(neighbors.keys()):
        return None
    for key, neighbor_ids in neighbors.items():
        if len(neighbor_sims.get(key, [])) != len(neighbor_ids):
            return None
    if expected_prompt_ids is not None:
        expected = {_normalize_id(index) for index in expected_prompt_ids}
        if set(neighbors.keys()) != expected:
            return None
        if prompt_embeddings.shape[0] != len(expected_prompt_ids):
            return None
    return neighbors, neighbor_sims, prompt_embeddings, metadata


def save_neighbor_cache(cache_path, neighbors, neighbor_sims, prompt_embeddings, metadata):
    if not cache_path:
        return
    cache_path = os.path.abspath(cache_path)
    cache_dir = os.path.dirname(cache_path)
    os.makedirs(cache_dir, exist_ok=True)
    payload = {
        "metadata": metadata,
        "neighbors": neighbors,
        "neighbor_sims": neighbor_sims,
        "prompt_embeddings": np.asarray(prompt_embeddings, dtype=np.float32).tolist(),
    }
    temp_path = f"{cache_path}.{os.getpid()}.tmp"
    try:
        with open(temp_path, "w", encoding="utf-8") as handle:
            json.dump(payload, handle, ensure_ascii=False)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temp_path, cache_path)
    finally:
        if os.path.exists(temp_path):
            os.remove(temp_path)


def build_or_load_knn_neighbors(
    prompt_ids,
    prompt_texts,
    model_path,
    cache_path,
    metadata,
    knn_k=64,
    knn_candidate_k=1024,
    layer_index=-1,
    embedding_batch_size=16,
    query_chunk_size=1024,
    device_arg="auto",
    dtype_arg="auto",
    force_recompute=False,
    trust_remote_code=False,
    embedding_num_workers=1,
    ray_module=None,
):
    original_model_path = str(model_path)
    prompt_ids = [_normalize_id(index) for index in prompt_ids]
    if len(prompt_ids) != len(set(prompt_ids)):
        raise ValueError("Duplicate prompt ids found in train dataset extra_info.index")
    embedding_ray_module, embedding_worker_count = _parallel_embedding_ray_module(
        embedding_num_workers, device_arg, ray_module=ray_module
    )
    effective_device = torch.device("cuda") if embedding_ray_module is not None else resolve_device(str(device_arg))
    effective_dtype = resolve_dtype(str(dtype_arg), effective_device)
    expected_metadata = dict(metadata)
    expected_metadata.update(
        {
            "model_path": original_model_path,
            "prompt_hash": combined_prompt_hash(prompt_texts),
            "prompt_id_hash": combined_id_hash(prompt_ids),
            "num_prompts": len(prompt_ids),
            "knn_candidate_k": int(knn_candidate_k),
            "knn_layer_index": int(layer_index),
            "knn_device": str(effective_device),
            "knn_dtype": str(effective_dtype),
            "pooling": "last",
            "cache_schema": NEIGHBOR_CACHE_SCHEMA,
        }
    )

    if not force_recompute:
        cached = load_neighbor_cache(cache_path, expected_metadata, expected_prompt_ids=prompt_ids)
        if cached is not None:
            return cached

    if embedding_ray_module is not None:
        embeddings = compute_parallel_layer_last_token_embeddings(
            texts=prompt_texts,
            model_path=original_model_path,
            layer_index=layer_index,
            batch_size=embedding_batch_size,
            max_length=metadata.get("max_prompt_length", 1024),
            device_arg=device_arg,
            dtype_arg=dtype_arg,
            trust_remote_code=trust_remote_code,
            num_workers=embedding_worker_count,
            ray_module=embedding_ray_module,
        )
    else:
        embeddings = compute_layer_last_token_embeddings(
            texts=prompt_texts,
            model_path=_resolve_local_model_path(model_path),
            layer_index=layer_index,
            batch_size=embedding_batch_size,
            max_length=metadata.get("max_prompt_length", 1024),
            device_arg=device_arg,
            dtype_arg=dtype_arg,
            trust_remote_code=trust_remote_code,
        )
    prompt_embeddings = _to_embedding_matrix(embeddings)
    neighbors, neighbor_sims = build_knn_neighbors_from_embeddings(
        prompt_ids=prompt_ids,
        embeddings=prompt_embeddings,
        knn_k=knn_candidate_k,
        query_chunk_size=query_chunk_size,
    )
    save_neighbor_cache(cache_path, neighbors, neighbor_sims, prompt_embeddings, expected_metadata)
    return neighbors, neighbor_sims, prompt_embeddings, expected_metadata


class KNNExploreExploitSampler:
    def __init__(self, args, prompt_ids=None, neighbors=None, neighbor_sims=None, prompt_embeddings=None, neighbor_metadata=None):
        self.args = args
        self.real_batch_size = int(_cfg_get(_cfg_get(args, "data", {}), "train_batch_size", 1))
        cfg = _tasksampler_cfg(args)
        self.exploit_ratio = float(_cfg_get(cfg, "exploit_ratio", 0.85))
        self.knn_k = int(_cfg_get(cfg, "knn_k", 64))
        self.knn_candidate_k = int(_cfg_get(cfg, "knn_candidate_k", 1024))
        self.explore_mode = str(_cfg_get(cfg, "explore_mode", "knn")).lower()
        self.explore_seed = int(_cfg_get(cfg, "explore_seed", 42))
        self.cold_start_steps = int(_cfg_get(cfg, "cold_start_steps", 5))
        self.adaptive_explore = _as_bool(_cfg_get(cfg, "adaptive_explore", True))
        self.adaptive_target_useful_ratio = float(_cfg_get(cfg, "adaptive_target_useful_ratio", 0.95))
        self.adaptive_explore_window_steps = int(_cfg_get(cfg, "adaptive_explore_window_steps", 10))
        self.adaptive_min_explore_ratio = float(_cfg_get(cfg, "adaptive_min_explore_ratio", 0.05))
        self.adaptive_target_non_trivial_ratio = float(_cfg_get(cfg, "adaptive_target_non_trivial_ratio", 0.90))
        self.adaptive_mix_window_steps = int(_cfg_get(cfg, "adaptive_mix_window_steps", self.adaptive_explore_window_steps))
        self.adaptive_max_explore_ratio = float(_cfg_get(cfg, "adaptive_max_explore_ratio", 0.95))
        self.sampler_step = 0
        self.rng = np.random.default_rng(self.explore_seed)
        if self.exploit_ratio < 0.0 or self.exploit_ratio > 1.0:
            raise ValueError("tasksampler.exploit_ratio must be in [0, 1]")
        if self.knn_k < 0:
            raise ValueError("tasksampler.knn_k must be non-negative")
        if self.knn_candidate_k < 0:
            raise ValueError("tasksampler.knn_candidate_k must be non-negative")
        if self.cold_start_steps < 0:
            raise ValueError("tasksampler.cold_start_steps must be non-negative")
        if self.explore_mode not in {"knn", "random"}:
            raise ValueError("tasksampler.explore_mode must be one of {'knn', 'random'}")
        if not 0.0 <= self.adaptive_target_useful_ratio <= 1.0:
            raise ValueError("tasksampler.adaptive_target_useful_ratio must be in [0, 1]")
        if self.adaptive_explore_window_steps <= 0:
            raise ValueError("tasksampler.adaptive_explore_window_steps must be positive")
        if not 0.0 <= self.adaptive_min_explore_ratio <= 1.0:
            raise ValueError("tasksampler.adaptive_min_explore_ratio must be in [0, 1]")
        if not 0.0 <= self.adaptive_target_non_trivial_ratio <= 1.0:
            raise ValueError("tasksampler.adaptive_target_non_trivial_ratio must be in [0, 1]")
        if self.adaptive_mix_window_steps <= 0:
            raise ValueError("tasksampler.adaptive_mix_window_steps must be positive")
        if not 0.0 <= self.adaptive_max_explore_ratio <= 1.0:
            raise ValueError("tasksampler.adaptive_max_explore_ratio must be in [0, 1]")
        if self.adaptive_min_explore_ratio > self.adaptive_max_explore_ratio:
            raise ValueError("tasksampler.adaptive_min_explore_ratio must be <= adaptive_max_explore_ratio")

        self.acc_hat = {}
        self.seen = {}
        self.valid = {}
        self.neighbors = {}
        self.neighbor_sims = {}
        self.prompt_embeddings = None
        self.prompt_embedding_ids = []
        self.prompt_embedding_index = {}
        self.neighbor_metadata = {}
        self.last_sample_stats = {}
        self.last_selected_explore_ids = []
        self.last_selected_pool_flags = []
        self.adaptive_pool_feedback = {"explore": [], "exploit": []}
        self.adaptive_explore_feedback = self.adaptive_pool_feedback["explore"]

        if prompt_ids is not None:
            for prompt_id in prompt_ids:
                self._ensure_state(_normalize_id(prompt_id))
        if neighbors is not None:
            self.set_neighbors(neighbors, neighbor_sims=neighbor_sims, metadata=neighbor_metadata)
        if prompt_embeddings is not None:
            if prompt_ids is None:
                raise ValueError("prompt_ids are required when prompt_embeddings are provided")
            self.set_embeddings(prompt_ids, prompt_embeddings)

    def _ensure_state(self, prompt_id):
        prompt_id = _normalize_id(prompt_id)
        if prompt_id not in self.acc_hat:
            self.acc_hat[prompt_id] = 0.0
        if prompt_id not in self.seen:
            self.seen[prompt_id] = 0
        if prompt_id not in self.valid:
            self.valid[prompt_id] = False

    def set_neighbors(self, neighbors, neighbor_sims=None, metadata=None):
        self.neighbors = {
            _normalize_id(index): [_normalize_id(neighbor) for neighbor in neighbor_ids]
            for index, neighbor_ids in dict(neighbors).items()
        }
        raw_sims = {_normalize_id(index): list(sims) for index, sims in dict(neighbor_sims or {}).items()}
        self.neighbor_sims = {}
        for index, neighbor_ids in self.neighbors.items():
            sims = raw_sims.get(index)
            if sims is None:
                sims = [1.0] * len(neighbor_ids)
            sims = [float(sim) for sim in sims]
            if len(sims) != len(neighbor_ids):
                raise ValueError(f"Neighbor similarity count for {index} does not match neighbor count")
            self.neighbor_sims[index] = sims
        for index, neighbor_ids in self.neighbors.items():
            self._ensure_state(index)
            for neighbor_id in neighbor_ids:
                self._ensure_state(neighbor_id)
        self.neighbor_metadata = dict(metadata or {})

    def set_embeddings(self, prompt_ids, prompt_embeddings):
        prompt_ids = [_normalize_id(index) for index in prompt_ids]
        if len(prompt_ids) != len(set(prompt_ids)):
            raise ValueError("Duplicate prompt ids found while setting KNN embeddings")
        embeddings = _to_embedding_matrix(prompt_embeddings)
        if embeddings.shape[0] != len(prompt_ids):
            raise ValueError(f"Embedding rows {embeddings.shape[0]} != prompt ids {len(prompt_ids)}")
        self.prompt_embeddings = embeddings
        self.prompt_embedding_ids = list(prompt_ids)
        self.prompt_embedding_index = {prompt_id: pos for pos, prompt_id in enumerate(prompt_ids)}
        for prompt_id in prompt_ids:
            self._ensure_state(prompt_id)

    def is_exploit(self, prompt_id):
        self._ensure_state(prompt_id)
        acc = float(self.acc_hat[prompt_id])
        return 0.0 < acc < 1.0

    def knn_zero_ratio(self, prompt_id):
        self._ensure_state(prompt_id)
        neighbor_ids = self.neighbors.get(_normalize_id(prompt_id), [])
        if not neighbor_ids:
            return 0.0
        zero_like = 0
        for neighbor_id in neighbor_ids[: self.knn_k if self.knn_k > 0 else 0]:
            self._ensure_state(neighbor_id)
            acc = float(self.acc_hat[neighbor_id])
            if acc == 0.0 or acc == 1.0:
                zero_like += 1
        denom = min(len(neighbor_ids), self.knn_k)
        if denom <= 0:
            return 0.0
        return float(zero_like / denom)

    def knn_expected_acc(self, prompt_id):
        self._ensure_state(prompt_id)
        prompt_id = _normalize_id(prompt_id)
        return self._static_candidate_expected_acc(prompt_id)

    def _static_candidate_expected_acc(self, prompt_id):
        prompt_id = _normalize_id(prompt_id)
        limit = self.knn_k if self.knn_k > 0 else 0
        if limit <= 0:
            return None
        neighbor_ids = self.neighbors.get(prompt_id, [])
        sims = self.neighbor_sims.get(prompt_id, [1.0] * len(neighbor_ids))
        if not neighbor_ids:
            return None

        acc_values = []
        sim_values = []
        for neighbor_id, sim in zip(neighbor_ids, sims):
            neighbor_id = _normalize_id(neighbor_id)
            if neighbor_id == prompt_id:
                continue
            self._ensure_state(neighbor_id)
            if int(self.seen[neighbor_id]) <= 0:
                continue
            acc_values.append(float(self.acc_hat[neighbor_id]))
            sim_values.append(float(sim))
            if len(acc_values) >= limit:
                break
        if not acc_values:
            return None

        weights = np.maximum(np.array(sim_values, dtype=np.float64), 0.0)
        total = float(weights.sum())
        if total <= 1e-12:
            weights = np.full(len(acc_values), 1.0 / len(acc_values), dtype=np.float64)
        else:
            weights = weights / total
        return float((weights * np.array(acc_values, dtype=np.float64)).sum())

    def _batch_static_candidate_explore_scores(self, candidate_indices, explore_positions):
        score_map = {int(pos): None for pos in explore_positions}
        for pos in explore_positions:
            prompt_id = candidate_indices[pos]
            pred_acc = self._static_candidate_expected_acc(prompt_id)
            if pred_acc is None:
                continue
            raw_score = float(max(0.0, 1.0 - abs(pred_acc - 0.5) * 2.0))
            score_map[int(pos)] = self._decay_explore_score(prompt_id, raw_score)
        return score_map

    def knn_explore_score(self, prompt_id):
        pred_acc = self.knn_expected_acc(prompt_id)
        if pred_acc is None:
            return None
        raw_score = float(max(0.0, 1.0 - abs(pred_acc - 0.5) * 2.0))
        return self._decay_explore_score(prompt_id, raw_score)

    def _decay_explore_score(self, prompt_id, raw_score):
        self._ensure_state(prompt_id)
        return float(raw_score / np.sqrt(int(self.seen[_normalize_id(prompt_id)]) + 1))

    def _pool_feedback_list(self, pool):
        pool = str(pool).lower()
        if pool not in {"explore", "exploit"}:
            raise ValueError("adaptive feedback pool must be 'explore' or 'exploit'")
        if pool not in self.adaptive_pool_feedback:
            self.adaptive_pool_feedback[pool] = []
        return self.adaptive_pool_feedback[pool]

    def _record_adaptive_pool_feedback(self, pool, total, nontrivial):
        total = int(total)
        nontrivial = int(nontrivial)
        if total <= 0:
            return
        nontrivial = max(0, min(nontrivial, total))
        feedback = self._pool_feedback_list(pool)
        feedback.append({"total": total, "nontrivial": nontrivial})
        if len(feedback) > self.adaptive_mix_window_steps:
            del feedback[: len(feedback) - self.adaptive_mix_window_steps]
        self.adaptive_explore_feedback = self.adaptive_pool_feedback["explore"]

    def _record_adaptive_explore_feedback(self, total, nontrivial):
        self._record_adaptive_pool_feedback("explore", total, nontrivial)

    def _adaptive_pool_feedback_summary(self, pool):
        feedback = self._pool_feedback_list(pool)
        total = int(sum(int(row.get("total", 0)) for row in feedback))
        nontrivial = int(sum(int(row.get("nontrivial", 0)) for row in feedback))
        if total <= 0:
            return None, 0, 0, int(len(feedback))
        return float(nontrivial / total), total, nontrivial, int(len(feedback))

    def _adaptive_explore_feedback_summary(self):
        return self._adaptive_pool_feedback_summary("explore")

    def _adaptive_expected_non_trivial_ratio(self, explore_ratio):
        explore_rate, _, _, _ = self._adaptive_pool_feedback_summary("explore")
        exploit_rate, _, _, _ = self._adaptive_pool_feedback_summary("exploit")
        if explore_rate is None or exploit_rate is None:
            return None
        explore_ratio = float(np.clip(explore_ratio, 0.0, 1.0))
        return float(explore_ratio * explore_rate + (1.0 - explore_ratio) * exploit_rate)

    def _effective_explore_ratio(self):
        base_explore_ratio = float(np.clip(1.0 - self.exploit_ratio, 0.0, 1.0))
        if not self.adaptive_explore or base_explore_ratio <= 0.0:
            return base_explore_ratio

        explore_rate, _, _, _ = self._adaptive_pool_feedback_summary("explore")
        exploit_rate, _, _, _ = self._adaptive_pool_feedback_summary("exploit")
        if explore_rate is None or exploit_rate is None:
            return base_explore_ratio

        explore_rate = float(np.clip(explore_rate, 0.0, 1.0))
        exploit_rate = float(np.clip(exploit_rate, 0.0, 1.0))
        target = float(np.clip(self.adaptive_target_non_trivial_ratio, 0.0, 1.0))
        min_ratio = float(self.adaptive_min_explore_ratio)
        max_ratio = float(self.adaptive_max_explore_ratio)

        if explore_rate < target and exploit_rate < target:
            if explore_rate > exploit_rate:
                adaptive_ratio = max_ratio
            elif exploit_rate > explore_rate:
                adaptive_ratio = min_ratio
            else:
                adaptive_ratio = base_explore_ratio
        elif explore_rate > target and exploit_rate > target:
            adaptive_ratio = base_explore_ratio
        elif abs(explore_rate - exploit_rate) <= 1e-12:
            adaptive_ratio = base_explore_ratio
        else:
            adaptive_ratio = (target - exploit_rate) / (explore_rate - exploit_rate)

        return float(np.clip(adaptive_ratio, min_ratio, max_ratio))

    def _score_row(self, prompt_id, explore_score_override=None):
        exploit_flag = 1.0 if self.is_exploit(prompt_id) else 0.0
        knn_zero = self.knn_zero_ratio(prompt_id)
        if explore_score_override is not None and not self.is_exploit(prompt_id):
            raw_explore_score = float(explore_score_override)
        else:
            raw_explore_score = self.knn_explore_score(prompt_id) if not self.is_exploit(prompt_id) else None
        explore_score = 0.0 if raw_explore_score is None else raw_explore_score
        return [exploit_flag, explore_score, knn_zero]

    def exploit_weight(self, prompt_id):
        self._ensure_state(prompt_id)
        acc = float(self.acc_hat[prompt_id])
        return float(max(0.0, acc * (1.0 - acc)))

    def _sample_exploit_positions(self, exploit_positions, candidate_indices, exploit_target):
        if exploit_target <= 0 or not exploit_positions:
            return []
        target = min(int(exploit_target), len(exploit_positions))
        weights = np.array([self.exploit_weight(candidate_indices[pos]) for pos in exploit_positions], dtype=np.float64)
        total = float(weights.sum())
        if total <= 0.0:
            return sorted(exploit_positions, key=lambda pos: (int(self.seen[candidate_indices[pos]]), pos))[:target]
        probs = weights / total
        chosen = self.rng.choice(np.array(exploit_positions, dtype=np.int64), size=target, replace=False, p=probs)
        return [int(pos) for pos in chosen.tolist()]

    def sample_batch(self, batch_candidates_dict):
        candidate_indices_raw = list(batch_candidates_dict["index"])
        candidate_indices = [_normalize_id(index) for index in candidate_indices_raw]
        candidate_count = len(candidate_indices)
        if self.real_batch_size > candidate_count:
            raise AssertionError("batch_size must be <= number of candidates")
        for prompt_id in candidate_indices:
            self._ensure_state(prompt_id)

        exploit_positions = []
        explore_positions = []
        for pos, prompt_id in enumerate(candidate_indices):
            if self.is_exploit(prompt_id):
                exploit_positions.append(pos)
            else:
                explore_positions.append(pos)

        explore_score_by_pos = {}
        if self.explore_mode == "knn":
            scored_explore_positions = []
            unscored_explore_positions = []
            explore_score_by_pos = self._batch_static_candidate_explore_scores(candidate_indices, explore_positions)
            for pos in explore_positions:
                score = explore_score_by_pos.get(pos)
                if score is None:
                    unscored_explore_positions.append(pos)
                else:
                    scored_explore_positions.append((pos, score))
            scored_explore_positions.sort(key=lambda item: (-item[1], item[0]))
            self.rng.shuffle(unscored_explore_positions)
            explore_positions = [pos for pos, _ in scored_explore_positions] + unscored_explore_positions
        else:
            self.rng.shuffle(explore_positions)

        adaptive_explore_ratio = self._effective_explore_ratio()
        adaptive_exploit_ratio = float(np.clip(1.0 - adaptive_explore_ratio, 0.0, 1.0))
        exploit_target = int(round(self.real_batch_size * adaptive_exploit_ratio))
        cold_start_active = self.sampler_step < self.cold_start_steps
        if cold_start_active:
            exploit_target = 0
        exploit_target = max(0, min(self.real_batch_size, exploit_target))
        explore_target = self.real_batch_size - exploit_target

        selected = []
        selected.extend(self._sample_exploit_positions(exploit_positions, candidate_indices, exploit_target))
        selected.extend(explore_positions[:explore_target])

        selected_set = set(selected)
        if len(selected) < self.real_batch_size:
            remaining_exploit = [pos for pos in exploit_positions if pos not in selected_set]
            remaining_explore = [pos for pos in explore_positions[explore_target:] if pos not in selected_set]
            for pos in remaining_exploit + remaining_explore:
                selected.append(pos)
                selected_set.add(pos)
                if len(selected) >= self.real_batch_size:
                    break

        if len(selected) < self.real_batch_size:
            for pos in range(candidate_count):
                if pos not in selected_set:
                    selected.append(pos)
                    if len(selected) >= self.real_batch_size:
                        break

        selected = selected[: self.real_batch_size]
        explore_position_set = set(explore_positions)
        exploit_position_set = set(exploit_positions)
        self.last_selected_explore_ids = [candidate_indices[pos] for pos in selected if pos in explore_position_set]
        self.last_selected_pool_flags = [
            "exploit" if pos in exploit_position_set else "explore"
            for pos in selected
        ]
        sampled_batch = {key: _slice_value(value, selected) for key, value in batch_candidates_dict.items()}
        score_rows = [self._score_row(candidate_indices[pos], explore_score_override=explore_score_by_pos.get(pos)) for pos in selected]
        scores = torch.tensor(score_rows, dtype=torch.float32)
        explore_ratio, explore_total, explore_nontrivial, explore_steps = self._adaptive_pool_feedback_summary("explore")
        exploit_feedback_ratio, exploit_total, exploit_nontrivial, exploit_steps = self._adaptive_pool_feedback_summary("exploit")
        selected_explore = int(sum(1 for pos in selected if pos in explore_position_set))
        selected_exploit = int(sum(1 for pos in selected if pos in exploit_position_set))
        actual_explore_ratio = selected_explore / self.real_batch_size if self.real_batch_size > 0 else 0.0
        actual_exploit_ratio = selected_exploit / self.real_batch_size if self.real_batch_size > 0 else 0.0
        expected_non_trivial_ratio = self._adaptive_expected_non_trivial_ratio(adaptive_explore_ratio)
        self.last_sample_stats = {
            "candidate_count": candidate_count,
            "exploit_pool": len(exploit_positions),
            "explore_pool": len(explore_positions),
            "selected_exploit": selected_exploit,
            "selected_explore": selected_explore,
            "explore_mode_random": int(self.explore_mode == "random"),
            "cold_start_active": int(cold_start_active),
            "sampler_step": int(self.sampler_step),
            "adaptive_explore_ratio": float(adaptive_explore_ratio),
            "adaptive_exploit_ratio": float(adaptive_exploit_ratio),
            "adaptive_target_explore_ratio": float(adaptive_explore_ratio),
            "adaptive_actual_explore_ratio": float(actual_explore_ratio),
            "adaptive_actual_exploit_ratio": float(actual_exploit_ratio),
            "adaptive_expected_non_trivial_ratio": float(expected_non_trivial_ratio) if expected_non_trivial_ratio is not None else -1.0,
            "adaptive_explore_useful_ratio": float(explore_ratio) if explore_ratio is not None else -1.0,
            "adaptive_explore_non_trivial_ratio": float(explore_ratio) if explore_ratio is not None else -1.0,
            "adaptive_explore_feedback_total": int(explore_total),
            "adaptive_explore_feedback_nontrivial": int(explore_nontrivial),
            "adaptive_explore_feedback_steps": int(explore_steps),
            "adaptive_exploit_non_trivial_ratio": float(exploit_feedback_ratio) if exploit_feedback_ratio is not None else -1.0,
            "adaptive_exploit_feedback_total": int(exploit_total),
            "adaptive_exploit_feedback_nontrivial": int(exploit_nontrivial),
            "adaptive_exploit_feedback_steps": int(exploit_steps),
        }
        return sampled_batch, scores

    def train(self, batch_candidates_dict, y):
        indices = [_normalize_id(index) for index in list(batch_candidates_dict["index"])]
        if isinstance(y, torch.Tensor) and hasattr(y, "detach"):
            values = y.detach().cpu().numpy().tolist()
        elif isinstance(y, np.ndarray):
            values = y.tolist()
        else:
            values = list(y)
        selected_explore_ids = set(self.last_selected_explore_ids)
        use_pool_flags = len(self.last_selected_pool_flags) == len(indices)
        pool_feedback = {
            "explore": {"total": 0, "nontrivial": 0},
            "exploit": {"total": 0, "nontrivial": 0},
        }
        for pos, (prompt_id, success_rate) in enumerate(zip(indices, values)):
            self._ensure_state(prompt_id)
            acc = _as_float(success_rate)
            if use_pool_flags:
                pool = self.last_selected_pool_flags[pos]
            else:
                pool = "explore" if prompt_id in selected_explore_ids else "exploit"
            if pool in pool_feedback:
                pool_feedback[pool]["total"] += 1
                if 0.0 < acc < 1.0:
                    pool_feedback[pool]["nontrivial"] += 1
            self.acc_hat[prompt_id] = acc
            self.seen[prompt_id] += 1
            if 0.0 < acc < 1.0:
                self.valid[prompt_id] = True
        for pool, row in pool_feedback.items():
            self._record_adaptive_pool_feedback(pool, row["total"], row["nontrivial"])
        self.last_selected_explore_ids = []
        self.last_selected_pool_flags = []
        self.sampler_step += 1
        return None, None, None

    def compute_statistics(self, metrics):
        if not self.acc_hat:
            return metrics
        acc_values = np.array(list(self.acc_hat.values()), dtype=np.float32)
        seen_values = np.array(list(self.seen.values()), dtype=np.float32)
        valid_values = np.array(list(self.valid.values()), dtype=np.float32)
        zero_like = (acc_values == 0.0) | (acc_values == 1.0)
        metrics["tasksample_knn_ee/acc_hat_mean"] = float(acc_values.mean())
        metrics["tasksample_knn_ee/zero_like_ratio"] = float(zero_like.mean())
        metrics["tasksample_knn_ee/valid_ratio"] = float(valid_values.mean())
        metrics["tasksample_knn_ee/seen_mean"] = float(seen_values.mean())
        metrics["tasksample_knn_ee/seen_max"] = float(seen_values.max())
        metrics["tasksample_knn_ee/seen_min"] = float(seen_values.min())
        for key, value in self.last_sample_stats.items():
            if isinstance(value, (bool, np.bool_, int, np.integer)):
                metrics[f"tasksample_knn_ee/{key}"] = int(value)
            else:
                metrics[f"tasksample_knn_ee/{key}"] = float(value)
        explore_ratio, explore_total, explore_nontrivial, explore_steps = self._adaptive_pool_feedback_summary("explore")
        exploit_ratio, exploit_total, exploit_nontrivial, exploit_steps = self._adaptive_pool_feedback_summary("exploit")
        metrics["tasksample_knn_ee/adaptive_explore_useful_ratio"] = float(explore_ratio) if explore_ratio is not None else -1.0
        metrics["tasksample_knn_ee/adaptive_explore_non_trivial_ratio"] = float(explore_ratio) if explore_ratio is not None else -1.0
        metrics["tasksample_knn_ee/adaptive_explore_feedback_total"] = int(explore_total)
        metrics["tasksample_knn_ee/adaptive_explore_feedback_nontrivial"] = int(explore_nontrivial)
        metrics["tasksample_knn_ee/adaptive_explore_feedback_steps"] = int(explore_steps)
        metrics["tasksample_knn_ee/adaptive_exploit_non_trivial_ratio"] = float(exploit_ratio) if exploit_ratio is not None else -1.0
        metrics["tasksample_knn_ee/adaptive_exploit_feedback_total"] = int(exploit_total)
        metrics["tasksample_knn_ee/adaptive_exploit_feedback_nontrivial"] = int(exploit_nontrivial)
        metrics["tasksample_knn_ee/adaptive_exploit_feedback_steps"] = int(exploit_steps)
        return metrics

    def save(self, save_path):
        os.makedirs(save_path, exist_ok=True)
        payload = {
            "acc_hat": self.acc_hat,
            "seen": self.seen,
            "valid": self.valid,
            "neighbors": self.neighbors,
            "neighbor_sims": self.neighbor_sims,
            "neighbor_metadata": self.neighbor_metadata,
            "exploit_ratio": self.exploit_ratio,
            "knn_k": self.knn_k,
            "knn_candidate_k": self.knn_candidate_k,
            "cold_start_steps": self.cold_start_steps,
            "adaptive_explore": self.adaptive_explore,
            "adaptive_target_useful_ratio": self.adaptive_target_useful_ratio,
            "adaptive_explore_window_steps": self.adaptive_explore_window_steps,
            "adaptive_min_explore_ratio": self.adaptive_min_explore_ratio,
            "adaptive_target_non_trivial_ratio": self.adaptive_target_non_trivial_ratio,
            "adaptive_mix_window_steps": self.adaptive_mix_window_steps,
            "adaptive_max_explore_ratio": self.adaptive_max_explore_ratio,
            "adaptive_pool_feedback": self.adaptive_pool_feedback,
            "adaptive_explore_feedback": self.adaptive_explore_feedback,
            "sampler_step": self.sampler_step,
            "rng_state": self.rng.bit_generator.state,
        }
        with open(os.path.join(save_path, SAMPLER_STATE_FILE), "w", encoding="utf-8") as handle:
            json.dump(payload, handle, ensure_ascii=False)

    def load(self, load_path):
        path = os.path.join(load_path, SAMPLER_STATE_FILE)
        if not os.path.exists(path):
            print(f"KNN-TEST1 sampler state not found at {path}; starting from current state")
            return
        with open(path, "r", encoding="utf-8") as handle:
            payload = json.load(handle)
        self.acc_hat = {str(key): float(value) for key, value in payload.get("acc_hat", {}).items()}
        self.seen = {str(key): int(value) for key, value in payload.get("seen", {}).items()}
        self.valid = {str(key): bool(value) for key, value in payload.get("valid", {}).items()}
        self.sampler_step = int(payload.get("sampler_step", self.sampler_step))
        self.cold_start_steps = int(payload.get("cold_start_steps", self.cold_start_steps))
        self.adaptive_pool_feedback = {"explore": [], "exploit": []}
        loaded_pool_feedback = payload.get("adaptive_pool_feedback", None)
        if isinstance(loaded_pool_feedback, dict):
            for pool in ("explore", "exploit"):
                for row in loaded_pool_feedback.get(pool, []):
                    if isinstance(row, dict):
                        self._record_adaptive_pool_feedback(pool, row.get("total", 0), row.get("nontrivial", 0))
        else:
            loaded_feedback = payload.get("adaptive_explore_feedback", [])
            for row in loaded_feedback:
                if isinstance(row, dict):
                    self._record_adaptive_explore_feedback(row.get("total", 0), row.get("nontrivial", 0))
        self.adaptive_explore_feedback = self.adaptive_pool_feedback["explore"]
        rng_state = payload.get("rng_state", None)
        if isinstance(rng_state, dict):
            try:
                self.rng.bit_generator.state = rng_state
            except (TypeError, ValueError) as exc:
                print(f"Invalid KNN-TEST1 sampler rng_state in {path}; keeping seeded RNG: {exc}")
        self.neighbors = {str(key): [str(item) for item in value] for key, value in payload.get("neighbors", {}).items()}
        loaded_sims = payload.get("neighbor_sims", {})
        current_sims = dict(self.neighbor_sims)
        self.neighbor_sims = {}
        for index, neighbor_ids in self.neighbors.items():
            sims = loaded_sims.get(index, current_sims.get(index, [1.0] * len(neighbor_ids)))
            sims = [float(item) for item in sims]
            if len(sims) != len(neighbor_ids):
                sims = [1.0] * len(neighbor_ids)
            self.neighbor_sims[index] = sims
        self.neighbor_metadata = dict(payload.get("neighbor_metadata", {}))
        for index, neighbor_ids in self.neighbors.items():
            self._ensure_state(index)
            for neighbor_id in neighbor_ids:
                self._ensure_state(neighbor_id)
        print(f"Successfully loaded KNN-TEST1 sampler from {path}")

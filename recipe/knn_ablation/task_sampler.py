# Source: baselines/DPS/recipe/knn_ablation/task_sampler.py
# Public-release adaptation: source annotation only; runtime behavior is unchanged
import hashlib
import json
import os
from typing import Any

import numpy as np
import torch


SAMPLER_STATE_FILE = "knn_ablation_sampler.json"
NEIGHBOR_CACHE_FILE = "knn_ablation_neighbors.json"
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


def load_neighbor_cache(cache_path, expected_metadata, expected_prompt_ids=None):
    if not cache_path or not os.path.exists(cache_path):
        return None
    try:
        with open(cache_path, "r", encoding="utf-8") as handle:
            payload = json.load(handle)
    except (OSError, json.JSONDecodeError) as exc:
        print(f"Ignoring invalid KNN-Ablation neighbor cache at {cache_path}: {exc}")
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
):
    prompt_ids = [_normalize_id(index) for index in prompt_ids]
    if len(prompt_ids) != len(set(prompt_ids)):
        raise ValueError("Duplicate prompt ids found in train dataset extra_info.index")
    effective_device = resolve_device(str(device_arg))
    effective_dtype = resolve_dtype(str(dtype_arg), effective_device)
    expected_metadata = dict(metadata)
    expected_metadata.update(
        {
            "model_path": str(model_path),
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

    try:
        from verl.utils.fs import copy_to_local

        model_path = copy_to_local(str(model_path))
    except Exception:
        model_path = str(model_path)

    embeddings = compute_layer_last_token_embeddings(
        texts=prompt_texts,
        model_path=model_path,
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


class KNNOnlySampler:
    def __init__(self, args, prompt_ids=None, neighbors=None, neighbor_sims=None, prompt_embeddings=None, neighbor_metadata=None):
        self.args = args
        self.real_batch_size = int(_cfg_get(_cfg_get(args, "data", {}), "train_batch_size", 1))
        cfg = _tasksampler_cfg(args)
        self.knn_k = int(_cfg_get(cfg, "knn_k", 64))
        self.knn_candidate_k = int(_cfg_get(cfg, "knn_candidate_k", 1024))
        self.knn_seed = int(_cfg_get(cfg, "knn_seed", _cfg_get(cfg, "explore_seed", 42)))
        self.sampler_step = 0
        self.rng = np.random.default_rng(self.knn_seed)
        if self.knn_k < 0:
            raise ValueError("tasksampler.knn_k must be non-negative")
        if self.knn_candidate_k < 0:
            raise ValueError("tasksampler.knn_candidate_k must be non-negative")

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
        self.last_selected_scored_flags = []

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

    def _raw_non_trivial_score(self, pred_acc):
        return float(1.0 - abs(float(pred_acc) - 0.5) * 2.0)

    def _batch_static_candidate_scores(self, candidate_indices, positions):
        score_map = {int(pos): None for pos in positions}
        for pos in positions:
            prompt_id = candidate_indices[pos]
            pred_acc = self._static_candidate_expected_acc(prompt_id)
            if pred_acc is None:
                continue
            score_map[int(pos)] = self._raw_non_trivial_score(pred_acc)
        return score_map

    def knn_explore_score(self, prompt_id):
        pred_acc = self.knn_expected_acc(prompt_id)
        if pred_acc is None:
            return None
        return self._raw_non_trivial_score(pred_acc)

    def _score_row(self, prompt_id, knn_score):
        score = 0.0 if knn_score is None else float(knn_score)
        scored = 0.0 if knn_score is None else 1.0
        return [score, scored, self.knn_zero_ratio(prompt_id)]

    def sample_batch(self, batch_candidates_dict):
        candidate_indices_raw = list(batch_candidates_dict["index"])
        candidate_indices = [_normalize_id(index) for index in candidate_indices_raw]
        candidate_count = len(candidate_indices)
        if self.real_batch_size > candidate_count:
            raise AssertionError("batch_size must be <= number of candidates")
        for prompt_id in candidate_indices:
            self._ensure_state(prompt_id)

        all_positions = list(range(candidate_count))
        score_by_pos = self._batch_static_candidate_scores(candidate_indices, all_positions)
        scored_positions = []
        unscored_positions = []
        for pos in all_positions:
            score = score_by_pos.get(pos)
            if score is None:
                unscored_positions.append(pos)
            else:
                scored_positions.append((pos, score))
        scored_positions.sort(key=lambda item: (-item[1], item[0]))
        self.rng.shuffle(unscored_positions)
        selected = [pos for pos, _score in scored_positions]
        selected.extend(unscored_positions)

        selected = selected[: self.real_batch_size]
        selected_scored_flags = [score_by_pos.get(pos) is not None for pos in selected]
        self.last_selected_scored_flags = selected_scored_flags
        sampled_batch = {key: _slice_value(value, selected) for key, value in batch_candidates_dict.items()}
        score_rows = [self._score_row(candidate_indices[pos], score_by_pos.get(pos)) for pos in selected]
        scores = torch.tensor(score_rows, dtype=torch.float32)
        selected_knn_scored = int(sum(1 for flag in selected_scored_flags if flag))
        selected_knn_unscored = int(len(selected_scored_flags) - selected_knn_scored)
        selected_scores = [float(score_by_pos[pos]) for pos in selected if score_by_pos.get(pos) is not None]
        score_mean = float(np.mean(selected_scores)) if selected_scores else -1.0
        score_min = float(np.min(selected_scores)) if selected_scores else -1.0
        score_max = float(np.max(selected_scores)) if selected_scores else -1.0
        self.last_sample_stats = {
            "candidate_count": candidate_count,
            "knn_scored_pool": len(scored_positions),
            "knn_unscored_pool": len(unscored_positions),
            "selected_knn_scored": selected_knn_scored,
            "selected_knn_unscored": selected_knn_unscored,
            "sampled_knn_score_mean": score_mean,
            "sampled_knn_score_min": score_min,
            "sampled_knn_score_max": score_max,
            "sampler_step": int(self.sampler_step),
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
        for prompt_id, success_rate in zip(indices, values):
            self._ensure_state(prompt_id)
            acc = _as_float(success_rate)
            self.acc_hat[prompt_id] = acc
            self.seen[prompt_id] += 1
            if 0.0 < acc < 1.0:
                self.valid[prompt_id] = True
        self.last_selected_scored_flags = []
        self.sampler_step += 1
        return None, None, None

    def compute_statistics(self, metrics):
        if not self.acc_hat:
            return metrics
        acc_values = np.array(list(self.acc_hat.values()), dtype=np.float32)
        seen_values = np.array(list(self.seen.values()), dtype=np.float32)
        valid_values = np.array(list(self.valid.values()), dtype=np.float32)
        zero_like = (acc_values == 0.0) | (acc_values == 1.0)
        metrics["tasksample_knn_ablation/acc_hat_mean"] = float(acc_values.mean())
        metrics["tasksample_knn_ablation/zero_like_ratio"] = float(zero_like.mean())
        metrics["tasksample_knn_ablation/valid_ratio"] = float(valid_values.mean())
        metrics["tasksample_knn_ablation/seen_mean"] = float(seen_values.mean())
        metrics["tasksample_knn_ablation/seen_max"] = float(seen_values.max())
        metrics["tasksample_knn_ablation/seen_min"] = float(seen_values.min())
        for key, value in self.last_sample_stats.items():
            if isinstance(value, (bool, np.bool_, int, np.integer)):
                metrics[f"tasksample_knn_ablation/{key}"] = int(value)
            else:
                metrics[f"tasksample_knn_ablation/{key}"] = float(value)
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
            "knn_k": self.knn_k,
            "knn_candidate_k": self.knn_candidate_k,
            "knn_seed": self.knn_seed,
            "sampler_step": self.sampler_step,
        }
        with open(os.path.join(save_path, SAMPLER_STATE_FILE), "w", encoding="utf-8") as handle:
            json.dump(payload, handle, ensure_ascii=False)

    def load(self, load_path):
        path = os.path.join(load_path, SAMPLER_STATE_FILE)
        if not os.path.exists(path):
            print(f"KNN-Ablation sampler state not found at {path}; starting from current state")
            return
        with open(path, "r", encoding="utf-8") as handle:
            payload = json.load(handle)
        self.acc_hat = {str(key): float(value) for key, value in payload.get("acc_hat", {}).items()}
        self.seen = {str(key): int(value) for key, value in payload.get("seen", {}).items()}
        self.valid = {str(key): bool(value) for key, value in payload.get("valid", {}).items()}
        self.sampler_step = int(payload.get("sampler_step", self.sampler_step))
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
        print(f"Successfully loaded KNN-Ablation sampler from {path}")


KNNExploreExploitSampler = KNNOnlySampler

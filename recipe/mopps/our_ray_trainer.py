# Source: baselines/MoPPS/recipe/ours/our_ray_trainer.py
# Public-release adaptation: renamed the public module from recipe.ours to recipe.mopps and added this source annotation
# Copyright 2024 Bytedance Ltd. and/or its affiliates
# Copyright 2023-2024 SGLang Team
# Copyright 2025 ModelBest Inc. and/or its affiliates
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""
FSDP PPO Trainer with Ray-based single controller.
This trainer supports model-agonistic model initialization with huggingface
"""

import os
import json
import sys
import time
import uuid
from collections import defaultdict
from copy import deepcopy
from pprint import pprint
from typing import Dict, Optional, Type

import numpy as np
import torch
from omegaconf import OmegaConf, open_dict
from scipy.stats import spearmanr, wilcoxon
from torch.utils.data import Dataset, Sampler
from torchdata.stateful_dataloader import StatefulDataLoader
from tqdm import tqdm

from verl.protocol import pad_dataproto_to_divisor, unpad_dataproto
from verl.single_controller.base import Worker
from verl.single_controller.ray import RayWorkerGroup
from verl.trainer.ppo.core_algos import agg_loss
from verl.trainer.ppo.metric_utils import (compute_data_metrics,
                                           compute_throughout_metrics,
                                           compute_timing_metrics,
                                           process_validation_metrics,
                                           reduce_metrics)

WorkerType = Type[Worker]

from verl import DataProto
from verl.trainer.ppo.ray_trainer import (AdvantageEstimator, RayPPOTrainer,
                                          ResourcePoolManager, Role, _timer,
                                          apply_kl_penalty, compute_advantage)
from verl.utils.checkpoint.checkpoint_manager import find_latest_ckpt_path


def compute_response_mask(data: DataProto):
    responses = data.batch["responses"]
    response_length = responses.size(1)
    attention_mask = data.batch["attention_mask"]
    return attention_mask[:, -response_length:]
def our_group_reward(batch, acc, task_sampler, batch_dict, metrics, sampled_acquisition_score=None):
    # Rejection sampling based on rewards
    # Group rewards by uid
    uids = batch.non_tensor_batch['uid']#bs*nrollout,
    # unique_uids = np.unique(uids)#bs,
    unique_uids = uids[np.sort(np.unique(uids, return_index=True)[1])]
    valid_mask = torch.ones(len(uids), dtype=torch.bool)
    solve_none = 0
    solve_all = 0
    uid_reward_list = []
    for uid in unique_uids:
        uid_mask = uids == uid
        # uid_rewards = reward_tensor[uid_mask].sum(-1)  # Sum rewards for each sequence (n_rollouts,)
        uid_rewards = torch.tensor(acc)[uid_mask]
        uid_reward_list.append(uid_rewards.sum()/len(uid_rewards)) # avg accuracy for a query
        uid_rewards = (uid_rewards >= 1).int()
        
        # Check if all rewards are 0 or all are 1 for this uid, i.e., for the question, no/all responses are correct
        if (uid_rewards.sum()/len(uid_rewards) == 0):
            valid_mask[uid_mask] = False
            solve_none += 1
        elif (uid_rewards.sum()/len(uid_rewards) == 1):
            valid_mask[uid_mask] = False
            solve_all += 1
    success_rate = torch.tensor(uid_reward_list)
    if task_sampler is not None:
        ts_loss, ts_recon_loss, ts_kl_loss = task_sampler.train(batch_dict, success_rate)
        if sampled_acquisition_score is not None:
            x = sampled_acquisition_score.squeeze().detach().numpy()
            y = (-success_rate).squeeze().detach().cpu().numpy()

            # Pearson
            metrics['tasksample/train_corr'] = np.corrcoef(x, y)[0, 1]
            spearman_corr, spearman_p = spearmanr(x, y)
            metrics['tasksample/train_spearman_corr'] = spearman_corr
            metrics['tasksample/train_spearman_p'] = spearman_p
            metrics['tasksample/sampler_loss'] = ts_loss
            metrics['tasksample/recon_loss'] = ts_recon_loss
            metrics['tasksample/kl_loss'] = ts_kl_loss
            metrics['tasksample/train_success_rate'] = success_rate.mean().item()
            metrics['tasksample/train_success_rate_min'] = success_rate.min().item()
            metrics['tasksample/train_success_rate_max'] = success_rate.max().item()
            metrics['tasksample/train_success_rate_std'] = success_rate.std().item()
            metrics['tasksample/sampled_acquisition_score'] = sampled_acquisition_score.mean().item()
            metrics['tasksample/sampled_acquisition_score_min'] = sampled_acquisition_score.min().item()
            metrics['tasksample/sampled_acquisition_score_max'] = sampled_acquisition_score.max().item()
            metrics['tasksample/sampled_acquisition_score_std'] = sampled_acquisition_score.std().item()

    metrics['batch/solve_none'] = solve_none
    metrics['batch/solve_all'] = solve_all
    return metrics

class OurRayPPOTrainer(RayPPOTrainer):
    """
    Note that this trainer runs on the driver process on a single CPU/GPU node.
    """

    # TODO: support each role have individual ray_worker_group_cls,
    # i.e., support different backend of different role
    def __init__(
        self,
        config,
        tokenizer,
        role_worker_mapping: dict[Role, WorkerType],
        resource_pool_manager: ResourcePoolManager,
        ray_worker_group_cls: RayWorkerGroup = RayWorkerGroup,
        processor=None,
        reward_fn=None,
        val_reward_fn=None,
        train_dataset: Optional[Dataset] = None,
        val_dataset: Optional[Dataset] = None,
        collate_fn=None,
        train_sampler: Optional[Sampler] = None,
    ):
        self.task_sampler = None
        self.train_dataset = None
        self._prompt_log_label = "MoPPS"
        self._dps_selected_counts = defaultdict(int)
        self._dps_selected_seen = set()
        self._dps_all_prompt_ids = None
        self._dps_index_warning_printed = False
        self._dps_usage_ids_warning_printed = False
        self._prompt_usage_counts_file = None
        super().__init__(config, tokenizer, role_worker_mapping, resource_pool_manager, ray_worker_group_cls, processor, reward_fn, val_reward_fn, train_dataset, val_dataset, collate_fn, train_sampler)
        #####task sampler###########
        self.task_sampler = None
        if self.config.tasksampler.framework != 0:
            from recipe.mopps.mopps import PosteriorSampler

            self.task_sampler = PosteriorSampler(args=self.config, total_num_samples=len(self.train_dataset), init=self.config.tasksampler.bandit_init, init_dir=self.config.tasksampler.bandit_init_dir)
            self.config.trainer.total_epochs = int(self.config.tasksampler.ts_ratio*self.config.trainer.total_epochs)
            default_bandit_load_dir = self.config.trainer.default_local_dir
            default_bandit_state_path = os.path.join(default_bandit_load_dir, "index_score.json")
            if os.path.isfile(default_bandit_state_path):
                self.task_sampler.load(default_bandit_load_dir)
            if self.config.tasksampler.bandit_load_dir != '':
                self.task_sampler.load(self.config.tasksampler.bandit_load_dir)
        ############################
        self._create_dataloader(train_dataset, val_dataset, collate_fn, train_sampler)

        self._init_prompt_usage_ids()
        self._init_prompt_log_files()

    def _get_prompt_indices(self, data):
        if isinstance(data, DataProto):
            if "index" not in data.non_tensor_batch:
                return []
            indices = data.non_tensor_batch["index"]
        else:
            if "index" not in data:
                return []
            indices = data["index"]

        if isinstance(indices, torch.Tensor):
            indices = indices.detach().cpu().tolist()
        elif isinstance(indices, np.ndarray):
            indices = indices.tolist()
        else:
            indices = list(indices)

        return [str(index) for index in indices]

    def _extract_prompt_id(self, extra_info):
        if isinstance(extra_info, dict):
            index = extra_info.get("index")
            return None if index is None else str(index)
        if isinstance(extra_info, str):
            try:
                parsed = json.loads(extra_info)
            except json.JSONDecodeError:
                return None
            return self._extract_prompt_id(parsed)
        if hasattr(extra_info, "as_py"):
            return self._extract_prompt_id(extra_info.as_py())
        return None

    def _dataset_column_names(self, dataframe):
        if dataframe is None:
            return []
        if hasattr(dataframe, "column_names"):
            return list(dataframe.column_names)
        if hasattr(dataframe, "columns"):
            return list(dataframe.columns)
        return []

    def _dataset_column_values(self, dataframe, column):
        values = dataframe[column]
        if hasattr(values, "tolist"):
            return values.tolist()
        return list(values)

    def _init_prompt_usage_ids(self):
        self._dps_all_prompt_ids = None
        if self.train_dataset is None:
            return

        prompt_ids = []
        dataframe = getattr(self.train_dataset, "dataframe", None)
        try:
            columns = self._dataset_column_names(dataframe)
            if dataframe is not None and "extra_info" in columns:
                for extra_info in self._dataset_column_values(dataframe, "extra_info"):
                    prompt_id = self._extract_prompt_id(extra_info)
                    if prompt_id is None:
                        prompt_ids = []
                        break
                    prompt_ids.append(prompt_id)
            elif dataframe is not None and "index" in columns:
                prompt_ids = [str(index) for index in self._dataset_column_values(dataframe, "index")]
        except Exception:
            prompt_ids = []

        if prompt_ids:
            self._dps_all_prompt_ids = list(dict.fromkeys(prompt_ids))

    def _init_prompt_log_files(self):
        experiment_name = self.config.trainer.get("experiment_name", None)
        suffix = str(experiment_name) if experiment_name else "prompt"
        output_dir = os.path.abspath(os.environ.get("OUTPUT_DIR", "outputs"))
        os.makedirs(output_dir, exist_ok=True)
        self._prompt_usage_counts_file = os.path.join(output_dir, f"{suffix}_prompt_usage_counts.jsonl")

    def _prompt_counts_snapshot(self):
        if self._dps_all_prompt_ids is not None:
            return {index: int(self._dps_selected_counts.get(index, 0)) for index in self._dps_all_prompt_ids}

        if not self._dps_usage_ids_warning_printed:
            self._log_with_tqdm(
                f"[{self._prompt_log_label} prompt-usage-counts] warning: failed to initialize all prompt ids; "
                "printing seen prompt ids only."
            )
            self._dps_usage_ids_warning_printed = True
        return {index: int(count) for index, count in self._dps_selected_counts.items()}

    def _append_jsonl(self, path, row):
        if path is None:
            return
        with open(path, "a", encoding="utf-8") as f:
            f.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")

    def _usage_row_step(self, row):
        try:
            return int(row.get("step"))
        except (TypeError, ValueError, AttributeError):
            return None

    def _read_prompt_usage_rows(self, path):
        rows = []
        has_bad_lines = False
        if not path or not os.path.exists(path):
            return rows, has_bad_lines

        with open(path, "r", encoding="utf-8", errors="replace") as handle:
            for line_number, line in enumerate(handle, start=1):
                line = line.strip()
                if not line:
                    continue
                try:
                    row = json.loads(line)
                except json.JSONDecodeError as exc:
                    has_bad_lines = True
                    self._log_with_tqdm(
                        f"[{self._prompt_log_label} prompt-usage-counts] warning: "
                        f"invalid JSON at {path}:{line_number}: {exc}"
                    )
                    continue
                if isinstance(row, dict):
                    rows.append(row)
                else:
                    has_bad_lines = True
                    self._log_with_tqdm(
                        f"[{self._prompt_log_label} prompt-usage-counts] warning: "
                        f"non-object JSON row at {path}:{line_number}"
                    )
        return rows, has_bad_lines

    def _find_resume_usage_row(self, rows, resume_step):
        selected_row = None
        selected_step = None
        for row in rows:
            step = self._usage_row_step(row)
            counts = row.get("counts") if isinstance(row, dict) else None
            if step is None or step > resume_step or not isinstance(counts, dict):
                continue
            selected_row = row
            selected_step = step
        return selected_row, selected_step

    def _restore_prompt_usage_counts(self, row):
        counts = row.get("counts") if isinstance(row, dict) else None
        if not isinstance(counts, dict):
            return False

        restored_counts = {}
        for index, count in counts.items():
            try:
                restored_counts[str(index)] = int(count)
            except (TypeError, ValueError):
                self._log_with_tqdm(
                    f"[{self._prompt_log_label} prompt-usage-counts] warning: "
                    f"skipping invalid count for prompt {index!r}: {count!r}"
                )
        self._dps_selected_counts = defaultdict(int, restored_counts)
        self._dps_selected_seen = {index for index, count in restored_counts.items() if count > 0}
        return True

    def _truncate_prompt_usage_rows(self, rows, resume_step):
        kept_rows = []
        for row in rows:
            step = self._usage_row_step(row)
            if step is not None and step <= resume_step:
                kept_rows.append(row)
        return kept_rows

    def _write_prompt_usage_rows_atomic(self, path, rows):
        temp_path = f"{path}.{os.getpid()}.tmp"
        try:
            with open(temp_path, "w", encoding="utf-8") as handle:
                for row in rows:
                    handle.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")
                handle.flush()
                os.fsync(handle.fileno())
            os.replace(temp_path, path)
        finally:
            if os.path.exists(temp_path):
                os.remove(temp_path)

    def _restore_prompt_usage_for_resume(self, resume_step):
        path = self._prompt_usage_counts_file
        if not path:
            return
        if not os.path.exists(path):
            self._log_with_tqdm(
                f"[{self._prompt_log_label} prompt-usage-counts] warning: "
                f"usage file not found for resume: {path}"
            )
            return

        rows, has_bad_lines = self._read_prompt_usage_rows(path)
        selected_row, selected_step = self._find_resume_usage_row(rows, int(resume_step))
        if selected_row is None:
            self._log_with_tqdm(
                f"[{self._prompt_log_label} prompt-usage-counts] warning: "
                f"no valid counts row with step<={resume_step} in {path}; starting usage counts from zero"
            )
        else:
            self._restore_prompt_usage_counts(selected_row)
            if selected_step == int(resume_step):
                self._log_with_tqdm(
                    f"[{self._prompt_log_label} prompt-usage-counts] restored counts from step {selected_step}"
                )
            else:
                self._log_with_tqdm(
                    f"[{self._prompt_log_label} prompt-usage-counts] warning: "
                    f"no exact counts row for step {resume_step}; restored latest step<={resume_step}: {selected_step}"
                )

        if has_bad_lines:
            self._log_with_tqdm(
                f"[{self._prompt_log_label} prompt-usage-counts] warning: "
                f"not truncating {path} because it contains invalid rows"
            )
            return

        kept_rows = self._truncate_prompt_usage_rows(rows, int(resume_step))
        if len(kept_rows) != len(rows):
            self._write_prompt_usage_rows_atomic(path, kept_rows)
            self._log_with_tqdm(
                f"[{self._prompt_log_label} prompt-usage-counts] truncated usage file to step<={resume_step}: {path}"
            )

    def _short_prompt_id(self, prompt_id, limit=8):
        text = str(prompt_id)
        return text if len(text) <= limit else f"{text[:limit]}..."

    def _top_prompt_counts(self, counts, limit=3, shorten=False):
        items = sorted(counts.items(), key=lambda item: (-int(item[1]), str(item[0])))[:limit]
        if shorten:
            return [[self._short_prompt_id(index), int(count)] for index, count in items]
        return [[str(index), int(count)] for index, count in items]

    def _prompt_total_denominator(self):
        if self._dps_all_prompt_ids is not None:
            return len(self._dps_all_prompt_ids)
        return None

    def _write_prompt_usage_counts(self, source, new_selected, unique_selected_ids):
        counts = self._prompt_counts_snapshot()
        selected_count_values = np.array(list(self._dps_selected_counts.values()), dtype=np.int64) if self._dps_selected_counts else np.array([], dtype=np.int64)
        all_count_values = np.array(list(counts.values()), dtype=np.int64) if counts else np.array([], dtype=np.int64)
        total_prompts = self._prompt_total_denominator()
        seen = len(self._dps_selected_seen)
        seen_ratio = seen / total_prompts if total_prompts else None
        new_ratio = len(new_selected) / len(unique_selected_ids) if unique_selected_ids else 0.0
        count_p95 = float(np.percentile(selected_count_values, 95)) if len(selected_count_values) > 0 else 0.0
        count_max = int(selected_count_values.max()) if len(selected_count_values) > 0 else 0
        nonzero = int(np.count_nonzero(all_count_values)) if len(all_count_values) > 0 else 0
        top_counts = self._top_prompt_counts(counts, limit=3)
        top_counts_preview = self._top_prompt_counts(counts, limit=3, shorten=True)

        row = {
            "method": self._prompt_log_label,
            "step": int(self.global_steps),
            "source": source,
            "total_prompts": int(total_prompts) if total_prompts is not None else None,
            "seen": int(seen),
            "new": int(len(new_selected)),
            "batch_unique": int(len(unique_selected_ids)),
            "nonzero": nonzero,
            "count_p95": count_p95,
            "count_max": count_max,
            "top_counts": top_counts,
            "counts": counts,
        }
        self._append_jsonl(self._prompt_usage_counts_file, row)
        seen_denominator = str(total_prompts) if total_prompts is not None else "unknown"
        seen_percent = f"{seen_ratio:.2%}" if seen_ratio is not None else "N/A"

        self._log_with_tqdm(
            f"[{self._prompt_log_label} prompt-selection] step={self.global_steps} "
            + (f"source={source} " if source is not None else "")
            + f"seen={seen}/{seen_denominator} ({seen_percent}) "
            f"new={len(new_selected)}/{len(unique_selected_ids)} ({new_ratio:.2%}) "
            f"count_p95={count_p95:.1f} "
            f"count_max={count_max} "
            f"nonzero={nonzero} "
            f"top_counts={json.dumps(top_counts_preview, ensure_ascii=False, separators=(',', ':'))} "
            f"counts_file={os.path.relpath(self._prompt_usage_counts_file)}"
        )

    def _log_with_tqdm(self, message):
        tqdm.write(message, file=sys.stderr)

    def _print_dps_selection_debug(self, data, source=None):
        selected_ids = self._get_prompt_indices(data)
        if len(selected_ids) == 0:
            return

        unique_selected_ids = list(dict.fromkeys(selected_ids))
        if len(unique_selected_ids) == 1 and len(selected_ids) > 1 and not self._dps_index_warning_printed:
            self._log_with_tqdm(
                f"[{self._prompt_log_label} prompt-selection] warning: all selected prompts have the same index; "
                "coverage stats require stable unique prompt indices."
            )
            self._dps_index_warning_printed = True

        new_selected = [index for index in unique_selected_ids if index not in self._dps_selected_seen]
        for index in unique_selected_ids:
            self._dps_selected_counts[index] += 1
            self._dps_selected_seen.add(index)

        self._write_prompt_usage_counts(source=source, new_selected=new_selected, unique_selected_ids=unique_selected_ids)

    def _print_per_prompt_accuracy_debug(self, reward_tensor, source=None):
        n_rollout = self.config.actor_rollout_ref.rollout.n
        seq_scores = reward_tensor.sum(-1).detach()

        if n_rollout > 1 and seq_scores.shape[0] % n_rollout == 0:
            n_prompts = seq_scores.shape[0] // n_rollout
            per_prompt_acc = (seq_scores.view(n_prompts, n_rollout) > 0).float().mean(dim=1)
            acc_list = [round(float(acc), 6) for acc in per_prompt_acc.detach().cpu().tolist()]
            non_trivial = int(((per_prompt_acc > 0) & (per_prompt_acc < 1)).sum().item())
            medium_low, medium_high = 0.3, 0.7
            medium = int(((per_prompt_acc >= medium_low) & (per_prompt_acc <= medium_high)).sum().item())
            zero = int((per_prompt_acc == 0).sum().item())
            one = int((per_prompt_acc == 1).sum().item())
            mean_acc = float(per_prompt_acc.mean().item()) if n_prompts > 0 else 0.0

            self._log_with_tqdm(
                f"[{self._prompt_log_label} prompt-accuracy] step={self.global_steps} "
                + (f"source={source} " if source is not None else "")
                + f"prompts={n_prompts} "
                f"mean={mean_acc:.3f} "
                f"non_trivial={non_trivial}/{n_prompts} "
                f"medium[{medium_low}-{medium_high}]={medium}/{n_prompts}, "
                f"zero={zero}/{n_prompts} "
                f"one={one}/{n_prompts} "
                f"acc_list={json.dumps(acc_list, separators=(',', ':'))}"
            )
        else:
            score_list = [round(float(score), 3) for score in seq_scores.detach().cpu().tolist()]
            self._log_with_tqdm(
                f"[{self._prompt_log_label} prompt-accuracy] step={self.global_steps} "
                + (f"source={source} " if source is not None else "")
                + f"n_rollout={n_rollout} total={seq_scores.shape[0]} divisible=False "
                f"score_list={json.dumps(score_list, separators=(',', ':'))}"
            )

    def _create_dataloader(self, train_dataset, val_dataset, collate_fn, train_sampler):
        """
        Creates the train and validation dataloaders.
        """
        # TODO: we have to make sure the batch size is divisible by the dp size
        from verl.trainer.main_ppo import create_rl_dataset, create_rl_sampler

        if train_dataset is None and self.train_dataset is None:
            train_dataset = create_rl_dataset(self.config.data.train_files, self.config.data, self.tokenizer, self.processor)
        elif self.train_dataset is not None:
            train_dataset = self.train_dataset
        if val_dataset is None:
            val_dataset = create_rl_dataset(self.config.data.val_files, self.config.data, self.tokenizer, self.processor)
        self.train_dataset, self.val_dataset = train_dataset, val_dataset

        if train_sampler is None:
            train_sampler = create_rl_sampler(self.config.data, self.train_dataset)
        self.train_sampler = train_sampler
        if collate_fn is None:
            from verl.utils.dataset.rl_dataset import \
                collate_fn as default_collate_fn

            collate_fn = default_collate_fn
        self.collate_fn = collate_fn
        if self.task_sampler is not None:
            train_batch_size = min(int(self.config.tasksampler.ts_ratio * self.config.data.get("gen_batch_size", self.config.data.train_batch_size)), int(len(train_dataset)))
        else:
            train_batch_size = self.config.data.get("gen_batch_size", self.config.data.train_batch_size)
        self.train_batch_size = train_batch_size

        self.train_dataloader = StatefulDataLoader(
            dataset=self.train_dataset,
            batch_size=self.train_batch_size,
            num_workers=self.config.data.get("dataloader_num_workers", 8),
            drop_last=True,
            collate_fn=self.collate_fn,
            sampler=self.train_sampler,
        )

        val_batch_size = self.config.data.val_batch_size  # Prefer config value if set
        if val_batch_size is None:
            val_batch_size = len(self.val_dataset)

        self.val_dataloader = StatefulDataLoader(
            dataset=self.val_dataset,
            batch_size=val_batch_size,
            num_workers=self.config.data.get("dataloader_num_workers", 8),
            shuffle=False,
            drop_last=False,
            collate_fn=collate_fn,
        )

        assert len(self.train_dataloader) >= 1, "Train dataloader is empty!"
        assert len(self.val_dataloader) >= 1, "Validation dataloader is empty!"

        print(f"Size of train dataloader: {len(self.train_dataloader)}, Size of val dataloader: {len(self.val_dataloader)}")

        total_training_steps = len(self.train_dataloader) * self.config.trainer.total_epochs

        if self.config.trainer.total_training_steps is not None:
            total_training_steps = self.config.trainer.total_training_steps

        self.total_training_steps = total_training_steps
        print(f"Total training steps: {self.total_training_steps}")

        try:
            OmegaConf.set_struct(self.config, True)
            with open_dict(self.config):
                if OmegaConf.select(self.config, "actor_rollout_ref.actor.optim"):
                    self.config.actor_rollout_ref.actor.optim.total_training_steps = total_training_steps
                if OmegaConf.select(self.config, "critic.optim"):
                    self.config.critic.optim.total_training_steps = total_training_steps
        except Exception as e:
            print(f"Warning: Could not set total_training_steps in config. Structure missing? Error: {e}")

    def _save_checkpoint(self):
        # path: given_path + `/global_step_{global_steps}` + `/actor`
        local_global_step_folder = os.path.join(self.config.trainer.default_local_dir, f"global_step_{self.global_steps}")

        print(f"local_global_step_folder: {local_global_step_folder}")
        actor_local_path = os.path.join(local_global_step_folder, "actor")

        actor_remote_path = None if self.config.trainer.default_hdfs_dir is None else os.path.join(self.config.trainer.default_hdfs_dir, f"global_step_{self.global_steps}", "actor")

        remove_previous_ckpt_in_save = self.config.trainer.get("remove_previous_ckpt_in_save", False)
        if remove_previous_ckpt_in_save:
            print("Warning: remove_previous_ckpt_in_save is deprecated," + " set max_actor_ckpt_to_keep=1 and max_critic_ckpt_to_keep=1 instead")
        max_actor_ckpt_to_keep = self.config.trainer.get("max_actor_ckpt_to_keep", None) if not remove_previous_ckpt_in_save else 1
        max_critic_ckpt_to_keep = self.config.trainer.get("max_critic_ckpt_to_keep", None) if not remove_previous_ckpt_in_save else 1

        self.actor_rollout_wg.save_checkpoint(actor_local_path, actor_remote_path, self.global_steps, max_ckpt_to_keep=max_actor_ckpt_to_keep)

        if self.use_critic:
            critic_local_path = os.path.join(local_global_step_folder, "critic")
            critic_remote_path = None if self.config.trainer.default_hdfs_dir is None else os.path.join(self.config.trainer.default_hdfs_dir, f"global_step_{self.global_steps}", "critic")
            self.critic_wg.save_checkpoint(critic_local_path, critic_remote_path, self.global_steps, max_ckpt_to_keep=max_critic_ckpt_to_keep)

        # save dataloader
        dataloader_local_path = os.path.join(local_global_step_folder, "data.pt")
        dataloader_state_dict = self.train_dataloader.state_dict()
        torch.save(dataloader_state_dict, dataloader_local_path)

        # latest checkpointed iteration tracker (for atomic usage)
        local_latest_checkpointed_iteration = os.path.join(self.config.trainer.default_local_dir, "latest_checkpointed_iteration.txt")
        with open(local_latest_checkpointed_iteration, "w") as f:
            f.write(str(self.global_steps))

        if self.task_sampler is not None:
            self.task_sampler.save(actor_local_path)
    
    def _load_checkpoint(self):
        resume_mode = self.config.trainer.resume_mode
        if resume_mode == "disable":
            return 0

        # load from hdfs
        if self.config.trainer.default_hdfs_dir is not None:
            raise NotImplementedError("load from hdfs is not implemented yet")
        else:
            checkpoint_folder = self.config.trainer.default_local_dir  # TODO: check path
            if not os.path.isabs(checkpoint_folder):
                working_dir = os.getcwd()
                checkpoint_folder = os.path.join(working_dir, checkpoint_folder)
            global_step_folder = find_latest_ckpt_path(checkpoint_folder)  # None if no latest

        # find global_step_folder
        if resume_mode == "auto":
            if global_step_folder is None:
                print(f"[MoPPS checkpoint] resume_mode=auto; no checkpoint found in {checkpoint_folder}; training from scratch")
                return 0
        else:
            if resume_mode == "resume_path":
                assert isinstance(self.config.trainer.resume_from_path, str), "resume ckpt must be str type"
                assert "global_step_" in self.config.trainer.resume_from_path, "resume ckpt must specify the global_steps"
                global_step_folder = self.config.trainer.resume_from_path
                if not os.path.isabs(global_step_folder):
                    working_dir = os.getcwd()
                    global_step_folder = os.path.join(working_dir, global_step_folder)
        # set global step
        self.global_steps = int(global_step_folder.split("global_step_")[-1])

        actor_path = os.path.join(global_step_folder, "actor")
        critic_path = os.path.join(global_step_folder, "critic")
        dataloader_local_path = os.path.join(global_step_folder, "data.pt")
        sampler_state_path = os.path.join(actor_path, "index_score.json")

        print(f"[MoPPS checkpoint] resume_mode={resume_mode} step={self.global_steps}")
        print(f"[MoPPS checkpoint] checkpoint_dir={global_step_folder}")
        print(f"[MoPPS checkpoint] actor_state={actor_path}")
        print(f"[MoPPS checkpoint] critic_state={critic_path}")
        print(f"[MoPPS checkpoint] dataloader_state={dataloader_local_path}")
        print(f"[MoPPS checkpoint] sampler_state={sampler_state_path}")
        print(f"[MoPPS checkpoint] prompt_usage_state={self._prompt_usage_counts_file}")

        sampler_status = "not required"
        if self.config.tasksampler.framework == 4 or self.config.tasksampler.framework == 5:
            if self.task_sampler is None:
                raise RuntimeError(
                    "[MoPPS checkpoint] cannot resume because the task sampler is not initialized; "
                    f"expected sampler state at {sampler_state_path}"
                )
            if not self.task_sampler.load(actor_path):
                raise RuntimeError(
                    "[MoPPS checkpoint] failed to restore task sampler state from "
                    f"{sampler_state_path}; checkpoint resume aborted"
                )
            sampler_status = "restored"

        # load actor
        self.actor_rollout_wg.load_checkpoint(actor_path, del_local_after_load=self.config.trainer.del_local_ckpt_after_load)
        # load critic
        if self.use_critic:
            self.critic_wg.load_checkpoint(critic_path, del_local_after_load=self.config.trainer.del_local_ckpt_after_load)

        # load dataloader,
        # TODO: from remote not implemented yet
        dataloader_status = "missing"
        if os.path.exists(dataloader_local_path):
            dataloader_state_dict = torch.load(dataloader_local_path, weights_only=False)
            self.train_dataloader.load_state_dict(dataloader_state_dict)
            dataloader_status = "restored"
        else:
            print(f"Warning: No dataloader state found at {dataloader_local_path}, will start from scratch")

        self._restore_prompt_usage_for_resume(self.global_steps)
        critic_status = "restored" if self.use_critic else "not enabled"
        print(
            f"[MoPPS checkpoint] restore complete: mode={resume_mode} step={self.global_steps} "
            f"actor=restored critic={critic_status} dataloader={dataloader_status} "
            f"sampler={sampler_status} prompt_usage=checked"
        )

    def fit(self):
        """
        The training loop of PPO.
        The driver process only need to call the compute functions of the worker group through RPC
        to construct the PPO dataflow.
        The light-weight advantage computation is done on the driver process.
        """
        from omegaconf import OmegaConf

        from verl.utils.tracking import Tracking

        logger = Tracking(
            project_name=self.config.trainer.project_name,
            experiment_name=self.config.trainer.experiment_name,
            default_backend=self.config.trainer.logger,
            config=OmegaConf.to_container(self.config, resolve=True),
        )

        self.global_steps = 0

        # load checkpoint before doing anything
        self._load_checkpoint()

        # perform validation before training
        # currently, we only support validation using the reward_function.
        if self.val_reward_fn is not None and self.config.trainer.get("val_before_train", True):
            val_metrics = self._validate()
            test_score = None
            for key in val_metrics.keys():
                if test_score is None and 'reward/mean@' in key:
                    test_score = val_metrics[key]
                if 'acc/mean@' in key:
                    test_score = val_metrics[key]
            val_metrics['val/test_score/'] = test_score
            assert val_metrics, f"{val_metrics=}"
            pprint(f"Initial validation metrics: {val_metrics}")
            logger.log(data=val_metrics, step=self.global_steps)
            if self.config.trainer.get("val_only", False):
                return

        # add tqdm
        progress_bar = tqdm(
            total=self.total_training_steps,
            initial=self.global_steps,
            desc="Training Progress",
            disable=False,
        )

        # we start from step 1
        self.global_steps += 1
        last_val_metrics = None

        timing_raw = defaultdict(float)
        batch = None
        num_prompt_in_batch = 0
        num_gen_batches = 0
        for epoch in range(self.config.trainer.total_epochs):
                
            for batch_dict in self.train_dataloader:
                prompt_debug_source = None
                if self.task_sampler is not None:
                    batch_dict, sampled_acquisition_score = self.task_sampler.sample_batch(batch_dict)
                    prompt_debug_source = "mopps-selected"
                    if not self.config.algorithm.filter_groups.enable:
                        self._print_dps_selection_debug(batch_dict, source=prompt_debug_source)
                elif not self.config.algorithm.filter_groups.enable:
                    prompt_debug_source = "batch"
                    self._print_dps_selection_debug(batch_dict, source=prompt_debug_source)
                metrics = {}

                new_batch: DataProto = DataProto.from_single_dict(batch_dict)
                num_gen_batches += 1
                # pop those keys for generation
                batch_keys_to_pop = ["input_ids", "attention_mask", "position_ids"]
                non_tensor_batch_keys_to_pop = ["raw_prompt_ids"]
                if "multi_modal_inputs" in new_batch.non_tensor_batch:
                    non_tensor_batch_keys_to_pop.extend(["multi_modal_data", "multi_modal_inputs"])
                if "raw_prompt" in new_batch.non_tensor_batch:
                    non_tensor_batch_keys_to_pop.append("raw_prompt")
                if "tools_kwargs" in new_batch.non_tensor_batch:
                    non_tensor_batch_keys_to_pop.append("tools_kwargs")
                gen_batch = new_batch.pop(
                    batch_keys=batch_keys_to_pop,
                    non_tensor_batch_keys=non_tensor_batch_keys_to_pop,
                )

                is_last_step = self.global_steps >= self.total_training_steps

                with _timer("step", timing_raw):
                    # generate a batch
                    start_time = time.time()
                    with _timer("gen", timing_raw):
                        gen_batch_output = self.actor_rollout_wg.generate_sequences(gen_batch)

                    if self.config.algorithm.adv_estimator == AdvantageEstimator.REMAX:
                        with _timer("gen_max", timing_raw):
                            gen_baseline_batch = deepcopy(gen_batch)
                            gen_baseline_batch.meta_info["do_sample"] = False
                            gen_baseline_output = self.actor_rollout_wg.generate_sequences(gen_baseline_batch)

                            new_batch = new_batch.union(gen_baseline_output)
                            reward_baseline_tensor = self.reward_fn(new_batch)
                            reward_baseline_tensor = reward_baseline_tensor.sum(dim=-1)

                            new_batch.pop(batch_keys=list(gen_baseline_output.batch.keys()))

                            new_batch.batch["reward_baselines"] = reward_baseline_tensor

                            del gen_baseline_batch, gen_baseline_output

                    new_batch.non_tensor_batch["uid"] = np.array([str(uuid.uuid4()) for _ in range(len(new_batch.batch))], dtype=object)
                    # repeat to align with repeated responses in rollout
                    new_batch = new_batch.repeat(repeat_times=self.config.actor_rollout_ref.rollout.n, interleave=True)
                    new_batch = new_batch.union(gen_batch_output)

                    with _timer("reward", timing_raw):
                        # compute scores. Support both model and function-based.
                        # We first compute the scores using reward model. Then, we call reward_fn to combine
                        # the results from reward model and rule-based results.
                        if self.use_rm:
                            # we first compute reward model score
                            reward_tensor = self.rm_wg.compute_rm_score(new_batch)
                            new_batch = new_batch.union(reward_tensor)

                        # we combine with rule-based rm
                        reward_extra_infos_dict: dict[str, list]
                        try:
                            reward_result = self.reward_fn(new_batch, return_dict=True)
                            reward_tensor = reward_result["reward_tensor"]
                            reward_extra_infos_dict = reward_result["reward_extra_info"]
                        except Exception as e:
                            print(f"Error in reward_fn: {e}")
                            reward_tensor = self.reward_fn(new_batch)
                            reward_extra_infos_dict = {}

                        new_batch.batch["token_level_scores"] = reward_tensor

                        if reward_extra_infos_dict:
                            new_batch.non_tensor_batch.update({k: np.array(v) for k, v in reward_extra_infos_dict.items()})
                        
                        ##############
                        if self.config.tasksampler.bandit_metric == 'acc':
                            acc = torch.tensor(reward_extra_infos_dict['acc'] if 'acc' in reward_extra_infos_dict.keys() else reward_tensor)
                            acc = (acc >= 1).int()  # convert to binary accuracy
                        else:
                            acc = torch.tensor(reward_tensor)
                        metrics = our_group_reward(
                            batch=new_batch,
                            acc=acc,
                            task_sampler=self.task_sampler,
                            batch_dict=batch_dict,
                            metrics=metrics,
                            sampled_acquisition_score=sampled_acquisition_score if self.task_sampler is not None else None,
                        )
                        if prompt_debug_source is not None and not self.config.algorithm.filter_groups.enable:
                            self._print_per_prompt_accuracy_debug(reward_tensor, source=prompt_debug_source)
                        #############

                        # compute rewards. apply_kl_penalty if available
                        if self.config.algorithm.use_kl_in_reward:
                            new_batch, kl_metrics = apply_kl_penalty(new_batch, kl_ctrl=self.kl_ctrl_in_reward, kl_penalty=self.config.algorithm.kl_penalty)
                            metrics.update(kl_metrics)  # TODO: This will be cleared if we use multiple genenration batches
                        else:
                            new_batch.batch["token_level_rewards"] = new_batch.batch["token_level_scores"]

                    if not self.config.algorithm.filter_groups.enable:
                        batch = new_batch
                    else:  # NOTE: When prompts after filtering is less than train batch size,
                        # we skip to the next generation batch
                        metric_name = self.config.algorithm.filter_groups.metric
                        if metric_name == "seq_final_reward":
                            # Turn to numpy for easier filtering
                            new_batch.non_tensor_batch["seq_final_reward"] = new_batch.batch["token_level_rewards"].sum(dim=-1).numpy()
                        elif metric_name == "seq_reward":
                            new_batch.non_tensor_batch["seq_reward"] = new_batch.batch["token_level_scores"].sum(dim=-1).numpy()

                        # Collect the sequence reward for each trajectory
                        prompt_uid2metric_vals = defaultdict(list)
                        for uid, metric_val in zip(new_batch.non_tensor_batch["uid"], new_batch.non_tensor_batch[metric_name]):
                            prompt_uid2metric_vals[uid].append(metric_val)

                        prompt_uid2metric_std = {}
                        for prompt_uid, metric_vals in prompt_uid2metric_vals.items():
                            prompt_uid2metric_std[prompt_uid] = np.std(metric_vals)

                        if self.config.algorithm.filter_groups.filter_min == 0 and self.config.algorithm.filter_groups.filter_max == 1:
                            kept_prompt_uids = [uid for uid, std in prompt_uid2metric_std.items() if std > 0 or len(prompt_uid2metric_vals[uid]) == 1]
                        else:
                            kept_prompt_uids = [uid for uid, val in prompt_uid2metric_vals.items() if self.config.algorithm.filter_groups.filter_min <= np.mean(val) <= self.config.algorithm.filter_groups.filter_max]
                        num_prompt_in_batch += len(kept_prompt_uids)

                        kept_traj_idxs = []
                        for idx, traj_from_prompt_uid in enumerate(new_batch.non_tensor_batch["uid"]):
                            if traj_from_prompt_uid in kept_prompt_uids:
                                kept_traj_idxs.append(idx)

                        new_batch = new_batch[kept_traj_idxs]
                        batch = new_batch if batch is None else DataProto.concat([batch, new_batch])

                        prompt_bsz = self.config.data.train_batch_size
                        if num_prompt_in_batch < prompt_bsz:
                            print(f"{num_prompt_in_batch=} < {prompt_bsz=}")
                            max_num_gen_batches = self.config.algorithm.filter_groups.max_num_gen_batches
                            if max_num_gen_batches <= 0 or num_gen_batches < max_num_gen_batches:
                                print(f"{num_gen_batches=}. Keep generating...")
                                continue
                            else:
                                batch = DataProto.concat([batch, new_batch])
                                traj_bsz = self.config.data.train_batch_size * self.config.actor_rollout_ref.rollout.n
                                batch = batch[:traj_bsz]
                                # raise ValueError(f"{num_gen_batches=} >= {max_num_gen_batches=}." + " Generated too many. Please check if your data are too difficult." + " You could also try set max_num_gen_batches=0 to enable endless trials.")
                        else:
                            # Align the batch
                            traj_bsz = self.config.data.train_batch_size * self.config.actor_rollout_ref.rollout.n
                            batch = batch[:traj_bsz]

                    if self.config.algorithm.filter_groups.enable:
                        final_source = "filter-final" if prompt_debug_source is None else f"{prompt_debug_source}-final"
                        self._print_dps_selection_debug(batch, source=final_source)
                        self._print_per_prompt_accuracy_debug(batch.batch["token_level_scores"], source=final_source)

                    # balance the number of valid tokens on each dp rank.
                    # Note that this breaks the order of data inside the batch.
                    # Please take care when you implement group based adv computation such as GRPO and rloo
                    batch.batch["response_mask"] = compute_response_mask(batch)
                    if self.config.trainer.balance_batch:
                        self._balance_batch(batch, metrics=metrics)
                        

                    # compute global_valid tokens
                    batch.meta_info["global_token_num"] = torch.sum(batch.batch["attention_mask"], dim=-1).tolist()

                    # recompute old_log_probs
                    with _timer("old_log_prob", timing_raw):
                        old_log_prob = self.actor_rollout_wg.compute_log_prob(batch)
                        entropys = old_log_prob.batch["entropys"]
                        response_masks = batch.batch["response_mask"]
                        loss_agg_mode = self.config.actor_rollout_ref.actor.loss_agg_mode
                        entropy_loss = agg_loss(loss_mat=entropys, loss_mask=response_masks, loss_agg_mode=loss_agg_mode)
                        old_log_prob_metrics = {"actor/entropy_loss": entropy_loss.detach().item()}
                        metrics.update(old_log_prob_metrics)
                        old_log_prob.batch.pop("entropys")
                        batch = batch.union(old_log_prob)

                    if self.use_reference_policy:
                        # compute reference log_prob
                        with _timer("ref", timing_raw):
                            ref_log_prob = self.ref_policy_wg.compute_ref_log_prob(batch)
                            batch = batch.union(ref_log_prob)

                    # compute values
                    if self.use_critic:
                        with _timer("values", timing_raw):
                            values = self.critic_wg.compute_values(batch)
                            batch = batch.union(values)

                    with _timer("adv", timing_raw):
                        # compute advantages, executed on the driver process
                        norm_adv_by_std_in_grpo = self.config.algorithm.get("norm_adv_by_std_in_grpo", True)
                        batch = compute_advantage(
                            batch,
                            adv_estimator=self.config.algorithm.adv_estimator,
                            gamma=self.config.algorithm.gamma,
                            lam=self.config.algorithm.lam,
                            num_repeat=self.config.actor_rollout_ref.rollout.n,
                            norm_adv_by_std_in_grpo=norm_adv_by_std_in_grpo,
                        )

                    # update critic
                    if self.use_critic:
                        with _timer("update_critic", timing_raw):
                            critic_output = self.critic_wg.update_critic(batch)
                        critic_output_metrics = reduce_metrics(critic_output.meta_info["metrics"])
                        metrics.update(critic_output_metrics)

                    # implement critic warmup
                    if self.config.trainer.critic_warmup <= self.global_steps:
                        # update actor
                        with _timer("update_actor", timing_raw):
                            actor_output = self.actor_rollout_wg.update_actor(batch)
                        actor_output_metrics = reduce_metrics(actor_output.meta_info["metrics"])
                        metrics.update(actor_output_metrics)

                    # validate
                    if self.val_reward_fn is not None and self.config.trainer.test_freq > 0 and (is_last_step or self.global_steps % self.config.trainer.test_freq == 0):
                        with _timer("testing", timing_raw):
                            val_metrics: dict = self._validate()
                            test_score = None
                            for key in val_metrics.keys():
                                if test_score is None and 'reward/mean@' in key:
                                    test_score = val_metrics[key]
                                if 'acc/mean@' in key:
                                    test_score = val_metrics[key]
                            val_metrics['val/test_score/'] = test_score
                            if is_last_step:
                                last_val_metrics = val_metrics
                        metrics.update(val_metrics)

                    if self.config.trainer.save_freq > 0 and (is_last_step or self.global_steps % self.config.trainer.save_freq == 0):
                        with _timer("save_checkpoint", timing_raw):
                            self._save_checkpoint()

                # training metrics
                metrics.update(
                    {
                        "training/global_step": self.global_steps,
                        "training/epoch": epoch,
                    }
                )
                # collect metrics
                metrics.update(compute_data_metrics(batch=batch, use_critic=self.use_critic))
                metrics.update(compute_timing_metrics(batch=batch, timing_raw=timing_raw))
                # TODO: implement actual tflpo and theoretical tflpo
                n_gpus = self.resource_pool_manager.get_n_gpus()
                metrics.update(compute_throughout_metrics(batch=batch, timing_raw=timing_raw, n_gpus=n_gpus))
                timing_raw = defaultdict(float)  # clear timing

                metrics["train/num_gen_batches"] = num_gen_batches
                batch = None
                num_prompt_in_batch = 0
                num_gen_batches = 0

                # TODO: make a canonical logger that supports various backend
                logger.log(data=metrics, step=self.global_steps)

                if is_last_step:
                    pprint(f"Final validation metrics: {last_val_metrics}")
                    progress_bar.close()
                    return

                progress_bar.update(1)
                self.global_steps += 1

    def _validate(self):
        data_source_lst = []
        reward_extra_infos_dict: dict[str, list] = defaultdict(list)

        # Lists to collect samples for the table
        sample_inputs = []
        sample_outputs = []
        sample_scores = []

        for test_data in self.val_dataloader:
            test_batch = DataProto.from_single_dict(test_data)

            # repeat test batch
            test_batch = test_batch.repeat(repeat_times=self.config.actor_rollout_ref.rollout.val_kwargs.n, interleave=True)

            # we only do validation on rule-based rm
            if self.config.reward_model.enable and test_batch[0].non_tensor_batch["reward_model"]["style"] == "model":
                return {}

            # Store original inputs
            input_ids = test_batch.batch["input_ids"]
            # TODO: Can we keep special tokens except for padding tokens?
            input_texts = [self.tokenizer.decode(ids, skip_special_tokens=True) for ids in input_ids]

            batch_keys_to_pop = ["input_ids", "attention_mask", "position_ids"]
            non_tensor_batch_keys_to_pop = ["raw_prompt_ids"]
            if "multi_modal_inputs" in test_batch.non_tensor_batch:
                input_texts_img = []
                for id,text in enumerate(input_texts):
                    input_texts_img.append(text + str(test_batch.non_tensor_batch["multi_modal_data"][id]['image'][0]))
                input_texts = input_texts_img
                non_tensor_batch_keys_to_pop.extend(["multi_modal_data", "multi_modal_inputs"])
            if "raw_prompt" in test_batch.non_tensor_batch:
                non_tensor_batch_keys_to_pop.append("raw_prompt")
            if "tools_kwargs" in test_batch.non_tensor_batch:
                non_tensor_batch_keys_to_pop.append("tools_kwargs")
            test_gen_batch = test_batch.pop(
                batch_keys=batch_keys_to_pop,
                non_tensor_batch_keys=non_tensor_batch_keys_to_pop,
            )
            sample_inputs.extend(input_texts)

            test_gen_batch.meta_info = {
                "eos_token_id": self.tokenizer.eos_token_id,
                "pad_token_id": self.tokenizer.pad_token_id,
                "recompute_log_prob": False,
                "do_sample": self.config.actor_rollout_ref.rollout.val_kwargs.do_sample,
                "validate": True,
            }
            print(f"test_gen_batch meta info: {test_gen_batch.meta_info}")

            # pad to be divisible by dp_size
            test_gen_batch_padded, pad_size = pad_dataproto_to_divisor(test_gen_batch, self.actor_rollout_wg.world_size)
            if not self.async_rollout_mode:
                test_output_gen_batch_padded = self.actor_rollout_wg.generate_sequences(test_gen_batch_padded)
            else:
                self.async_rollout_manager.wake_up()
                test_output_gen_batch_padded = self.async_rollout_manager.generate_sequences(test_gen_batch_padded)
                self.async_rollout_manager.sleep()

            # unpad
            test_output_gen_batch = unpad_dataproto(test_output_gen_batch_padded, pad_size=pad_size)
            print("validation generation end")

            # Store generated outputs
            output_ids = test_output_gen_batch.batch["responses"]
            output_texts = [self.tokenizer.decode(ids, skip_special_tokens=True) for ids in output_ids]
            sample_outputs.extend(output_texts)

            test_batch = test_batch.union(test_output_gen_batch)

            # evaluate using reward_function
            result = self.val_reward_fn(test_batch, return_dict=True)
            reward_tensor = result["reward_tensor"]
            scores = reward_tensor.sum(-1).cpu().tolist()
            sample_scores.extend(scores)

            reward_extra_infos_dict["reward"].extend(scores)
            if "reward_extra_info" in result:
                for key, lst in result["reward_extra_info"].items():
                    reward_extra_infos_dict[key].extend(lst)

            data_source_lst.append(test_batch.non_tensor_batch.get("data_source", ["unknown"] * reward_tensor.shape[0]))

        self._maybe_log_val_generations(inputs=sample_inputs, outputs=sample_outputs, scores=sample_scores)

        # dump generations
        val_data_dir = self.config.trainer.get("validation_data_dir", None)
        if val_data_dir:
            self._dump_generations(
                inputs=sample_inputs,
                outputs=sample_outputs,
                scores=sample_scores,
                reward_extra_infos_dict=reward_extra_infos_dict,
                dump_path=val_data_dir,
            )

        for key_info, lst in reward_extra_infos_dict.items():
            assert len(lst) == 0 or len(lst) == len(sample_scores), f"{key_info}: {len(lst)=}, {len(sample_scores)=}"

        data_sources = np.concatenate(data_source_lst, axis=0)

        data_src2var2metric2val = process_validation_metrics(data_sources, sample_inputs, reward_extra_infos_dict)
        metric_dict = {}
        for data_source, var2metric2val in data_src2var2metric2val.items():
            core_var = "acc" if "acc" in var2metric2val else "reward"
            for var_name, metric2val in var2metric2val.items():
                n_max = max([int(name.split("@")[-1].split("/")[0]) for name in metric2val.keys()])
                for metric_name, metric_val in metric2val.items():
                    if (var_name == core_var) and any(metric_name.startswith(pfx) for pfx in ["mean", "maj", "best"]) and (f"@{n_max}" in metric_name):
                        metric_sec = "val-core"
                    else:
                        metric_sec = "val-aux"
                    pfx = f"{metric_sec}/{data_source}/{var_name}/{metric_name}"
                    metric_dict[pfx] = metric_val

        return metric_dict

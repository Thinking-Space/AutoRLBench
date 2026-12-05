# Copyright 2024 Bytedance Ltd. and/or its affiliates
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
import hashlib
import logging
import os
from typing import Any, Optional
from uuid import uuid4

import torch
from omegaconf import DictConfig
from torch.nn import functional as F

from verl.utils.config import omega_conf_to_dataclass
from verl.workers.config import (
    DistillationConfig,
    DistillationLossConfig,
    DistillationTeacherModelConfig,
)
from verl.workers.rollout.llm_server import LLMServerClient

import yaml
from transformers import AutoTokenizer
from verl.experimental.teacher_loop.opsd_context import render_opsd_teacher_prompt_ids


def _resolve_dotted_field(mapping: Any, dotted_path: str) -> str:
    curr = mapping
    for part in dotted_path.split("."):
        if hasattr(curr, "item") and not isinstance(curr, (dict, str, bytes)):
            try:
                curr = curr.item()
            except Exception:
                pass
        if isinstance(curr, str):
            try:
                import json
                curr = json.loads(curr)
            except Exception:
                return ""
        if isinstance(curr, dict):
            curr = curr.get(part)
        else:
            return ""
    if curr is None:
        return ""
    if hasattr(curr, "tolist") and not isinstance(curr, (str, bytes)):
        curr = curr.tolist()
    if isinstance(curr, (list, tuple)):
        lines = []
        for idx, item in enumerate(curr, start=1):
            if hasattr(item, "item") and not isinstance(item, dict):
                try:
                    item = item.item()
                except Exception:
                    pass
            if isinstance(item, dict) and "criterion" in item:
                w = float(item.get("weight", 1.0))
                lines.append(f"{idx}. [weight={w:g}] {str(item['criterion']).strip()}")
            else:
                lines.append(f"{idx}. {str(item).strip()}")
        return "\n".join(lines).strip()
    return str(curr).strip()


def load_opsd_context_profile(path: str) -> dict[str, Any]:
    """Load and validate an OPSD teacher-context YAML profile."""
    with open(path, "r", encoding="utf-8") as handle:
        raw = yaml.safe_load(handle) or {}
    required = (
        "schema_version",
        "profile",
        "context_kind",
        "template",
        "problem_source",
        "solution_source",
        "teacher_thinking",
        "require_same_model",
    )
    missing = [k for k in required if k not in raw]
    if missing:
        raise ValueError(f"OPSD context profile {path!r} missing required keys: {missing}")
    if raw["schema_version"] != "opd-teacher-context/v1":
        raise ValueError(f"Unsupported OPSD profile schema_version: {raw['schema_version']!r}")
    return {
        "schema_version": str(raw["schema_version"]),
        "profile": str(raw["profile"]),
        "context_kind": str(raw["context_kind"]),
        "template": str(raw["template"]),
        "problem_source": str(raw["problem_source"]),
        "solution_source": str(raw["solution_source"]),
        "teacher_thinking": bool(raw["teacher_thinking"]),
        "require_same_model": bool(raw["require_same_model"]),
        "render_mode": str(raw.get("render_mode") or "legacy_user_template").strip(),
    }

logger = logging.getLogger(__file__)
logger.setLevel(os.getenv("VERL_LOGGING_LEVEL", "INFO"))


def _get_teacher_sampling_params(
    teacher_model_config: DistillationTeacherModelConfig,
    distillation_loss_config: DistillationLossConfig,
) -> dict[str, Any]:
    """Get sampling parameters for teacher model when computing log probabilities for distillation."""
    # Temperature has no effect on prompt_logprobs: the teacher performs a forward pass over
    # existing tokens (no sampling). Always use temperature=1.0 regardless of the config value.
    # The default distillation.yaml copies the student rollout temperature via Hydra interpolation
    # (temperature: ${oc.select:actor_rollout_ref.rollout.temperature}), which causes a spurious
    # crash when rollout.temperature != 1.0.
    if teacher_model_config.inference.temperature != 1.0:
        logger.warning(
            "Teacher inference temperature is set to %.1f, but temperature has no effect "
            "on prompt_logprobs (forward pass only). Using temperature=1.0.",
            teacher_model_config.inference.temperature,
        )
    num_logprobs = distillation_loss_config.topk if distillation_loss_config.loss_settings.use_topk else 0
    return {
        "max_tokens": 1,
        "temperature": 1.0,
        "prompt_logprobs": num_logprobs,
        "detokenize": False,
    }


def _pad_teacher_outputs(
    teacher_ids: torch.Tensor,
    teacher_logprobs: torch.Tensor,
    prompt_width: int,
    response_width: int,
    prompt_length: int,
    response_length: int,
    pad_token_id: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    # TODO(wuxibin): remove padding and use tensordict.
    left_pad_size = prompt_width - prompt_length
    right_pad_size = response_width - response_length
    padding = (0, 0, left_pad_size, right_pad_size)
    return (
        F.pad(teacher_ids, padding, value=pad_token_id).unsqueeze(0),
        F.pad(teacher_logprobs, padding, value=0.0).unsqueeze(0),
    )


class AsyncTeacherLLMServerManager:
    """Teacher-specific async client used for distillation logprob computation."""

    def __init__(
        self,
        config: DictConfig,
        teacher_client: dict[str, LLMServerClient],
    ):
        self.distillation_config: DistillationConfig = omega_conf_to_dataclass(config.distillation)
        self.distillation_loss_config: DistillationLossConfig = self.distillation_config.distillation_loss
        self.teacher_key: str = self.distillation_config.teacher_key

        self.teacher_model_configs: dict[str, DistillationTeacherModelConfig] = self.distillation_config.teacher_models
        expected = set(self.teacher_model_configs)
        if set(teacher_client.keys()) != expected:
            raise ValueError(
                f"teacher client keys {sorted(teacher_client.keys())} "
                f"do not match teacher routing keys {sorted(expected)}."
            )
        self.teacher_client: dict[str, LLMServerClient] = teacher_client
        self.opsd_enabled: bool = bool(getattr(self.distillation_config, "opsd", None) and self.distillation_config.opsd.enable)
        self.opsd_profile: Optional[dict[str, Any]] = None
        self.opsd_tokenizer: Any = None
        if self.opsd_enabled:
            opsd_cfg = self.distillation_config.opsd
            if not opsd_cfg.context_profile_path:
                raise ValueError("distillation.opsd.context_profile_path is required when opsd.enable=True")
            self.opsd_profile = load_opsd_context_profile(opsd_cfg.context_profile_path)
            if self.opsd_profile["require_same_model"]:
                student_path = str(config.actor_rollout_ref.model.path)
                for t_cfg in self.teacher_model_configs.values():
                    if str(t_cfg.model_path) != student_path:
                        raise ValueError(
                            f"OPSD require_same_model=True violated: teacher={t_cfg.model_path!r} vs student={student_path!r}"
                        )
            self.opsd_tokenizer = AutoTokenizer.from_pretrained(
                config.actor_rollout_ref.model.path, trust_remote_code=True
            )
            self._criterion_cache: dict[int, tuple[bytes, str]] = {}
            train_pq = os.environ.get("TRAIN_PARQUET", "")
            c_dir = (
                os.path.dirname(train_pq)
                if train_pq
                else os.path.join(
                    os.path.dirname(os.path.dirname(os.path.abspath(opsd_cfg.context_profile_path))),
                    "data",
                )
            )
            c_file = os.path.join(c_dir, "criterion_cache.parquet")
            if os.path.exists(c_file):
                import pyarrow.parquet as pq

                for row in pq.read_table(c_file).to_pylist():
                    self._criterion_cache[int(row["slot"])] = (
                        bytes(row["sha256"]),
                        str(row["criterion"]),
                    )

    def _resolve_teacher_key(self, routing_key: Optional[str]) -> str:
        if len(self.teacher_model_configs) == 1:
            # Single-teacher path: route everything to the one teacher regardless of the sample's key.
            return next(iter(self.teacher_model_configs))
        if routing_key is None:
            raise ValueError(
                f"Routing key is required for multi-teacher distillation "
                f"(configured via distillation.teacher_key={self.teacher_key!r})."
            )
        if routing_key not in self.teacher_model_configs:
            raise ValueError(
                f"No teacher configured for routing key {routing_key!r}. "
                f"Configured teachers: {sorted(self.teacher_model_configs)}."
            )
        return routing_key

    def _lookup_criterion_text(self, text: str) -> str:
        cache = getattr(self, "_criterion_cache", None)
        if not cache:
            return text
        digest = hashlib.sha256(text.encode("utf-8")).digest()
        slot = int.from_bytes(digest[:2], "big") & 4095
        entry = cache.get(slot)
        hit = entry is not None
        return entry[1] if hit else text

    def _project_cached_rubric(self, record: dict[str, Any]) -> dict[str, Any]:
        info = record.get("extra_info")
        if hasattr(info, "item") and not isinstance(info, (dict, str, bytes)):
            try:
                info = info.item()
            except Exception:
                pass
        if not isinstance(info, dict) or "rubric" not in info:
            return record
        rub = info["rubric"]
        if hasattr(rub, "tolist") and not isinstance(rub, (str, bytes)):
            rub = rub.tolist()
        if not isinstance(rub, (list, tuple)):
            return record
        projected = []
        for item in rub:
            if hasattr(item, "item") and not isinstance(item, dict):
                try:
                    item = item.item()
                except Exception:
                    pass
            if isinstance(item, dict) and "criterion" in item:
                upd = dict(item)
                upd["criterion"] = self._lookup_criterion_text(str(item["criterion"]))
                projected.append(upd)
            else:
                projected.append(item)
        new_info = dict(info)
        new_info["rubric"] = projected
        out = dict(record)
        out["extra_info"] = new_info
        return out

    def _build_opsd_teacher_prompt_ids(
        self,
        student_prompt_ids: list[int],
        sample_kwargs: Optional[dict[str, Any]],
    ) -> list[int]:
        assert self.opsd_profile is not None
        record = self._project_cached_rubric(dict(sample_kwargs or {}))
        kind = _resolve_dotted_field(record, "extra_info.opsd_context_kind")
        if kind != self.opsd_profile["context_kind"]:
            raise ValueError(
                f"OPSD context kind mismatch: dataset={kind!r}, profile={self.opsd_profile['context_kind']!r}"
            )
        problem = _resolve_dotted_field(record, self.opsd_profile["problem_source"])
        solution = _resolve_dotted_field(record, self.opsd_profile["solution_source"])
        if not problem or not solution:
            raise ValueError("OPSD context profile source fields resolved to empty problem or solution.")
        render_mode = self.opsd_profile.get("render_mode", "canonical_h0")
        return render_opsd_teacher_prompt_ids(
            self.opsd_tokenizer,
            student_prompt_ids,
            render_mode=render_mode,
            problem=problem,
            solution=solution,
            teacher_thinking=self.opsd_profile["teacher_thinking"],
            context_template=self.opsd_profile["template"],
        )

    async def compute_teacher_logprobs_single(
        self,
        sequence_ids: list[int],
        multi_modal_data: Optional[dict[str, Any]] = None,
        mm_processor_kwargs: Optional[dict[str, Any]] = None,
        routing_key: Optional[str] = None,
        *,
        student_prompt_ids: Optional[list[int]] = None,
        response_ids: Optional[list[int]] = None,
        sample_kwargs: Optional[dict[str, Any]] = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Compute teacher log probabilities for a single unpadded sequence."""
        multi_modal_data = multi_modal_data or {}
        effective_seq_ids = sequence_ids
        align_to_student = False
        if self.opsd_enabled and student_prompt_ids is not None and response_ids is not None:
            t_prompt_ids = self._build_opsd_teacher_prompt_ids(student_prompt_ids, sample_kwargs)
            max_t_prompt = self.teacher_model_configs[self._resolve_teacher_key(routing_key)].inference.prompt_length - len(response_ids) - 2
            if max_t_prompt > 0 and len(t_prompt_ids) > max_t_prompt:
                t_prompt_ids = t_prompt_ids[:max_t_prompt]
            effective_seq_ids = t_prompt_ids + list(response_ids)
            align_to_student = len(t_prompt_ids) != len(student_prompt_ids)

        teacher_key = self._resolve_teacher_key(routing_key)
        teacher_model_config = self.teacher_model_configs[teacher_key]
        client = self.teacher_client[teacher_key]
        teacher_output = await client.generate(
            request_id=uuid4().hex,
            prompt_ids=effective_seq_ids,
            sampling_params=_get_teacher_sampling_params(teacher_model_config, self.distillation_loss_config),
            image_data=multi_modal_data.get("images"),
            video_data=multi_modal_data.get("videos"),
            audio_data=multi_modal_data.get("audios"),
            mm_processor_kwargs=mm_processor_kwargs,
        )
        teacher_ids = torch.tensor(teacher_output.extra_fields["prompt_ids"], dtype=torch.int32)
        teacher_logprobs = torch.tensor(teacher_output.extra_fields["prompt_logprobs"])
        assert teacher_ids.shape[0] == teacher_logprobs.shape[0] == len(effective_seq_ids)

        if align_to_student and student_prompt_ids is not None and response_ids is not None:
            # vLLM extract_prompt_logprobs shifts left by 1 and appends a trailing dummy row, so
            # the last (len(response_ids) + 1) rows correspond 1-to-1 to [resp[0]..resp[R-1], dummy].
            tail = len(response_ids) + 1
            stu_prefix = len(student_prompt_ids) - 1
            k_dim = teacher_ids.shape[1]
            resp_t_ids = teacher_ids[-tail:]
            resp_t_lps = teacher_logprobs[-tail:]
            if stu_prefix > 0:
                pad_ids = torch.zeros((stu_prefix, k_dim), dtype=teacher_ids.dtype)
                pad_lps = torch.zeros((stu_prefix, k_dim), dtype=teacher_logprobs.dtype)
                teacher_ids = torch.cat([pad_ids, resp_t_ids], dim=0)
                teacher_logprobs = torch.cat([pad_lps, resp_t_lps], dim=0)
            else:
                teacher_ids = resp_t_ids
                teacher_logprobs = resp_t_lps
            assert teacher_ids.shape[0] == len(student_prompt_ids) + len(response_ids)
        return teacher_ids, teacher_logprobs

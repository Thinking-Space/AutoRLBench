"""Pinned Qwen3.5 text path, original LoRA selection and prompt construction."""
from __future__ import annotations

import contextlib
import importlib.util
import json

import torch

from io_utils import ROOT

PRIVILEGE = ('\n\n【仅训练可见的标注信息】人类对这两个回答的整体偏好是：回答 {winner} 更好。'
             '请结合这一信息继续完成上述逐维评审；整体偏好不意味着它在每个维度都更好。'
             '保持原有输出格式，不提及标注信息，不编造支持结论的事实。')


def encode_rows(tokenizer, rows, config):
    spec = importlib.util.spec_from_file_location('opsd_common_prompt', ROOT / 'assets/common_prompt.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    packed = []
    for row in rows:
        text = module.pairwise_prompt_common_template.format(
            query=json.dumps(row['context'], ensure_ascii=False),
            response_a=row['response_a'], response_b=row['response_b'])
        def encode(body):
            rendered = tokenizer.apply_chat_template([{'role': 'user', 'content': body}],
                tokenize=False, add_generation_prompt=True, enable_thinking=False)
            return tokenizer.encode(rendered, add_special_tokens=False)
        student = encode(text)
        teacher = encode(text + PRIVILEGE.format(winner=row['winner']))
        if not student or not teacher or max(len(student), len(teacher)) + config['sampling']['max_tokens'] > config['sampling']['max_model_len']:
            raise ValueError(f"Prompt exceeds historical context budget: {row['id']}")
        packed.append({'id': row['id'], 'student': student, 'teacher': teacher,
                       'winner': row['winner'], 'request_seed': row['request_seed']})
    return packed


def load_model(path, config):
    from peft import LoraConfig, get_peft_model
    from transformers import Qwen3_5ForConditionalGeneration, set_seed
    set_seed(config['seed'])
    if config['runtime']['training_dtype'] != 'bfloat16':
        raise ValueError('The user-approved port uses a BF16 backbone')
    raw, info = Qwen3_5ForConditionalGeneration.from_pretrained(
        path, dtype=torch.bfloat16, attn_implementation='sdpa',
        local_files_only=True, output_loading_info=True)
    if any(info.get(key) for key in ('missing_keys', 'unexpected_keys', 'mismatched_keys', 'error_msgs')):
        raise ValueError(f'Incomplete or incompatible model loading: {info}')
    targets = [name for name, module in raw.named_modules()
               if isinstance(module, torch.nn.Linear) and 'language_model.layers.' in name]
    if len(targets) != config['lora']['expected_targets']:
        raise ValueError(f'Original LoRA target count changed: {len(targets)}')
    lora = config['lora']
    model = get_peft_model(raw, LoraConfig(r=lora['rank'], lora_alpha=lora['alpha'],
        lora_dropout=lora['dropout'], bias='none', task_type='CAUSAL_LM', target_modules=targets))
    # PEFT keeps LoRA master parameters in FP32 while the frozen base remains
    # BF16. Autocast in completion_hidden matches upstream BF16 training.
    for name, parameter in model.named_parameters():
        if parameter.requires_grad:
            parameter.data = parameter.data.float()
    model.config.use_cache = False
    model.config.text_config.use_cache = False
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant': False})
    model.enable_input_require_grads()
    trainable = [(name, p) for name, p in model.named_parameters() if p.requires_grad]
    if sum(p.numel() for _, p in trainable) != lora['expected_parameters'] or any('lora_' not in n for n, _ in trainable):
        raise ValueError('Original trainable-parameter contract changed')
    for module in model.modules():
        if isinstance(module, torch.nn.Dropout):
            module.p = 0.0
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    return model, {'targets': targets, 'trainable_parameters': sum(p.numel() for _, p in trainable),
                   'training_precision': 'BF16 base/compute, FP32 LoRA masters and loss normalization',
                   'output_head_dtype': str(model.get_base_model().get_output_embeddings().weight.dtype),
                   'trainable_parameter_dtypes': sorted({str(p.dtype) for _, p in trainable}),
                   'loading_info': {key: str(value) for key, value in info.items()}}


def completion_hidden(model, prompt, completion, with_grad):
    if not prompt or not completion:
        raise ValueError('Empty prompt/completion')
    base = model.get_base_model()
    # Bypass lm_head: no full [prompt+completion, vocabulary] tensor.
    decoder = base.model.language_model
    ids = torch.tensor([prompt + completion[:-1]], device=next(model.parameters()).device)
    with torch.set_grad_enabled(with_grad), torch.autocast(device_type=ids.device.type,
            dtype=torch.bfloat16, enabled=ids.is_cuda):
        hidden = decoder(input_ids=ids, use_cache=False, return_dict=True).last_hidden_state[0, len(prompt)-1:]
    if len(hidden) != len(completion):
        raise ValueError('Right-shifted completion alignment changed')
    return hidden


def score_row(model, row, objective, with_grad=True):
    from objective import forward_kl
    model.train()
    # Teacher graph is created before the Student graph, and never retained.
    with torch.no_grad(), model.disable_adapter():
        teacher = completion_hidden(model, row['teacher'], row['ids'], False).detach()
    offload = (torch.autograd.graph.save_on_cpu(pin_memory=True)
               if objective.get('activation_offload', False) and next(model.parameters()).is_cuda else contextlib.nullcontext())
    with offload, torch.set_grad_enabled(with_grad):
        student = completion_hidden(model, row['student'], row['ids'], with_grad)
        head = model.get_base_model().get_output_embeddings().weight
        targets = torch.tensor(row['ids'], dtype=torch.long, device=student.device)
        return forward_kl(student, teacher, head, targets, objective['tau'], objective['chunk_positions'])

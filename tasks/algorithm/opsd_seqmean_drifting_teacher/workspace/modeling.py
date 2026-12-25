"""Native BF16 model operations; FP32 selected logprobs and trainable LoRA."""
import contextlib
import time

from peft import LoraConfig, get_peft_model
import torch
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint
from transformers import AutoTokenizer, Qwen3_5ForConditionalGeneration, set_seed

from common import write_json, event


def load_model(path, output):
    set_seed(42)
    torch.set_num_threads(8)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True)
    model, loading = Qwen3_5ForConditionalGeneration.from_pretrained(
        path, dtype=torch.bfloat16, attn_implementation='sdpa',
        local_files_only=True, output_loading_info=True,
    )
    if loading['missing_keys'] or loading['unexpected_keys'] or loading['mismatched_keys']:
        raise ValueError('Model loading identity mismatch')
    targets = [name for name, module in model.named_modules()
               if isinstance(module, torch.nn.Linear) and 'language_model.layers.' in name]
    model = get_peft_model(model, LoraConfig(
        r=16, lora_alpha=32, lora_dropout=0., bias='none',
        task_type='CAUSAL_LM', target_modules=targets,
    ))
    for name, parameter in model.named_parameters():
        if parameter.requires_grad:
            if 'lora_' not in name:
                raise ValueError('Unexpected trainable base parameter')
            parameter.data = parameter.data.float()
    count = sum(p.numel() for p in model.parameters() if p.requires_grad)
    if len(targets) != 248 or count != 32464896:
        raise ValueError('LoRA target identity differs from the original experiment')
    model.config.use_cache = False
    model.get_base_model().config.text_config.use_cache = False
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant': False})
    model.enable_input_require_grads()
    layer = model.get_base_model().model.language_model.layers[0].linear_attn
    kernel_module = layer.chunk_gated_delta_rule.__module__
    if not kernel_module.startswith('fla.'):
        raise RuntimeError('Required FLA GDN kernel was not selected')
    write_json(output / 'model.json', {
        'targets': targets, 'target_count': len(targets), 'trainable_parameters': count,
        'precision': 'BF16 native backbone/projection; FP32 logsoftmax/loss/LoRA parameters',
        'gated_delta_kernel': kernel_module,
        'causal_conv1d': str(layer.causal_conv1d_fn),
    })
    model.train()
    return model, tokenizer


def project_selected(hidden, weight, targets):
    with torch.autocast('cuda', dtype=torch.bfloat16):
        logits = F.linear(hidden, weight)
    # Upcast before normalization and subtraction, retaining FP32 probabilities.
    with torch.autocast('cuda', enabled=False):
        return logits.float().log_softmax(-1).gather(-1, targets[:, None]).flatten()


def selected_logprobs(model, prompt, completion, with_grad=False):
    if not prompt or not completion:
        raise ValueError('Empty prompt/completion')
    device = next(model.parameters()).device
    ids = torch.tensor([prompt + completion[:-1]], device=device)
    labels = torch.tensor(completion, device=device)
    text_model = model.get_base_model().model.language_model
    head = model.get_base_model().get_output_embeddings()
    with torch.set_grad_enabled(with_grad), torch.autocast('cuda', dtype=torch.bfloat16):
        output = text_model(input_ids=ids, use_cache=False)
        hidden = output.last_hidden_state[0, len(prompt) - 1:]
        if len(hidden) != len(completion):
            raise ValueError('Causal shift/completion alignment mismatch')
        scores = []
        for start in range(0, len(hidden), 256):
            args = (hidden[start:start + 256], head.weight, labels[start:start + 256])
            # Recompute vocabulary logits in backward instead of retaining a
            # sequence_length x vocabulary FP32 tensor for every completion.
            scores.append(checkpoint(project_selected, *args, use_reentrant=False)
                          if with_grad else project_selected(*args))
        result = torch.cat(scores)
    if result.dtype != torch.float32 or not torch.isfinite(result).all():
        raise ValueError('Invalid selected-token logprobs')
    return result


def move_optimizer(optimizer, device):
    if optimizer is None:
        return
    for state in optimizer.state.values():
        for key, value in state.items():
            if torch.is_tensor(value) and key != 'step':
                state[key] = value.to(device)


def release_cuda():
    import gc
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.synchronize()

"""Read-only fingerprints of OV2's loaded tensors in canonical HF naming.

Installed into the pinned SGLang fork by patch_ov2_weight_fingerprint.py.
No inference/loader behavior changes. Only unquantized TP1 is supported.
"""

import hashlib

import torch


def resolve_ov2_weight(model, raw_name, map_name):
    name = map_name(raw_name)
    params = dict(model.named_parameters(remove_duplicate=False))
    if not name.startswith("visual."):
        for source, part in ((".q_proj.", 0), (".k_proj.", 1), (".v_proj.", 2)):
            if source in name:
                tensor = params[name.replace(source, ".qkv_proj.")]
                config = model.config.text_config
                head_dim = getattr(config, "head_dim", None) or config.hidden_size // config.num_attention_heads
                sizes = [config.num_attention_heads * head_dim,
                         config.num_key_value_heads * head_dim,
                         config.num_key_value_heads * head_dim]
                if tensor.shape[0] != sum(sizes):
                    raise ValueError(f"Unexpected fused QKV shape for {raw_name}")
                return tensor.narrow(0, sum(sizes[:part]), sizes[part])
        for source, part in ((".gate_proj.", 0), (".up_proj.", 1)):
            if source in name:
                tensor = params[name.replace(source, ".gate_up_proj.")]
                if tensor.shape[0] % 2:
                    raise ValueError(f"Unexpected fused gate/up shape for {raw_name}")
                return tensor.chunk(2, dim=0)[part]
    return params[name]


def fingerprint_ov2_weights(model, names, *, tp_size, map_name):
    if tp_size != 1:
        raise ValueError("OV2 full-content fingerprint currently supports TP1 only")
    if isinstance(names, str):
        names = [names]
    if not names or len(names) > 4096 or len(set(names)) != len(names):
        raise ValueError("Expected 1..4096 unique parameter names")
    output = []
    for name in names:
        tensor = resolve_ov2_weight(model, name, map_name).detach().contiguous().cpu()
        output.append({"name": name, "shape": list(tensor.shape), "dtype": str(tensor.dtype),
                       "sha256": hashlib.sha256(tensor.reshape(-1).view(torch.uint8).numpy().tobytes()).hexdigest()})
    return output

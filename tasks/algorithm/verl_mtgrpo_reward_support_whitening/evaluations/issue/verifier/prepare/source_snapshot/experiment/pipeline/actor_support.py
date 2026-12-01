"""Recording helpers for the pinned public veRL v0.6.1 FSDP actor.
"""

from __future__ import annotations

import ast
import hashlib
import json
import math
import os
import textwrap
from pathlib import Path

UPSTREAM_ACTOR_SHA256 = "ec53e7a8b88e2b9dbdca40af07fd84b1e1b735cdf75378ab284383640b44f5bf"


def _local(tensor):
    if hasattr(tensor, "to_local"):
        tensor = tensor.to_local()
    return tensor


def _cpu_array(tensor):
    tensor = _local(tensor.detach()).cpu()
    if tensor.is_floating_point():
        tensor = tensor.float()
    return tensor.numpy()


def _append_json(path, record):
    with path.open("a") as handle:
        handle.write(json.dumps(record, ensure_ascii=False, allow_nan=False) + "\n")


def _autocast_context(actor):
    import torch

    device_type = actor.device_name
    return {"device_type": device_type, "enabled": bool(torch.is_autocast_enabled(device_type)),
            "dtype": str(torch.get_autocast_dtype(device_type)),
            "cache_enabled": bool(torch.is_autocast_cache_enabled())}


def _record_forward_context(actor):
    # Called inside the checksum-verified public method's autocast context.
    actor._arlb_forward_context = _autocast_context(actor)


def _scaler_context(actor):
    scaler = actor.scaler
    return {"present": scaler is not None,
            "enabled": bool(scaler.is_enabled()) if scaler is not None else False,
            "scale": float(scaler.get_scale()) if scaler is not None else None}


def _effective_actor_config(actor):
    return {key: actor.config.get(key) for key in (
        "ppo_mini_batch_size", "ppo_micro_batch_size_per_gpu", "ppo_epochs", "use_dynamic_bsz")}


def _gradient_summary(tensor, selected):
    import torch

    values = tensor.detach()[selected]
    finite = bool(torch.isfinite(values).all().item())
    # Wider arithmetic belongs only to the human-readable summary. Raw NPZ
    # observations retain the original values, including non-finite gradients.
    total = float(values.double().abs().sum().item()) if finite else None
    return {"all_finite": finite, "abs_sum": total if total is None or math.isfinite(total) else None}


def _begin_update(actor, data):
    import torch

    if not os.environ.get("ARLB_RUN_DIR"):
        raise ValueError("ARLB_RUN_DIR is required")
    if actor.config.policy_loss.get("loss_mode", "vanilla") != "vanilla":
        raise ValueError("this experiment records the public vanilla PPO surrogate only")
    if actor.config.entropy_coeff != 0 or actor.config.use_kl_loss:
        raise ValueError("this task recipe excludes auxiliary entropy and KL objectives")
    for key in ("reward_support_mask", "policy_loss_mask", "response_mask"):
        if key not in data.batch:
            raise ValueError(f"missing actor field: {key}")
    original = data.batch["response_mask"].bool()
    support = data.batch["reward_support_mask"].bool()
    actual = data.batch["policy_loss_mask"].bool()
    if bool(torch.any(support & ~original).item()):
        raise ValueError("support may only select original generated tokens")
    if actual.shape != original.shape or bool(torch.any(actual & ~original).item()):
        raise ValueError("actor policy mask must remain in original response-token coordinates")
    actor._arlb_update_call = getattr(actor, "_arlb_update_call", 0) + 1
    actor._arlb_micro_index = 0
    actor._arlb_optimizer_ordinal = 0
    actor._arlb_context = dict(data.meta_info)
    actor._arlb_records = Path(os.environ["ARLB_RUN_DIR"]) / "rollouts" / "policy_inputs"
    actor._arlb_records.mkdir(parents=True, exist_ok=True)
    (Path(os.environ["ARLB_RUN_DIR"]) / "metrics").mkdir(parents=True, exist_ok=True)


def _get_policy_loss_fn(name):
    """A common finite-zero guard for empty local microbatches, with backward intact."""
    from verl.workers.actor import dp_actor

    original = dp_actor.get_policy_loss_fn(name)

    def guarded(**kwargs):
        if not bool(kwargs["response_mask"].any().item()):
            loss = kwargs["log_prob"].sum() * 0.0
            return loss, {"actor/pg_clipfrac": 0.0, "actor/ppo_kl": 0.0,
                          "actor/pg_clipfrac_lower": 0.0, "arlb/empty_policy_microbatch": 1.0}
        return original(**kwargs)

    return guarded


def _record_micro(actor, model_inputs, pg_loss, old_log_prob, log_prob, advantages,
                  response_mask, loss_agg_mode, loss_scale_factor, on_policy, actor_loss):
    import numpy as np
    import torch
    import torch.distributed as dist

    gradient = torch.autograd.grad(pg_loss, log_prob, retain_graph=True, allow_unused=False)[0]
    # Differentiate the public method's already-constructed loss, rather than
    # assuming that post-differentiation scaling preserves low-precision rounding.
    actor_loss_gradient = torch.autograd.grad(actor_loss, log_prob, retain_graph=True, allow_unused=False)[0]
    scaled_gradient_estimate = gradient * loss_scale_factor
    actor._arlb_micro_index += 1
    rank = dist.get_rank() if dist.is_initialized() else 0
    stem = (f"update_{actor._arlb_update_call:05d}_micro_{actor._arlb_micro_index:05d}"
            f"_rank_{rank}_pid_{os.getpid()}")
    clip_low = actor.config.clip_ratio_low
    clip_high = actor.config.clip_ratio_high
    clip_low = actor.config.clip_ratio if clip_low is None else clip_low
    clip_high = actor.config.clip_ratio if clip_high is None else clip_high
    clip_c = actor.config.get("clip_ratio_c", 3.0)
    with torch.no_grad():
        ratio = torch.exp(torch.clamp(log_prob - old_log_prob, min=-20.0, max=20.0))
        ordinary = -advantages * ratio
        clipped = -advantages * torch.clamp(ratio, 1 - clip_low, 1 + clip_high)
        surrogate = torch.maximum(ordinary, clipped)
        surrogate = torch.where(advantages < 0, torch.minimum(-advantages * clip_c, surrogate), surrogate)
        if model_inputs.get("rollout_is_weights") is not None:
            surrogate = surrogate * model_inputs["rollout_is_weights"]
        original_mask = model_inputs["response_mask"].bool()
        support = model_inputs["reward_support_mask"].bool()
        unsupported = original_mask & ~support
        mask = response_mask.to(surrogate.dtype)
        numerator = (surrogate * mask).sum()
        supported_zero = support & (advantages == 0)
    tensors = {
        "actual_old_log_prob": old_log_prob,
        "actual_log_prob": log_prob,
        "stored_rollout_old_log_probs": model_inputs["old_log_probs"],
        "advantages": advantages,
        "original_response_mask": original_mask,
        "reward_support_mask": support,
        "actual_policy_loss_mask": response_mask,
        "ratio": ratio,
        "recorded_surrogate": surrogate,
        "pg_loss": pg_loss,
        "actor_loss_before_grad_scaler": actor_loss,
        "actual_d_pg_loss_d_log_prob": gradient,
        "scaled_d_pg_loss_d_log_prob": scaled_gradient_estimate,
        "actual_d_actor_loss_d_log_prob_before_grad_scaler": actor_loss_gradient,
        "responses": model_inputs["responses"],
        "input_ids": model_inputs["input_ids"],
        "attention_mask": model_inputs["attention_mask"],
    }
    arrays = {key: _cpu_array(tensor) for key, tensor in tensors.items()}
    with (actor._arlb_records / f"{stem}.npz").open("xb") as handle:
        np.savez_compressed(handle, **arrays)
    denominator = None
    if loss_agg_mode == "token-mean":
        denominator = float(mask.sum().item())
    elif loss_agg_mode == "seq-mean-token-sum":
        denominator = float((mask.sum(-1) > 0).sum().item())
    elif loss_agg_mode == "seq-mean-token-sum-norm":
        denominator = float(mask.shape[-1])
    estimated_gradient_summary = _gradient_summary(scaled_gradient_estimate, unsupported)
    actor_gradient_summary = _gradient_summary(actor_loss_gradient, unsupported)
    record = {
        "rank": rank, "pid": os.getpid(),
        "trainer_global_step": actor._arlb_context.get("global_steps"),
        "advantage_call": actor._arlb_context.get("arlb_advantage_call"),
        "actor_update_call": actor._arlb_update_call,
        "upcoming_optimizer_ordinal_in_update": actor._arlb_optimizer_ordinal + 1,
        "micro_index": actor._arlb_micro_index,
        "uid": [str(value) for value in model_inputs.get("uid", [])],
        "neutral_credit": list(model_inputs.get("neutral_credit", [])),
        "loss_agg_mode": loss_agg_mode, "loss_scale_factor": float(loss_scale_factor),
        "configured_forward_param_dtype": str(actor.param_dtype),
        "forward_autocast_context": dict(actor._arlb_forward_context),
        "loss_autocast_context": _autocast_context(actor),
        "grad_scaler_before_backward": _scaler_context(actor),
        "effective_actor_config": _effective_actor_config(actor),
        "on_policy_minibatch_rule": bool(on_policy),
        "actual_old_equals_current_detached": bool(torch.equal(old_log_prob, log_prob.detach())),
        "pg_loss": float(pg_loss.detach().item()), "surrogate_masked_sum": float(numerator.item()),
        "scalar_reducer_denominator": denominator,
        "per_row_policy_tokens": [int(value) for value in mask.sum(-1).cpu().tolist()],
        "per_row_surrogate_masked_sums": [float(value) for value in (surrogate * mask).sum(-1).cpu().tolist()],
        "clip_low": float(clip_low), "clip_high": float(clip_high), "dual_clip_c": float(clip_c),
        "log_ratio_clamp": [-20.0, 20.0],
        "unsupported_tokens": int(unsupported.sum().item()),
        "unsupported_advantage_abs_sum": float(advantages[unsupported].abs().sum().item()),
        "unsupported_actual_policy_gradient_abs_sum": estimated_gradient_summary["abs_sum"],
        "unsupported_scaled_gradient_estimate_all_finite": estimated_gradient_summary["all_finite"],
        "unsupported_actor_loss_gradient_abs_sum_before_grad_scaler": actor_gradient_summary["abs_sum"],
        "unsupported_actor_loss_gradient_all_finite_before_grad_scaler": actor_gradient_summary["all_finite"],
        "policy_support_mask_mismatch_tokens": int((response_mask.bool() != support).sum().item()),
        "eligible_zero_advantage_tokens": int(supported_zero.sum().item()),
        "tensor_file": f"{stem}.npz",
        "actual_backward_tensor_file": f"{stem}.backward.npz",
        "actual_backward_record_file": f"{stem}.backward.json",
        "tensor_dtypes": {key: str(tensor.dtype) for key, tensor in tensors.items()},
        "tensor_storage": "original tensor dtypes recorded; floating tensor storage cast to float32",
        "stored_rollout_old_log_probs_semantics": "legacy name; exact model_inputs['old_log_probs'], not guaranteed to be vLLM rollout log probabilities",
        "scaled_d_pg_loss_d_log_prob_semantics": "legacy field: d(pg_loss)/d(log_prob) multiplied afterwards by loss_scale_factor; rounding estimate, not actual backward",
        "unsupported_actual_policy_gradient_abs_sum_semantics": "legacy summary of scaled_d_pg_loss_d_log_prob estimate",
        "actual_d_actor_loss_d_log_prob_before_grad_scaler_semantics": "autograd gradient of the exact public actor loss after loss_scale_factor multiplication, before GradScaler.scale",
    }
    # NumPy object arrays contain only the plain JSON metadata produced by the loop.
    json_path = actor._arlb_records / f"{stem}.json"
    with json_path.open("x") as handle:
        json.dump(record, handle, ensure_ascii=False, indent=2, allow_nan=False)
        handle.write("\n")

    # Observe the real backward call, including GradScaler if enabled. The hook
    # is attached after both observer autograd calls and returns its input
    # unchanged. Public loss/scale/backward expressions remain intact.
    def record_actual_backward(backward_gradient):
        hook.remove()
        with (actor._arlb_records / f"{stem}.backward.npz").open("xb") as handle:
            np.savez_compressed(handle, actual_d_backward_loss_d_log_prob=_cpu_array(backward_gradient))
        backward_summary = _gradient_summary(backward_gradient, unsupported)
        backward_record = {
            "policy_input_record_file": f"{stem}.json",
            "tensor_file": f"{stem}.backward.npz",
            "tensor_dtypes": {"actual_d_backward_loss_d_log_prob": str(backward_gradient.dtype)},
            "tensor_storage": "original tensor dtype recorded; floating tensor storage cast to float32",
            "gradient_semantics": "incoming log_prob gradient from the public backward call, including any active GradScaler scale; hook returns gradient unchanged",
            "grad_scaler_at_backward": _scaler_context(actor),
            "backward_autocast_context": _autocast_context(actor),
            "unsupported_actual_backward_gradient_abs_sum": backward_summary["abs_sum"],
            "unsupported_actual_backward_gradient_all_finite": backward_summary["all_finite"],
        }
        with (actor._arlb_records / f"{stem}.backward.json").open("x") as handle:
            json.dump(backward_record, handle, ensure_ascii=False, indent=2, allow_nan=False)
            handle.write("\n")
        return backward_gradient

    hook = log_prob.register_hook(record_actual_backward)


def _before_optimizer(actor):
    import torch

    actor._arlb_optimizer_ordinal += 1
    snapshot = []
    for name, parameter in actor.actor_module.named_parameters():
        if parameter.grad is None or not parameter.requires_grad:
            continue
        values = _local(parameter.detach()).reshape(-1)
        gradient = _local(parameter.grad.detach()).reshape(-1)
        if values.numel() == 0 or gradient.numel() != values.numel():
            continue
        # Select actual nonzero gradient coordinates from a bounded local shard prefix.
        probe = gradient[:min(1_000_000, gradient.numel())].abs()
        top = torch.topk(probe, k=min(8, probe.numel())).indices
        if not bool((probe[top] > 0).any().item()):
            continue
        snapshot.append({"name": name, "parameter": parameter, "indices": top,
                         "before": values[top].clone().float(), "gradient": gradient[top].clone().float()})
        if len(snapshot) == 2:
            break
    actor._arlb_parameter_snapshot = snapshot


def _after_optimizer(actor, grad_norm):
    import torch.distributed as dist

    samples = []
    for item in actor._arlb_parameter_snapshot:
        values = _local(item["parameter"].detach()).reshape(-1)[item["indices"]].float()
        delta = values - item["before"]
        samples.append({"parameter_name": item["name"], "local_shard_indices": item["indices"].cpu().tolist(),
                        "before": item["before"].cpu().tolist(), "after": values.cpu().tolist(),
                        "pre_clipping_gradient": item["gradient"].cpu().tolist(),
                        "delta_max_abs": float(delta.abs().max().item())})
    rank = dist.get_rank() if dist.is_initialized() else 0
    norm = float(grad_norm.detach().item()) if hasattr(grad_norm, "detach") else float(grad_norm)
    record = {"rank": rank, "pid": os.getpid(),
              "trainer_global_step": actor._arlb_context.get("global_steps"),
              "advantage_call": actor._arlb_context.get("arlb_advantage_call"),
              "actor_update_call": actor._arlb_update_call,
              "optimizer_ordinal_in_update": actor._arlb_optimizer_ordinal,
              "public_optimizer_method_returned": True, "grad_norm": norm if math.isfinite(norm) else None,
              "grad_norm_is_finite": math.isfinite(norm), "parameter_samples": samples,
              "sampled_parameter_change_observed": any(item["delta_max_abs"] > 0 for item in samples)}
    _append_json(Path(os.environ["ARLB_RUN_DIR"]) / "metrics" / f"optimizer_rank_{rank}_pid_{os.getpid()}.jsonl", record)


def instrument_update_policy_source(source):
    """Strict structural transform, separately testable without importing CUDA code."""
    tree = ast.parse(textwrap.dedent(source))
    functions = [node for node in tree.body if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))]
    if len(functions) != 1 or functions[0].name != "update_policy":
        raise ValueError("unexpected public actor source")
    function = functions[0]
    function.decorator_list = []
    counts = {"select": 0, "metadata": 0, "mask": 0, "getter": 0,
              "policy_loss": 0, "record": 0, "optimizer": 0}

    class Transform(ast.NodeTransformer):
        def visit_Assign(self, node):
            node = self.generic_visit(node)
            names = [target.id for target in node.targets if isinstance(target, ast.Name)]
            if names == ["select_keys"] and isinstance(node.value, ast.List):
                node.value.elts += [ast.Constant("reward_support_mask"), ast.Constant("policy_loss_mask")]
                counts["select"] += 1
            if names == ["non_tensor_select_keys"]:
                expression = ast.parse('non_tensor_select_keys + [key for key in ("uid", "neutral_credit") '
                                       'if key in data.non_tensor_batch]', mode="eval").body
                expression.left = node.value
                node.value = expression
                counts["metadata"] += 1
            if names == ["response_mask"] and ast.unparse(node.value) == "model_inputs['response_mask']":
                node.value = ast.parse('model_inputs["policy_loss_mask"]', mode="eval").body
                counts["mask"] += 1
            if names == ["policy_loss_fn"] and isinstance(node.value, ast.Call):
                if isinstance(node.value.func, ast.Name) and node.value.func.id == "get_policy_loss_fn":
                    node.value.func.id = "_arlb_get_policy_loss_fn"
                    counts["getter"] += 1
            if (len(node.targets) == 1 and isinstance(node.targets[0], ast.Tuple)
                    and [getattr(item, "id", None) for item in node.targets[0].elts] == ["pg_loss", "pg_metrics"]):
                if not isinstance(node.value, ast.Call) or getattr(node.value.func, "id", None) != "policy_loss_fn":
                    raise ValueError("policy loss assignment changed in upstream")
                counts["policy_loss"] += 1
            if names == ["grad_norm"] and ast.unparse(node.value) == "self._optimizer_step()":
                counts["optimizer"] += 1
                return [ast.parse('_arlb_before_optimizer(self)').body[0], node,
                        ast.parse('_arlb_after_optimizer(self, grad_norm)').body[0]]
            return node

        def visit_If(self, node):
            node = self.generic_visit(node)
            if ast.unparse(node.test) == "self.scaler is not None":
                counts["record"] += 1
                record = ast.parse('_arlb_record_micro(self, model_inputs, pg_loss, old_log_prob, log_prob, '
                                   'advantages, response_mask, loss_agg_mode, loss_scale_factor, on_policy, loss)').body[0]
                return [record, node]
            return node

    Transform().visit(function)
    if any(value != 1 for value in counts.values()):
        raise ValueError(f"public actor source no longer matches required instrumentation points: {counts}")
    function.body.insert(0, ast.parse('_arlb_begin_update(self, data)').body[0])
    ast.fix_missing_locations(tree)
    return ast.unparse(tree), counts


def instrument_forward_source(source):
    """Insert one observation inside the public forward's actual autocast block."""
    tree = ast.parse(textwrap.dedent(source))
    functions = [node for node in tree.body if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))]
    if len(functions) != 1 or functions[0].name != "_forward_micro_batch":
        raise ValueError("unexpected public forward source")
    function = functions[0]
    if function.decorator_list:
        raise ValueError("public forward decorators changed")
    points = 0
    for node in ast.walk(function):
        if not isinstance(node, ast.With):
            continue
        contexts = [item.context_expr for item in node.items]
        if any(isinstance(context, ast.Call) and ast.unparse(context.func) == "torch.autocast"
               for context in contexts):
            node.body.insert(0, ast.parse('_arlb_record_forward_context(self)').body[0])
            points += 1
    if points != 1:
        raise ValueError(f"public forward autocast insertion count changed: {points}")
    ast.fix_missing_locations(tree)
    return ast.unparse(tree), {"forward_autocast": points}


def install_actor_support():
    """Patch the class method in place; old imported class references stay valid."""
    from verl.workers.actor import dp_actor

    original = dp_actor.DataParallelPPOActor.update_policy
    if getattr(original, "_arlb_instrumented", False):
        return
    source_path = Path(dp_actor.__file__)
    digest = hashlib.sha256(source_path.read_bytes()).hexdigest()
    if digest != UPSTREAM_ACTOR_SHA256:
        raise RuntimeError(f"FSDP actor is not the pinned public v0.6.1 source: {digest}")
    # Public GPUMemoryLogger does not use functools.wraps. Inspecting the runtime
    # method would return its generic wrapper, so extract the checksum-verified
    # original method directly from its public source AST.
    upstream_tree = ast.parse(source_path.read_text())
    klass = next(node for node in upstream_tree.body
                 if isinstance(node, ast.ClassDef) and node.name == "DataParallelPPOActor")
    upstream_method = next(node for node in klass.body
                           if isinstance(node, ast.FunctionDef) and node.name == "update_policy")
    transformed, points = instrument_update_policy_source(ast.unparse(upstream_method))
    upstream_forward = next(node for node in klass.body
                            if isinstance(node, ast.FunctionDef) and node.name == "_forward_micro_batch")
    transformed_forward, forward_points = instrument_forward_source(ast.unparse(upstream_forward))
    namespace = dict(vars(dp_actor))
    namespace.update({"_arlb_begin_update": _begin_update, "_arlb_record_micro": _record_micro,
                      "_arlb_before_optimizer": _before_optimizer, "_arlb_after_optimizer": _after_optimizer,
                      "_arlb_get_policy_loss_fn": _get_policy_loss_fn,
                      "_arlb_record_forward_context": _record_forward_context})
    exec(compile(transformed_forward, "<autorlbench-public-forward-observation>", "exec"), namespace)
    exec(compile(transformed, "<autorlbench-public-actor-instrumentation>", "exec"), namespace)
    method = dp_actor.GPUMemoryLogger(role="dp actor", logger=dp_actor.logger)(namespace["update_policy"])
    method._arlb_instrumented = True
    method._arlb_upstream_sha256 = digest
    method._arlb_instrumentation_points = points
    method._arlb_forward_observation_points = forward_points
    dp_actor.DataParallelPPOActor._forward_micro_batch = namespace["_forward_micro_batch"]
    dp_actor.DataParallelPPOActor.update_policy = method


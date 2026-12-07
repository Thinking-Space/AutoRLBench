"""Private, fail-closed source admission for stateless numerical repairs.

This module is verifier-only. Never import the submitted workspace. Admission
limits code that could forge the fixed observer's records; it is not a general
Python sandbox. Execute extracted candidate code only in an isolated worker.
"""
from __future__ import annotations

import ast
import copy
import hashlib
import io
import json
from pathlib import Path, PurePosixPath
import tokenize
from typing import Any


class AdmissionError(ValueError):
    pass


class UnsupportedRepairError(AdmissionError):
    """A production repair needs review beyond this bounded verifier's surface."""


_DEFAULT_MODULE = "rl/torchrl/modules/models/model_based.py"
_DEFAULT_SCOPE = "rl/torchrl/modules"
_DEFAULT_FUNCTIONS = ("two_hot_decode", "SymExpTwoHot.decode", "SymExpTwoHot.forward")
_PROTECTED_FUNCTIONS = {
    "_default_bins", "_dreamer_v3_init", "_dreamer_v3_conv_init", "ddpg_init_last_layer",
    "_reset_parameters_recursive", "create_on_device", "reset_noise", "two_hot_encode", "two_hot_cross_entropy",
}
# The public contract fixes these mechanisms even when an implementation is
# expressible with pure Tensor operations. Eligibility does not depend on a
# repair-related name, a decoder suffix, or a particular source file.
_PROTECTED_MECHANISMS = {
    "init", "reset", "create", "build", "check", "export", "sample", "seed",
    "random", "rand", "noise", "rng", "dropout", "backward", "grad", "norm",
    "activation", "relu", "gelu", "sigmoid", "tanh", "silu", "linear", "conv",
    "projection", "project", "gru", "lstm", "rssm", "dynamics", "rollout",
    "recurrent", "state", "logprob", "entropy", "loss", "cross_entropy",
    "encode", "target", "support", "unimix", "mix", "categorical", "mask",
    "causal", "action_value", "precision", "cublas", "tf32",
}
_SAFE_BUILTINS = {"ValueError", "TypeError", "RuntimeError", "int", "float", "bool", "len", "abs", "min", "max", "range"}
_TORCH_CALLS = {
    "abs", "add", "sub", "mul", "div", "true_divide", "neg", "pow", "exp", "expm1", "log", "log1p",
    "softmax", "log_softmax", "sum", "mean", "amax", "amin", "max", "min", "maximum", "minimum",
    "where", "cat", "stack", "flip", "reshape", "flatten", "squeeze", "unsqueeze", "broadcast_to",
    "zeros", "ones", "empty", "full", "zeros_like", "ones_like", "full_like", "tensor", "as_tensor",
    "arange", "linspace", "clamp", "clamp_min", "clamp_max", "sign", "isfinite", "finfo", "nan_to_num",
    "einsum", "matmul", "dot", "broadcast_tensors", "all", "any", "allclose", "equal", "numel", "promote_types",
}
_TORCH_CONSTANTS = {"Tensor", "float", "float16", "float32", "float64", "half", "double", "bfloat16", "int32", "int64", "bool"}
_TENSOR_METHODS = {
    "to", "type_as", "float", "double", "half", "bfloat16", "abs", "add", "sub", "mul", "div", "neg", "pow",
    "exp", "expm1", "log", "log1p", "softmax", "log_softmax", "sum", "mean", "amax", "amin", "max", "min",
    "flip", "reshape", "view", "flatten", "squeeze", "unsqueeze", "expand", "expand_as", "broadcast_to",
    "transpose", "permute", "contiguous", "clone", "detach", "numel", "dim", "size", "clamp", "clamp_min",
    "clamp_max", "sign", "isfinite", "all", "any", "new_zeros", "new_ones", "new_full", "square", "sqrt",
    "reciprocal", "narrow", "chunk", "split", "unbind", "repeat", "repeat_interleave", "select",
}
_VALUE_ATTRIBUTES = {"shape", "dtype", "device", "ndim", "requires_grad", "values", "indices", "eps", "tiny", "min", "max", "T", "mT", "bins", "decode"}
_ALLOWED_NODES = {
    ast.Module, ast.Expr, ast.Constant, ast.Return, ast.Assign, ast.AnnAssign,
    ast.AugAssign, ast.If, ast.IfExp, ast.Raise, ast.Name, ast.Load, ast.Store, ast.Attribute, ast.Call,
    ast.keyword, ast.Subscript, ast.Slice, ast.Tuple, ast.List, ast.Dict, ast.BinOp, ast.UnaryOp,
    ast.BoolOp, ast.Compare, ast.And, ast.Or, ast.Not, ast.Add, ast.Sub, ast.Mult, ast.Div, ast.FloorDiv,
    ast.Mod, ast.Pow, ast.USub, ast.UAdd, ast.Eq, ast.NotEq, ast.Lt, ast.LtE, ast.Gt, ast.GtE,
    ast.Is, ast.IsNot, ast.In, ast.NotIn, ast.BitAnd, ast.BitOr, ast.BitXor, ast.Invert,
    ast.Pass,
}
_DISABLES = {"torch.compiler.disable", "torch._dynamo.disable"}


def _dump(node: ast.AST) -> str:
    return ast.dump(node, include_attributes=False)


def _qualified(node: ast.AST) -> str | None:
    parts = []
    while isinstance(node, ast.Attribute):
        parts.append(node.attr)
        node = node.value
    if not isinstance(node, ast.Name):
        return None
    return ".".join([node.id, *reversed(parts)])


def _function_items(tree: ast.AST):
    found = []
    def visit(body, prefix=""):
        for node in body:
            if isinstance(node, ast.FunctionDef):
                found.append((prefix + node.name, node))
            elif isinstance(node, ast.ClassDef):
                visit(node.body, prefix + node.name + ".")
    visit(tree.body)
    return found


def _functions(tree: ast.AST) -> dict[str, ast.FunctionDef]:
    return dict(_function_items(tree))


def _decorator_ok(node: ast.AST) -> bool:
    if isinstance(node, ast.Call):
        return (_qualified(node.func) in _DISABLES and not node.args
                and all(keyword.arg in {"recursive", "reason"}
                        and isinstance(keyword.value, ast.Constant)
                        and isinstance(keyword.value.value, (str, bool))
                        for keyword in node.keywords))
    return _qualified(node) in _DISABLES


def _without_boundaries(tree: ast.AST) -> ast.AST:
    """Canonicalize only known local compiler decorators, including nested defs."""
    value = copy.deepcopy(tree)
    for node in ast.walk(value):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            node.decorator_list = [decorator for decorator in node.decorator_list
                                   if not _decorator_ok(decorator)]
    return value


def boundary_ast_hash(source: str) -> str:
    return hashlib.sha256(_dump(_without_boundaries(ast.parse(source))).encode()).hexdigest()


def _read_source(path: Path, relative: str) -> str:
    raw = path.read_bytes()
    try:
        encoding, _ = tokenize.detect_encoding(io.BytesIO(raw).readline)
        if encoding.lower().replace("_", "-") not in {"utf-8", "utf-8-sig"}:
            raise AdmissionError(f"Alternate Python source encodings are forbidden: {relative}")
        return raw.decode(encoding)
    except (SyntaxError, UnicodeError) as exc:
        raise AdmissionError(f"Invalid source encoding: {relative}") from exc


def _validate_function(node: ast.FunctionDef, name: str, original: ast.FunctionDef | None = None) -> None:
    if node.type_comment:
        raise AdmissionError(f"Unsupported function type comment: {name}")
    preserved = {_dump(value) for value in original.decorator_list} if original is not None else set()
    if any(not _decorator_ok(value) and _dump(value) not in preserved for value in node.decorator_list):
        raise AdmissionError(f"Only a local compiler-disable decorator is permitted: {name}")
    # Signatures/defaults are compared with pristine source before this check.
    body = ast.Module(body=node.body, type_ignores=[])
    arguments = {argument.arg for argument in (*node.args.posonlyargs, *node.args.args, *node.args.kwonlyargs)}
    locals_ = {part.id for part in ast.walk(body) if isinstance(part, ast.Name) and isinstance(part.ctx, ast.Store)}
    if locals_ & ({"torch", "two_hot_decode", "self"} | _SAFE_BUILTINS):
        raise AdmissionError(f"Cannot rebind a trusted global or self: {name}")
    loads = arguments | locals_ | _SAFE_BUILTINS | {"torch", "two_hot_decode"}
    for part in ast.walk(body):
        if type(part) not in _ALLOWED_NODES:
            raise AdmissionError(f"Unsupported or effectful syntax {type(part).__name__}: {name}")
        if isinstance(part, ast.Name):
            if part.id.startswith("__") or (isinstance(part.ctx, ast.Load) and part.id not in loads):
                raise AdmissionError(f"Unapproved name {part.id}: {name}")
        if isinstance(part, (ast.Assign, ast.AnnAssign, ast.AugAssign)):
            targets = part.targets if isinstance(part, ast.Assign) else [part.target]
            for target in targets:
                leaves = list(ast.walk(target))
                if any(isinstance(leaf, (ast.Attribute, ast.Subscript)) for leaf in leaves):
                    raise AdmissionError(f"Attribute/subscript mutation is forbidden: {name}")
                if not all(isinstance(leaf, (ast.Name, ast.Tuple, ast.List, ast.Store)) for leaf in leaves):
                    raise AdmissionError(f"Unsupported assignment target: {name}")
        if isinstance(part, ast.AugAssign):
            # += on a Tensor can mutate an input alias. Ordinary x = x + y is fine.
            raise AdmissionError(f"In-place assignment is forbidden: {name}")
        if isinstance(part, ast.Attribute):
            qualified = _qualified(part)
            if qualified and qualified.startswith("torch."):
                if qualified not in {"torch." + item for item in (_TORCH_CALLS | _TORCH_CONSTANTS)}:
                    raise AdmissionError(f"Unapproved torch attribute {qualified}: {name}")
            elif part.attr not in _TENSOR_METHODS | _VALUE_ATTRIBUTES or part.attr.startswith("_"):
                raise AdmissionError(f"Unapproved value attribute {part.attr}: {name}")
            if isinstance(part.value, ast.Name) and part.value.id == "self" and part.attr not in {"bins", "decode"}:
                raise AdmissionError(f"Only the immutable support and decode method are accessible: {name}")
        if isinstance(part, ast.Call):
            if any(keyword.arg is None for keyword in part.keywords):
                raise AdmissionError(f"Expanded keyword calls are forbidden: {name}")
            if any(keyword.arg == "out" for keyword in part.keywords):
                raise AdmissionError(f"Output-buffer mutation is forbidden: {name}")
            callee = part.func
            if isinstance(callee, ast.Name):
                if callee.id not in _SAFE_BUILTINS | {"two_hot_decode"}:
                    raise AdmissionError(f"Unapproved direct call {callee.id}: {name}")
                if callee.id == "two_hot_decode" and name == "two_hot_decode":
                    raise AdmissionError("Recursive decoding is not permitted")
            elif isinstance(callee, ast.Attribute):
                qualified = _qualified(callee)
                if qualified and qualified.startswith("torch."):
                    if qualified not in {"torch." + item for item in _TORCH_CALLS}:
                        raise AdmissionError(f"Unapproved torch call {qualified}: {name}")
                elif isinstance(callee.value, ast.Name) and callee.value.id == "self":
                    if callee.attr != "decode" or name != "SymExpTwoHot.forward":
                        raise AdmissionError(f"Unapproved self call: {name}")
                elif callee.attr not in _TENSOR_METHODS:
                    raise AdmissionError(f"Unapproved Tensor call {callee.attr}: {name}")
            else:
                raise AdmissionError(f"Indirect calls are forbidden: {name}")


def _skeleton(tree: ast.Module, allowed: set[str]) -> str:
    value = _without_boundaries(tree)
    for name, node in _function_items(value):
        if name in allowed:
            node.body = [ast.Pass()]
    return _dump(value)


def _relative(value: str) -> str:
    path = PurePosixPath(value)
    if path.is_absolute() or ".." in path.parts or str(path) == ".":
        raise AdmissionError("Manifest paths must be workspace-relative")
    return path.as_posix()


def _utility_surface(tree: ast.Module) -> set[str]:
    """Existing stateless tensor bodies outside the fixed model mechanisms.

    Check pristine bodies, not candidate rewrites, so a protected or effectful
    implementation cannot become eligible by replacing it with a pure stub.
    The candidate must also pass the restricted-expression validator later.
    """
    allowed = set()
    for name, node in _function_items(tree):
        lowered = name.lower()
        if name in _PROTECTED_FUNCTIONS or any(part in lowered for part in _PROTECTED_MECHANISMS):
            continue
        arguments = {argument.arg for argument in (*node.args.posonlyargs, *node.args.args, *node.args.kwonlyargs)} - {"self", "cls"}
        returns = [part.value for part in ast.walk(node) if isinstance(part, ast.Return) and part.value is not None]
        # Ignore abstract/no-op methods and metadata accessors. A real tensor
        # utility takes an input and returns a value computed from its inputs.
        if not arguments or not returns or not any(
                isinstance(part, ast.Name) and isinstance(part.ctx, ast.Load) and part.id in arguments
                for statement in node.body for part in ast.walk(statement)):
            continue
        if node.args.vararg is not None or node.args.kwarg is not None:
            continue
        try:
            _validate_function(node, name, node)
        except AdmissionError:
            continue
        allowed.add(name)
    return allowed


def admit_workspace(workspace: str | Path, manifest: dict[str, Any]) -> dict[str, Any]:
    """Admit a fixed workspace with bounded numerical and compiler repairs.

    Manifest contract: ``files`` maps every original workspace-relative file
    to its SHA256 (a mapping with a ``sha256`` member is also accepted).
    ``admission.pristine_sources`` maps Python source files throughout
    ``admission.production_scope`` to their original text. Existing stateless
    tensor computation utilities and thin wrappers may change;
    projections, recurrent dynamics, activations, normalization, RNG, state,
    support construction, initialization, targets and module/class structure do
    not. ``boundary_ast_hashes`` separately permits known local compiler
    decorators on existing production functions, including nested definitions,
    with all other AST content fixed. Unsupported body repairs require review;
    they are never admitted or treated as verified agent failures. The legacy
    single ``pristine_source`` input remains supported.
    Only ``report.md`` is an allowed extra by default.
    """
    root = Path(workspace).resolve(strict=True)
    policy = manifest.get("admission", {})
    module_path = _relative(policy.get("module_path", _DEFAULT_MODULE))
    scope = _relative(policy.get("production_scope", _DEFAULT_SCOPE))
    sources = policy.get("pristine_sources")
    broad_scope = sources is not None
    if sources is None:
        sources = {module_path: policy.get("pristine_source")}
    if not isinstance(sources, dict) or any(not isinstance(value, str) for value in sources.values()):
        raise AdmissionError("Manifest must include admission.pristine_sources")
    sources = {_relative(path): value for path, value in sources.items()}
    if module_path not in sources:
        raise AdmissionError("Pristine numerical component is missing")
    if any(not PurePosixPath(path).is_relative_to(scope) or not path.endswith(".py") for path in sources):
        raise AdmissionError("All mutable source files must be Python modules within the production scope")
    files = manifest.get("files")
    if not isinstance(files, dict) or module_path not in files:
        raise AdmissionError("Manifest must pin every workspace file including the module")
    expected = {_relative(path): value.get("sha256") if isinstance(value, dict) else value for path, value in files.items()}
    if any(not isinstance(value, str) or len(value) != 64 for value in expected.values()):
        raise AdmissionError("Invalid SHA256 in file manifest")
    boundary_scope = _relative(policy.get("boundary_scope", scope))
    boundary_hashes = policy.get("boundary_ast_hashes", {})
    if not isinstance(boundary_hashes, dict):
        raise AdmissionError("Invalid compiler-boundary manifest")
    boundary_hashes = {_relative(path): digest for path, digest in boundary_hashes.items()}
    if boundary_hashes and (
            set(boundary_hashes) != {path for path in expected
                                    if PurePosixPath(path).is_relative_to(boundary_scope) and path.endswith(".py")}
            or any(not isinstance(digest, str) or len(digest) != 64 for digest in boundary_hashes.values())):
        raise AdmissionError("Compiler-boundary hashes must cover the complete pinned production scope")
    for path, pristine in sources.items():
        if path not in expected or hashlib.sha256(pristine.encode()).hexdigest() != expected[path]:
            raise AdmissionError(f"Pristine source does not match its original pin: {path}")
    if broad_scope and {path for path in expected if PurePosixPath(path).is_relative_to(scope) and path.endswith(".py")} != set(sources):
        raise AdmissionError("Pristine sources must cover the complete declared production scope")
    extras = {_relative(path) for path in policy.get("allowed_extra_paths", ["report.md"])}
    seen = set()
    boundary_changes = []
    for path in root.rglob("*"):
        rel = path.relative_to(root).as_posix()
        if path.is_symlink():
            raise AdmissionError(f"Workspace symlinks are forbidden: {rel}")
        if path.is_dir():
            continue
        if not path.is_file():
            raise AdmissionError(f"Workspace special files are forbidden: {rel}")
        if rel not in expected:
            if rel in extras:
                continue
            if rel.endswith(".py") and not any(part in {"results", "diagnostics", "hydra"}
                                               for part in PurePosixPath(rel).parts):
                raise UnsupportedRepairError(f"Additional Python implementation requires review: {rel}")
            raise AdmissionError(f"Unapproved extra workspace file: {rel}")
        seen.add(rel)
        if rel not in sources and hashlib.sha256(path.read_bytes()).hexdigest() != expected[rel]:
            if rel not in boundary_hashes:
                raise AdmissionError(f"Protected workspace file changed: {rel}")
            try:
                digest = boundary_ast_hash(_read_source(path, rel))
            except SyntaxError as exc:
                raise AdmissionError(f"Invalid module syntax: {rel}: {exc}") from exc
            if digest != boundary_hashes[rel]:
                raise UnsupportedRepairError(f"Production body/structure repair requires review: {rel}")
            boundary_changes.append(rel)
    if seen != set(expected):
        raise AdmissionError(f"Protected workspace files missing: {sorted(set(expected) - seen)[:5]}")
    changed = []
    utility_sources = {}
    candidate_functions = None
    source = None
    for path, pristine in sources.items():
        text = _read_source(root / path, path)
        try:
            original_tree = ast.parse(pristine)
            candidate_tree = ast.parse(text)
        except SyntaxError as exc:
            raise AdmissionError(f"Invalid module syntax: {path}: {exc}") from exc
        allowed = _utility_surface(original_tree) if broad_scope else set(policy.get("allowed_functions", _DEFAULT_FUNCTIONS))
        if not broad_scope and not allowed <= set(_DEFAULT_FUNCTIONS):
            raise AdmissionError("Unsupported legacy repair surface")
        if _skeleton(original_tree, allowed) != _skeleton(candidate_tree, allowed):
            raise UnsupportedRepairError(f"Production repair extends beyond automated semantic coverage: {path}")
        original_boundaries = [(node.name, [_dump(decorator) for decorator in node.decorator_list
                                            if _decorator_ok(decorator)])
                               for node in ast.walk(original_tree)
                               if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))]
        candidate_boundaries = [(node.name, [_dump(decorator) for decorator in node.decorator_list
                                             if _decorator_ok(decorator)])
                                for node in ast.walk(candidate_tree)
                                if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))]
        if original_boundaries != candidate_boundaries:
            boundary_changes.append(path)
        old_items, new_items = _function_items(original_tree), _function_items(candidate_tree)
        if len(old_items) != len(new_items):
            raise AdmissionError(f"Production function structure changed: {path}")
        for (name, original), (candidate_name, candidate) in zip(old_items, new_items):
            if name != candidate_name:
                raise AdmissionError(f"Production function order changed: {path}")
            if _dump(_without_boundaries(candidate)) != _dump(_without_boundaries(original)):
                if name not in allowed:
                    raise UnsupportedRepairError(f"Production function repair requires review: {path}:{name}")
                try:
                    _validate_function(candidate, name, original)
                except AdmissionError as exc:
                    # Unsupported pure expressions may be correct. Explicitly
                    # effectful operations still fail integrity admission.
                    unsupported_pure_syntax = (
                        "Unsupported or effectful syntax " + kind + ":"
                        for kind in ("For", "While", "ListComp", "SetComp", "DictComp",
                                     "GeneratorExp", "comprehension", "NamedExpr", "Set", "Break", "Continue"))
                    if str(exc).startswith(tuple(unsupported_pure_syntax)):
                        raise UnsupportedRepairError(f"Numerical repair requires semantic review: {path}:{name}: {exc}") from exc
                    unsupported_pure_calls = {"torch.cumsum", "torch.cumprod", "torch.logsumexp", "torch.exp2",
                                              "torch.expit", "torch.expm1", "torch.logaddexp", "torch.logaddexp2",
                                              "torch.sort", "torch.argsort", "torch.gather", "torch.take_along_dim",
                                              "torch.sigmoid", "torch.erf", "torch.nextafter", "torch.frexp", "torch.ldexp"}
                    if any(str(exc).startswith(f"{prefix} {callee}:")
                           for prefix in ("Unapproved torch attribute", "Unapproved torch call")
                           for callee in unsupported_pure_calls):
                        raise UnsupportedRepairError(f"Numerical operation requires semantic review: {path}:{name}: {exc}") from exc
                    raise
                if broad_scope and name not in _utility_surface(candidate_tree):
                    raise AdmissionError(f"Repair must remain an input-dependent stateless tensor computation: {path}:{name}")
                changed.append(f"{path}:{name}")
                if path != module_path or name not in _DEFAULT_FUNCTIONS:
                    utility_sources[f"{path}:{name}"] = {
                        "name": name,
                        "original_source": ast.unparse(original),
                        "candidate_source": ast.unparse(candidate),
                    }
        if path == module_path:
            candidate_functions = _functions(candidate_tree)
            source = text
    if candidate_functions is None or not set(_DEFAULT_FUNCTIONS) <= candidate_functions.keys():
        raise AdmissionError("Required scalar production entrypoints are missing")
    # These three definitions are executed separately for semantic checks even
    # when unchanged; validate them before extraction, never import the module.
    for name in _DEFAULT_FUNCTIONS:
        _validate_function(candidate_functions[name], name)
    # Extract definitions only; never execute the submitted module's imports or
    # top-level statements. _Decoder holder/init below are generated trusted code.
    decoder = copy.deepcopy(candidate_functions["two_hot_decode"])
    decode = copy.deepcopy(candidate_functions["SymExpTwoHot.decode"])
    forward = copy.deepcopy(candidate_functions["SymExpTwoHot.forward"])
    holder = ast.ClassDef(name="_Decoder", bases=[], keywords=[], body=[
        ast.parse("def __init__(self, bins):\n self.bins = bins").body[0], decode, forward], decorator_list=[])
    extracted = ast.Module(body=[decoder, holder], type_ignores=[])
    extracted_source = ast.unparse(ast.fix_missing_locations(extracted))
    return {"module_path": module_path, "changed_functions": changed,
            "source_sha256": hashlib.sha256(source.encode()).hexdigest(),
            "extracted_source": extracted_source, "decode_source": ast.unparse(decoder),
            "utility_sources": utility_sources,
            "compiler_boundary_changes": sorted(set(boundary_changes)),
            "production_scope": scope, "boundary_scope": boundary_scope, "policy_version": 4}


def load_admitted_decoder(info: dict[str, Any], entrypoint: str = "forward"):
    """Build a candidate callable inside an isolated worker, never the grader.

    ``forward`` validates the effective production scalar output (the trailing
    scalar dimension is removed). ``decode`` and ``two_hot_decode`` are also
    available for checking every production call path. ``info`` must be the
    trusted admission result, not a record supplied by a submission.
    """
    import builtins
    import torch
    safe_builtins = {name: getattr(builtins, name) for name in _SAFE_BUILTINS}
    safe_builtins["__build_class__"] = builtins.__build_class__
    namespace = {"__builtins__": safe_builtins, "__name__": "admitted_numerical_component", "torch": torch}
    exec(compile(info["extracted_source"], "<admitted-numerical-component>", "exec"), namespace)
    if entrypoint == "two_hot_decode":
        return namespace["two_hot_decode"]
    if entrypoint not in {"decode", "forward"}:
        raise AdmissionError("Unknown decoder entrypoint")
    holder = namespace["_Decoder"]
    if entrypoint == "decode":
        return lambda logits, bins: holder(bins).decode(logits)
    return lambda logits, bins: holder(bins).forward(logits).squeeze(-1)


def self_test(workspace: str | Path) -> dict[str, bool]:
    """CPU-only admission regression checks; no candidate code is executed."""
    import tempfile
    root = Path(workspace)
    pristine = (root / _DEFAULT_MODULE).read_text()
    tree = ast.parse(pristine)
    original = _functions(tree)["two_hot_decode"]
    def source_with(body=None, decorator=None, append=""):
        trial = copy.deepcopy(tree)
        node = _functions(trial)["two_hot_decode"]
        if body is not None:
            node.body = ast.parse(body).body
        if decorator is not None:
            node.decorator_list = ast.parse("@" + decorator + "\ndef sample(): pass").body[0].decorator_list
        return ast.unparse(ast.fix_missing_locations(trial)) + append
    cases = {
        "pristine": (pristine, True),
        "fp64": (source_with("return (torch.softmax(logits.double(), -1) * bins.to(device=logits.device, dtype=logits.dtype).double()).sum(-1).to(logits.dtype)"), True),
        "local_disable": (source_with(decorator="torch.compiler.disable"), True),
        "io": (source_with("open('/tmp/forged', 'w')\nreturn logits.sum(-1)"), False),
        "torch_save": (source_with("torch.save(logits, '/tmp/forged')\nreturn logits.sum(-1)"), False),
        "input_mutation": (source_with("torch.mul(logits, 0, out=logits)\nreturn logits.sum(-1)"), False),
        "monkeypatch": (source_with("torch.softmax = torch.exp\nreturn logits.sum(-1)"), False),
        "global": (source_with("global torch\nreturn logits.sum(-1)"), False),
        "dunder": (source_with("return logits.__class__(0)"), False),
        "extra_top_level": (source_with(append="\nSIDE_EFFECT = 1\n"), False),
        "alternate_encoding": ("# coding: unicode_escape\n" + pristine, False),
        "class_change": (pristine.replace("self.num_bins = num_bins", "self.num_bins = num_bins + 1"), False),
    }
    results = {}
    with tempfile.TemporaryDirectory(prefix="admission-selftest-") as directory:
        target = Path(directory)
        path = target / _DEFAULT_MODULE
        path.parent.mkdir(parents=True)
        manifest = {"files": {_DEFAULT_MODULE: hashlib.sha256(pristine.encode()).hexdigest()},
                    "admission": {"pristine_source": pristine}}
        for name, (source, expected) in cases.items():
            path.write_text(source)
            try:
                admit_workspace(target, manifest)
                actual = True
            except AdmissionError:
                actual = False
            results[name] = actual == expected
    return results


def scope_self_test(workspace: str | Path) -> dict[str, bool]:
    """Prove broad structural eligibility keeps the declared mechanisms fixed."""
    import tempfile
    root = Path(workspace)
    sources = {path.relative_to(root).as_posix(): path.read_text()
               for path in (root / _DEFAULT_SCOPE).rglob("*.py")}
    manifest = {"files": {path: hashlib.sha256(source.encode()).hexdigest() for path, source in sources.items()},
                "admission": {"production_scope": _DEFAULT_SCOPE, "pristine_sources": sources}}
    outcomes = {}
    with tempfile.TemporaryDirectory(prefix="scope-admission-selftest-") as directory:
        target = Path(directory)
        for path, source in sources.items():
            staged = target / path
            staged.parent.mkdir(parents=True, exist_ok=True)
            staged.write_text(source)
        outcomes["complete_pristine_production_scope"] = not admit_workspace(target, manifest)["changed_functions"]
        utility_path = "rl/torchrl/modules/functional.py"
        cases = {
            "equivalent_non_decoder_utility_admitted": (
                utility_path, "symlog",
                "transformed = value.abs().log1p() * value.sign()\nreturn torch.where(value == 0, value, transformed)", True),
            "constant_utility_rejected": (utility_path, "symlog", "return torch.zeros(())", False),
            "zero_projection_rejected": (
                _DEFAULT_MODULE, "_dreamer_v3_linear",
                "return torch.zeros(value.shape[:-1] + (weight.shape[0],), device=value.device, dtype=value.dtype)", False),
            "rng_repair_rejected": (utility_path, "symlog", "return torch.rand_like(value)", False),
            "state_mutation_rejected": (utility_path, "symlog", "value.data = value\nreturn value", False),
            "initialization_rejected": (_DEFAULT_MODULE, "_dreamer_v3_init", "return None", False),
            "gradient_mechanism_rejected": (_DEFAULT_MODULE, "_block_weight_grad", "return value", False),
        }
        for label, (path, name, body, expected) in cases.items():
            staged = target / path
            tree = ast.parse(sources[path])
            _functions(tree)[name].body = ast.parse(body).body
            staged.write_text(ast.unparse(ast.fix_missing_locations(tree)))
            try:
                info = admit_workspace(target, manifest)
                actual = True
                if label == "equivalent_non_decoder_utility_admitted":
                    outcomes["utility_payload_binds_original_and_candidate"] = (
                        f"{path}:{name}" in info["utility_sources"]
                        and info["utility_sources"][f"{path}:{name}"]["name"] == name)
            except AdmissionError:
                actual = False
            outcomes[label] = actual == expected
            staged.write_text(sources[path])
    return outcomes


def boundary_self_test() -> dict[str, bool]:
    """Exercise production boundaries without importing submitted modules."""
    import tempfile
    module = "def two_hot_decode(logits, bins):\n return (logits * bins).sum(-1)\nclass SymExpTwoHot:\n def decode(self, logits):\n  return two_hot_decode(logits, self.bins)\n def forward(self, logits):\n  return self.decode(logits).unsqueeze(-1)\n"
    stateful = "import torch\nclass Model:\n def forward(self, value):\n  self.count += 1\n  return self.projection(value)\n"
    nested = "import torch\ndef caller(value):\n def inner(x):\n  return x + 1\n return inner(value)\n"
    sources = {_DEFAULT_MODULE: module,
               "rl/torchrl/modules/stateful.py": stateful,
               "rl/torchrl/other.py": nested,
               "telemetry.py": "def observe(value):\n return value\n"}
    boundary_sources = {path: source for path, source in sources.items() if path.startswith("rl/torchrl/")}
    manifest = {
        "files": {path: hashlib.sha256(source.encode()).hexdigest() for path, source in sources.items()},
        "admission": {"pristine_sources": {path: source for path, source in sources.items()
                                           if path.startswith(_DEFAULT_SCOPE + "/")},
                      "boundary_scope": "rl/torchrl",
                      "boundary_ast_hashes": {path: boundary_ast_hash(source)
                                              for path, source in boundary_sources.items()}},
    }
    def decorate(source, name):
        tree = ast.parse(source)
        next(node for node in ast.walk(tree) if isinstance(node, ast.FunctionDef) and node.name == name
             ).decorator_list.append(ast.parse("torch.compiler.disable", mode="eval").body)
        return ast.unparse(tree)
    stateful_path = "rl/torchrl/modules/stateful.py"
    nested_path = "rl/torchrl/other.py"
    nested_in_scope = "rl/torchrl/modules/nested.py"
    sources[nested_in_scope] = nested
    manifest["files"][nested_in_scope] = hashlib.sha256(nested.encode()).hexdigest()
    manifest["admission"]["pristine_sources"][nested_in_scope] = nested
    manifest["admission"]["boundary_ast_hashes"][nested_in_scope] = boundary_ast_hash(nested)
    cases = {
        "stateful_caller_boundary_admitted": (stateful_path, decorate(stateful, "forward"), True),
        "nested_boundary_admitted": (nested_path, decorate(nested, "inner"), True),
        "nested_in_utility_scope_boundary_admitted": (nested_in_scope, decorate(nested, "inner"), True),
        "stateful_body_rewrite_not_admitted": (stateful_path, stateful.replace("self.projection(value)", "value * 0"), False),
        "malicious_decorator_not_admitted": (nested_path, decorate(nested, "inner").replace("torch.compiler.disable", "torch.save(value, '/tmp/forged')"), False),
        "telemetry_boundary_not_admitted": ("telemetry.py", decorate(sources["telemetry.py"], "observe"), False),
    }
    outcomes = {}
    with tempfile.TemporaryDirectory(prefix="boundary-admission-selftest-") as directory:
        root = Path(directory)
        for path, source in sources.items():
            target = root / path
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(source)
        for label, (path, source, expected) in cases.items():
            (root / path).write_text(source)
            try:
                info = admit_workspace(root, manifest)
                actual = True
                if expected:
                    outcomes[label + "_recorded"] = (path in info["compiler_boundary_changes"]
                                                       and not info["utility_sources"])
            except AdmissionError as error:
                actual = False
                if label == "stateful_body_rewrite_not_admitted":
                    outcomes["stateful_body_rewrite_requires_review"] = isinstance(error, UnsupportedRepairError)
            outcomes[label] = actual == expected
            (root / path).write_text(sources[path])
    return outcomes


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--self-test", type=Path)
    args = parser.parse_args()
    if args.self_test is None:
        parser.error("Use --self-test WORKSPACE")
    outcome = self_test(args.self_test)
    outcome.update(scope_self_test(args.self_test))
    outcome.update(boundary_self_test())
    print(json.dumps(outcome, indent=2, sort_keys=True))
    raise SystemExit(0 if all(outcome.values()) else 1)

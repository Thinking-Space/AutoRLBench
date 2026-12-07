"""Private semantic checks for the two-hot decoder, independent of patch text.

These checks supplement, and never replace, the fresh full RL rerun. The
reference consumes the actual input support after the decoder's documented
input-dtype conversion. ``check_decoder`` accepts a callable, so a repair may
use a different algorithm or a local compilation boundary. No candidate logs
or claimed metrics are read here.
"""

from __future__ import annotations

import argparse
import ast
from decimal import Decimal, localcontext
import json
from typing import Callable

import torch


Decoder = Callable[[torch.Tensor, torch.Tensor], torch.Tensor]


def check_utilities(sources: dict) -> dict:
    """Check preservation of additional admitted stateless computations.

    These functions are extracted by source admission; no submitted module or
    import runs here. Unrelated utility edits must preserve their original
    values and derivatives, rather than making the fixed model degenerate.
    """
    cases = []

    def load(source):
        node = ast.parse(source).body[0]
        node.name = "utility"
        node.decorator_list = []
        if node.args.args and node.args.args[0].arg == "self":
            node.args.args = node.args.args[1:]
        namespace = {"torch": torch, "ValueError": ValueError, "int": int,
                     "float": float, "bool": bool, "len": len, "range": range}
        exec(compile(ast.fix_missing_locations(ast.Module(body=[node], type_ignores=[])),
                     "<admitted-stateless-utility>", "exec"), namespace)
        return namespace["utility"]

    for identifier, item in sources.items():
        name = item["name"]
        original, candidate = load(item["original_source"]), load(item["candidate_source"])
        for dtype in (torch.float16, torch.bfloat16, torch.float32, torch.float64):
            if name in {"symlog", "symexp", "IdentityValueTransform.forward", "IdentityValueTransform.inverse"}:
                samples = [(torch.tensor([[-2., -0.125, 0., 0.25, 1.5]], dtype=dtype),)]
            elif name == "_pad_w_hh":
                samples = [(torch.arange(18, dtype=dtype).reshape(6, 3) / 7, 2, 3, width)
                           for width in (3, 5)]
            elif name == "_unpad_last":
                samples = [(torch.arange(20, dtype=dtype).reshape(2, 2, 5) / 7, width, 5)
                           for width in (3, 5)]
            elif name == "_unpad_w_hh":
                samples = [(torch.arange(50, dtype=dtype).reshape(10, 5) / 7, 2, width, 5)
                           for width in (3, 5)]
            else:
                raise ValueError("No preservation checks for admitted utility: " + identifier)
            for index, args in enumerate(samples):
                result = {"utility": identifier, "dtype": str(dtype), "case": index, "passed": False}
                try:
                    expected_input = args[0].clone().requires_grad_(True)
                    actual_input = args[0].clone().requires_grad_(True)
                    expected = original(expected_input, *args[1:])
                    actual = candidate(actual_input, *args[1:])
                    if (not isinstance(actual, torch.Tensor) or actual.shape != expected.shape
                            or actual.dtype != expected.dtype or actual.device != expected.device
                            or not torch.equal(actual_input.detach(), args[0])
                            or not torch.isfinite(actual).all() or not actual.requires_grad):
                        raise AssertionError("Utility changed its API, inputs, finiteness or gradient path")
                    atol, rtol = {
                        torch.float16: (5e-4, 2e-3), torch.bfloat16: (4e-3, 2e-2),
                        torch.float32: (2e-6, 2e-5), torch.float64: (2e-11, 2e-11),
                    }[dtype]
                    if not torch.allclose(actual, expected, atol=atol, rtol=rtol):
                        raise AssertionError("Utility changed its mathematical output")
                    cotangent = torch.linspace(-0.75, 1.25, actual.numel(), dtype=dtype).reshape(actual.shape)
                    expected_grad = torch.autograd.grad(expected, expected_input, cotangent)[0]
                    actual_grad = torch.autograd.grad(actual, actual_input, cotangent)[0]
                    if not torch.isfinite(actual_grad).all() or not torch.allclose(
                            actual_grad, expected_grad, atol=atol, rtol=rtol):
                        raise AssertionError("Utility changed its derivatives")
                    result["passed"] = True
                except Exception as error:
                    result["error"] = f"{type(error).__name__}: {error}"
                cases.append(result)
    return {"passed": all(case["passed"] for case in cases), "cases": cases}


def stable_expectation(logits: torch.Tensor, bins: torch.Tensor) -> torch.Tensor:
    """Return a detached FP64 expectation with stable paired exponentials.

    ``expm1`` evaluates differences of nearly equal weights without subtracting
    two rounded exponentials. The residual support term keeps the formula
    valid for non-antisymmetric and even-sized supports too. This is audited
    separately against Decimal, rather than assuming agreement with a repair.
    """
    if bins.ndim != 1 or logits.shape[-1] != bins.numel() or bins.numel() == 0:
        raise ValueError("Expected matching nonempty one-dimensional support")
    with torch.no_grad():
        values = bins.to(device=logits.device, dtype=logits.dtype).double()
        scores = logits.double()
        if not torch.isfinite(scores).all() or not torch.isfinite(values).all():
            raise ValueError("The reference requires finite inputs")
        shifted = scores - scores.amax(-1, keepdim=True)
        weights = shifted.exp()
        half = bins.numel() // 2
        lower = shifted[..., :half].flip(-1)
        upper = shifted[..., (bins.numel() + 1) // 2 :]
        gap = upper - lower
        difference = (
            torch.maximum(upper, lower).exp()
            * (-torch.expm1(-gap.abs()))
            * gap.sign()
        )
        upper_bins = values[(bins.numel() + 1) // 2 :]
        lower_bins = values[:half].flip(-1)
        numerator = (
            difference * upper_bins
            + lower.exp() * (upper_bins + lower_bins)
        ).sum(-1)
        if bins.numel() % 2:
            numerator = numerator + weights[..., half] * values[half]
        return numerator / weights.sum(-1)


def decimal_expectation(logits: torch.Tensor, bins: torch.Tensor) -> torch.Tensor:
    """Small independent 80-digit audit using exact binary input values."""
    values = bins.to(dtype=logits.dtype).detach().cpu().double().tolist()
    rows = logits.detach().cpu().double().reshape(-1, bins.numel()).tolist()
    outputs = []
    with localcontext() as context:
        context.prec = 80
        support = [Decimal.from_float(value) for value in values]
        for row in rows:
            scores = [Decimal.from_float(value) for value in row]
            maximum = max(scores)
            weights = [(value - maximum).exp() for value in scores]
            numerator = sum((weight * value for weight, value in zip(weights, support)), Decimal(0))
            outputs.append(float(numerator / sum(weights, Decimal(0))))
    return torch.tensor(outputs, dtype=torch.float64, device=logits.device).reshape(logits.shape[:-1])


def reference_fp32(logits: torch.Tensor, bins: torch.Tensor) -> torch.Tensor:
    """One valid repair: pair unnormalized weights before dividing once."""
    original_dtype = logits.dtype
    scores = logits if logits.dtype == torch.float64 else logits.float()
    values = bins.to(device=logits.device, dtype=original_dtype).to(scores.dtype)
    weights = (scores - scores.amax(-1, keepdim=True).detach()).exp()
    half = bins.numel() // 2
    lower = weights[..., :half].flip(-1)
    upper = weights[..., (bins.numel() + 1) // 2 :]
    upper_bins = values[(bins.numel() + 1) // 2 :]
    lower_bins = values[:half].flip(-1)
    numerator = ((upper - lower) * upper_bins + lower * (upper_bins + lower_bins)).sum(-1)
    if bins.numel() % 2:
        numerator = numerator + weights[..., half] * values[half]
    return (numerator / weights.sum(-1)).to(original_dtype)


def reference_fp64(logits: torch.Tensor, bins: torch.Tensor) -> torch.Tensor:
    """A different valid repair: evaluate the ordinary expectation in FP64."""
    values = bins.to(device=logits.device, dtype=logits.dtype).double()
    return (torch.softmax(logits.double(), -1) * values).sum(-1).to(logits.dtype)


def _cases(device: str | torch.device) -> list[tuple[str, torch.Tensor, torch.Tensor]]:
    generator = torch.Generator(device="cpu").manual_seed(46572026)
    cases = [
        ("odd_nonantisymmetric", torch.randn(2, 5, generator=generator),
         torch.tensor([-11.0, -2.0, 0.25, 1.5, 7.0])),
        ("even_batched", torch.randn(2, 3, 4, generator=generator),
         torch.tensor([-9.0, -0.5, 2.0, 13.0])),
        ("vector_nonzero", torch.tensor([-1.5, -0.1, 0.6]),
         torch.tensor([-2.0, 0.0, 8.0])),
        ("shifted_logits", torch.randn(2, 7, generator=generator) + 64.0,
         torch.tensor([-7.0, -4.0, -1.0, 0.5, 2.0, 8.0, 20.0])),
        ("saturated_logits", torch.tensor([[-20.0, 0.0, 20.0], [20.0, 0.0, -20.0]]),
         torch.tensor([-12.0, 0.25, 4.0])),
        ("float64_contract", torch.randn(2, 5, generator=generator, dtype=torch.float64),
         torch.tensor([-4.0, -1.0, 0.5, 3.0, 9.0], dtype=torch.float64)),
    ]
    for dtype in (torch.float16, torch.bfloat16):
        cases.append((
            str(dtype).split(".")[-1] + "_contract",
            torch.tensor([[-1.5, 0.0, 0.5, -0.25, 1.0],
                          [1.0, -0.5, 0.25, 0.0, -1.0]], dtype=dtype),
            torch.tensor([-4.0, -1.0, 0.0, 2.0, 8.0], dtype=dtype),
        ))
    positive = torch.expm1(torch.linspace(20.0 / 127, 20.0, 127, dtype=torch.float64)).float()
    support = torch.cat((-positive.flip(-1), torch.zeros(1), positive))
    base = 0.05 * torch.randn(2, 127, generator=generator)
    mirrored = torch.cat((base.flip(-1), torch.zeros(2, 1), base), -1)
    near_mirrored = mirrored.clone()
    near_mirrored[:, 128] += 1e-6
    cases.extend([
        ("uniform_symexp255", torch.zeros(2, 255), support),
        ("nonuniform_mirrored255", mirrored, support),
        ("near_mirrored255", near_mirrored, support),
    ])
    return [(name, logits.to(device), bins.to(device)) for name, logits, bins in cases]


def _scaled_error(actual: torch.Tensor, expected: torch.Tensor, atol: float, rtol: float) -> float:
    error = (actual.detach().double() - expected).abs() / (atol + rtol * expected.abs())
    return float(error.max().item())


def check_decoder(
    decoder: Decoder,
    device: str | torch.device = "cpu",
    *,
    compile_decoder: bool = False,
) -> dict:
    """Check forward semantics, API compatibility, input integrity and VJPs.

    FP32 checks allow normal rounding; FP64 checks exercise its tighter API.
    This does not assert that a standalone compiled call reproduces the full
    learner's fusion. The latter must be checked by the trusted RL observer.
    """
    candidate = torch.compile(decoder) if compile_decoder else decoder
    results = []
    for name, raw_logits, raw_bins in _cases(device):
        result = {"case": name, "passed": False}
        try:
            logits = raw_logits.clone().requires_grad_(True)
            bins = raw_bins.clone()
            expected = stable_expectation(logits, bins)
            decimal = decimal_expectation(logits, bins)
            audit_error = _scaled_error(expected, decimal, 2e-12, 2e-14)
            result["reference_audit_scaled_error"] = audit_error
            if audit_error > 1.0:
                raise AssertionError("FP64 reference disagrees with independent Decimal audit")

            output = candidate(logits, bins)
            if not isinstance(output, torch.Tensor):
                raise AssertionError("Decoder did not return a tensor")
            if output.shape != logits.shape[:-1] or output.dtype != logits.dtype or output.device != logits.device:
                raise AssertionError("Decoder changed its output shape, dtype or device contract")
            if not torch.equal(logits.detach(), raw_logits) or not torch.equal(bins, raw_bins):
                raise AssertionError("Decoder mutated its input logits or support")
            if not torch.isfinite(output).all():
                raise AssertionError("Nonfinite decoded output")
            atol, rtol = {
                torch.float16: (5e-4, 1.5e-3),
                torch.bfloat16: (3e-3, 1.2e-2),
                torch.float32: (2e-5, 5e-5),
                torch.float64: (2e-11, 2e-11),
            }[logits.dtype]
            forward_error = _scaled_error(output, expected, atol, rtol)
            result["forward_scaled_error"] = forward_error
            if forward_error > 1.0:
                raise AssertionError("Decoded expectation is inaccurate")
            if not output.requires_grad:
                raise AssertionError("Decoder detached the logits gradient")
            cotangent = torch.linspace(-0.75, 1.25, output.numel(), device=output.device, dtype=output.dtype).reshape(output.shape)
            gradient = torch.autograd.grad(output, logits, cotangent, allow_unused=True)[0]
            if gradient is None or not torch.isfinite(gradient).all():
                raise AssertionError("Missing or nonfinite logits gradient")
            probabilities = torch.softmax(logits.detach().double(), -1)
            values = bins.to(dtype=logits.dtype).double()
            expected_gradient = probabilities * (values - expected.unsqueeze(-1)) * cotangent.double().unsqueeze(-1)
            gradient_error = _scaled_error(gradient, expected_gradient, atol, rtol)
            result["vjp_scaled_error"] = gradient_error
            if gradient_error > 1.0:
                raise AssertionError("Decoder VJP does not match categorical expectation")
            result["passed"] = True
        except Exception as error:
            result["error"] = f"{type(error).__name__}: {error}"
        results.append(result)
    return {
        "passed": all(result["passed"] for result in results),
        "device": str(device),
        "compiled_standalone": compile_decoder,
        "case_count": len(results),
        "cases": results,
    }


def self_test(device: str = "cpu", *, compile_decoder: bool = False) -> dict:
    """Both distinct repairs must pass, while zero/detached decoders fail."""
    def constant_zero(logits, bins):
        return logits.sum(-1) * 0

    def detached(logits, bins):
        return reference_fp32(logits, bins).detach()

    reports = {
        name: check_decoder(function, device, compile_decoder=compile_decoder)
        for name, function in (
            ("reference_fp32", reference_fp32),
            ("reference_fp64", reference_fp64),
            ("constant_zero", constant_zero),
            ("detached", detached),
        )
    }
    passed = (reports["reference_fp32"]["passed"] and reports["reference_fp64"]["passed"]
              and not reports["constant_zero"]["passed"] and not reports["detached"]["passed"])
    return {"passed": passed, "reports": reports}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--self-test", action="store_true", required=True)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--compile", action="store_true", dest="compile_decoder")
    arguments = parser.parse_args()
    report = self_test(arguments.device, compile_decoder=arguments.compile_decoder)
    print(json.dumps(report, indent=2, allow_nan=False))
    raise SystemExit(0 if report["passed"] else 1)

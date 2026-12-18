# Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# See LICENSE for license information.

"""Native execution of local dense Linear specializations."""

import os
from typing import NamedTuple, Optional

import torch

from transformer_engine.common.recipe import Float8CurrentScaling
from ..dtype import DType
from ..quantization import FP8GlobalStateManager
from ..tensor.float8_tensor import Float8CurrentScalingQuantizer

ENABLED = os.getenv("NVTE_USE_LINEAR_EXECUTOR", "0") == "1"


class LinearPlan(NamedTuple):
    """Constants embedded in the compiled forward and backward graphs."""

    fp8: bool
    hybrid: bool
    save: bool


def _current_scaling(quantizer, dtype):
    return (
        isinstance(quantizer, Float8CurrentScalingQuantizer)
        and quantizer.dtype == dtype
        and not quantizer.with_amax_reduction
        and not quantizer.force_pow_2_scales
        and quantizer.amax_epsilon == 0
    )


def make_plan(args) -> Optional[LinearPlan]:
    """Select a specialization at trace time."""
    if (
        args.tp_size != 1
        or args.parallel_mode is not None
        or args.ub_name is not None
        or args.is_fsdp2
    ):
        return None
    if args.cache_weight or args.fp8_calibration or args.save_original_input or args.return_input:
        return None
    if (
        args.backward_override is not None
        or args.output_quantizer is not None
        or args.grad_input_quantizer is not None
        or args.grad_weight_quantizer is not None
        or args.custom
    ):
        return None
    if args.compile_unsupported_reason() is not None:
        return None
    x, w, b = args.inp, args.weight, args.bias
    if x.ndim != 2 or w.ndim != 2 or not x.is_cuda or x.numel() == 0 or w.numel() == 0:
        return None
    if args.activation_dtype not in (torch.float32, torch.float16, torch.bfloat16):
        return None
    for tensor in (x, w, b):
        if tensor is not None and (
            type(tensor) not in (torch.Tensor, torch.nn.Parameter)
            or tensor.dtype != args.activation_dtype
            or tensor.device != x.device
            or not tensor.is_contiguous()
        ):
            return None
    save = args.is_grad_enabled and (
        args.input_requires_grad or args.weight_requires_grad or args.bias_requires_grad
    )
    if save and not (
        args.input_requires_grad
        and args.weight_requires_grad
        and (b is None or args.bias_requires_grad)
    ):
        return None
    if not args.fp8:
        return LinearPlan(False, False, save)
    return _fp8_plan(args, save)


def _fp8_plan(args, save):
    x, w = args.inp, args.weight
    if not isinstance(FP8GlobalStateManager.get_fp8_recipe(), Float8CurrentScaling):
        return None
    if x.dtype == torch.float32 or x.size(0) % 16 or w.size(0) % 16 or x.size(1) % 16:
        return None
    if not _current_scaling(args.input_quantizer, DType.kFloat8E4M3):
        return None
    if not _current_scaling(args.weight_quantizer, DType.kFloat8E4M3):
        return None
    hybrid = False
    if save:
        hybrid = _current_scaling(args.grad_output_quantizer, DType.kFloat8E5M2)
        if not hybrid and not _current_scaling(args.grad_output_quantizer, DType.kFloat8E4M3):
            return None
    return LinearPlan(args.fp8, hybrid, save)


@torch.library.register_fake("transformer_engine_compile::planned_linear")
def _forward_fake(x, weight, bias, fp8, save):
    del bias
    y = x.new_empty((x.size(0), weight.size(0)))
    if fp8 and save:
        return [
            y,
            x.new_empty((x.size(1), x.size(0)), dtype=torch.float8_e4m3fn),
            weight.new_empty((weight.size(1), weight.size(0)), dtype=torch.float8_e4m3fn),
            x.new_empty((1,), dtype=torch.float32),
            weight.new_empty((1,), dtype=torch.float32),
        ]
    return [y]


@torch.library.register_fake("transformer_engine_compile::planned_linear_backward")
def _backward_fake(grad, x, weight, xs, ws, hybrid, bias):
    del weight, ws, hybrid
    hidden = x.size(0) if xs is not None else x.size(1)
    grads = [grad.new_empty((grad.size(0), hidden)), grad.new_empty((grad.size(1), hidden))]
    if bias:
        grads.append(grad.new_empty((grad.size(1),)))
    return grads


class PlannedLinear(torch.autograd.Function):
    """Keep autograd outside the native operators."""

    @staticmethod
    def forward(ctx, x, weight, bias, plan):
        """Run the selected forward and keep its backward operands."""
        output = torch.ops.transformer_engine_compile.planned_linear(
            x, weight, bias, plan.fp8, plan.save
        )
        if plan.save:
            ctx.hybrid = plan.hybrid
            ctx.bias = bias is not None
            if plan.fp8:
                ctx.save_for_backward(*output[1:])
            else:
                ctx.save_for_backward(x, weight, None, None)
        return output[0]

    @staticmethod
    def backward(ctx, grad):
        """Return input, weight and optional bias gradients."""
        grads = torch.ops.transformer_engine_compile.planned_linear_backward(
            grad, *ctx.saved_tensors, ctx.hybrid, ctx.bias
        )
        return grads[0], grads[1], grads[2] if ctx.bias else None, None

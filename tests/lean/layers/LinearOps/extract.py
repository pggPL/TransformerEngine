# Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# See LICENSE for license information.

"""Execute the ops.Linear and BasicLinear eager fuser on symbolic tensors."""

import dataclasses
import itertools
import sys
from pathlib import Path
from types import SimpleNamespace as NS

from abstract import B, ROOT, discard, load
from symbolic import explore, render

# values imports the module Linear extractor by basename.
sys.path.insert(0, str(ROOT.parents[1] / "tests/lean"))
from values import M, N, K, Value, option, setup

FLAGS = "basic bias fusion dx dw trainB main overwrite fp8 override dequant".split()


class Operation:
    is_fused_op = False
    num_extra_inputs = num_extra_outputs = 0
    _extra_input_channels = _extra_output_channels = _extra_output_to_caller = ()
    _lock_extra_tensor_channels = pre_first_fuser_forward = pre_fuser_forward = discard
    reset_recipe_state = discard

    def __init__(self):
        self.names = []

    def parameters(self):
        return [getattr(self, name) for name in self.names]

    def register_parameter(self, name, param):
        self.names.append(name)
        setattr(self, name, param)

    def get_input_quantizer(self):
        return None


class Fused(Operation):
    is_fused_op = True

    def __init__(self, ops):
        super().__init__()
        self.basic_ops = ops


def empty(*shape, device, dtype):
    assert dtype == B
    result = Value(shape, "a.w" if len(shape) == 2 else "a.b")
    result.device = NS(type="meta")
    return result


def environment():
    env = setup()
    env.update(
        itertools=itertools,
        dataclasses=dataclasses,
        BasicOperation=Operation,
        FusedOperation=Fused,
        canonicalize_device=lambda device: NS(type="meta"),
        te_device_type=lambda: "cuda",
    )
    torch = env["torch"]
    torch.float16 = "fp16"
    torch.empty = empty
    torch.nn = NS(Parameter=lambda x: x)
    torch.autograd = NS(function=NS(once_differentiable=lambda f: f))
    torch.is_autocast_enabled = lambda _: False
    torch.is_grad_enabled = lambda: True
    Value.dim = lambda self: len(self.shape)
    Value.requires_grad_ = lambda self, flag: setattr(self, "requires_grad", flag)
    state = env["FP8GlobalStateManager"]
    state.with_fp8_parameters = state.is_first_fp8_module = lambda: False
    load(env, "utils.py", ["canonicalize_dtype"])
    load(
        env,
        "ops/_common.py",
        [
            "is_quantized_tensor",
            "maybe_dequantize",
            "maybe_autocast_dtype",
            "get_main_grad_from_param",
            "get_accumulate_flag_in_param",
            "mark_wgrads_accumulated",
        ],
    )
    load(env, "ops/op.py", ["OperationContext"])
    methods = load(env, "ops/op.py", ["fuser_forward", "fuser_backward"], "FusibleOperation")
    for name, method in methods.items():
        setattr(Operation, name, method)
    load(
        env,
        "ops/basic/basic_linear.py",
        [
            "BasicLinearFwdArgs",
            "BasicLinearBwdArgs",
            "BasicLinear",
            "_save_quantized_input",
            "_save_quantized_weight",
            "_wait_async",
        ],
    )
    load(env, "ops/basic/bias.py", ["BiasFwdArgs", "BiasBwdArgs", "Bias"])
    load(env, "ops/linear.py", ["Linear"])
    load(env, "ops/fused/forward_linear_bias_activation.py", ["ForwardLinearBiasActivation"])
    load(env, "ops/fuser.py", ["OperationFuser"])
    env["_OperationFuserAutogradFunction"] = NS(
        **load(env, "ops/fuser.py", ["forward", "backward"], "_OperationFuserAutogradFunction")
    )
    return env


def run(env, flags):
    c = NS(**flags)
    ctx = NS()
    ctx.save_for_backward = lambda *items: setattr(ctx, "saved_tensors", items)
    fn = env["_OperationFuserAutogradFunction"]
    fn.apply = lambda *args: fn.forward(ctx, *args)
    state = env["FP8GlobalStateManager"]
    state.is_fp8_enabled = lambda: c.fp8
    override = ("dequantized" if c.dequant else "high_precision") if c.override else None
    state.get_fp8_recipe = lambda: NS(backward_override=override, delayed=lambda: False)
    fuser = env["OperationFuser"]
    fusion = env["ForwardLinearBiasActivation"]
    fuser.forward_fusion_functions = [fusion.fuse_forward_ops] if c.fusion else []
    kwargs = dict(device="meta", dtype=B, accumulate_into_main_grad=c.main)
    if c.basic:
        layer = env["BasicLinear"](K, N, **kwargs)
    else:
        layer = env["Linear"](K, N, bias=c.bias, **kwargs)
    x = Value((M, K), "a.x")
    x.requires_grad = c.dx
    w = layer.weight
    assert w.shape == (N, K)
    w.device = x.device
    w.requires_grad = c.dw
    w.main_grad = Value(w.shape, "old")
    w.main_grad.detach = lambda: w.main_grad
    w.overwrite_main_grad = c.overwrite
    w.grad_added_to_main_grad = False
    b = getattr(layer, "bias", None)
    if b is not None:
        assert b.shape == (N,)
        b.device = x.device
        b.requires_grad = c.trainB

    def quantizer(mode, index):
        if not c.fp8:
            return None
        q = env["Float8CurrentScalingQuantizer"]()
        q.role = "grad" if mode == "backward" else ("weight" if index == 1 else "input")
        return q

    pipeline = fuser([layer])
    for op in pipeline._basic_ops:
        op.pre_fuser_forward = op.reset_recipe_state = discard
        op.get_quantizer = quantizer
    y = pipeline(x)
    dx = dw = db = None
    if y.requires_grad:
        dx, *rest = fn.backward(ctx, Value((M, N), "a.g"))
        assert rest[:4] == [None] * 4
        dw, *tail = rest[4:]
        if b is not None:
            (db,) = tail
        else:
            assert not tail
    return (
        y.term,
        option(dx if c.dx else None),
        option(dw),
        option(db if c.trainB else None),
        w.main_grad.term,
        str(w.grad_added_to_main_grad).lower(),
        str(dw is w.main_grad).lower(),
        str(y.requires_grad).lower(),
    )


def emit():
    if not __debug__:
        raise RuntimeError("The extractor requires Python assertions")
    env = environment()
    terms, paths = explore(FLAGS, lambda flags: run(env, flags))
    names = "y dx dw bias main marked aliasesMain active".split()
    body = "\n".join(f"  {k} := {render(v)}" for k, v in zip(names, terms, strict=True))
    Path("ExtractedLinearOps.lean").write_text(
        "import LinearOpsSpec\n\nnamespace LinearOps\nopen TELinear Joint\n\n"
        "def extracted {m n k : ℕ} (t : Tex n k) (c : Flags) "
        "(a : Inputs m n k) (q : Quantizers m n k) (old : Mat n k) : Result m n k where\n"
        + body
        + "\n\nend LinearOps\n"
    )
    print("LinearOps", paths, "paths for", 2 ** len(FLAGS), "assignments")


if __name__ == "__main__":
    emit()

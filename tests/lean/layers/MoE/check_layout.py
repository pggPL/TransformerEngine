# Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# See LICENSE for license information.

"""Trace public BF16 EP calls and lower C++ input type and layout checks."""

import copy
import re
from itertools import product
from pathlib import Path
from types import MethodType, SimpleNamespace as NS

from abstract import ROOT, load
from check_transport import Buffer, B, F, called, ops, seen, transport


class View(Buffer):
    def is_contiguous(self):
        return False

    def contiguous(self):
        return Buffer(self.shape, self.dtype, self.device)


def public_forward(env):
    torch = env["torch"]
    torch.is_grad_enabled = lambda: False
    torch.compiler = NS(is_compiling=lambda: True)
    torch.autograd = NS(function=NS(once_differentiable=lambda fn: fn))
    stack = []

    def apply(*args):
        ctx = NS(save_for_backward=lambda: None)
        stack.append(ctx)
        return autograd.forward(ctx, *args)

    env.update(
        OperationContext=lambda: NS(to_save=None),
        copy=copy,
        FusedOperation=(),
        prepare_for_saving=lambda: ((), ()),
        restore_from_func_ctx=lambda ctx: (),
        FP8GlobalStateManager=NS(is_fp8_enabled=lambda: False),
        warn_compile_eager_fallback=lambda reason: None,
    )
    file = "ops/fuser.py"
    autograd = env["_OperationFuserAutogradFunction"] = NS(
        apply=apply, **load(env, file, ["forward", "backward"], "_OperationFuserAutogradFunction")
    )
    methods = load(
        env,
        file,
        [
            "__init__",
            "__call__",
            "maybe_fuse_ops",
            "_apply_fusions",
            "_map_to_basic_ops",
            "_use_custom_ops",
            "_custom_ops_unsupported_reason",
        ],
        "OperationFuser",
    )

    for mode in ("forward_backward", "forward", "backward"):
        methods[mode + "_fusion_functions"] = []
    fuser = env["OperationFuser"] = type("Fuser", (), methods)
    env = {
        **env,
        "__builtins__": {
            **env["__builtins__"],
            "__import__": lambda name, *args: (
                NS(OperationFuser=fuser) if name == "fuser" else __import__(name, *args)
            ),
        },
    }
    basic = load(
        env, "ops/op.py", ["__init__", "forward", "_lock_extra_tensor_channels"], "BasicOperation"
    )
    return basic, lambda *args: autograd.backward(stack.pop(), *args)


def observe(env, dispatch_mod, combine_mod, dispatch, combine):
    basic, backward = public_forward(env)
    forward = basic["forward"]
    for op, methods, inputs, outputs in (
        (dispatch_mod, dispatch, 2, 2),
        (combine_mod, combine, 1, 0),
    ):
        op.is_fused_op = False
        op.parameters = lambda: ()
        op.reset_recipe_state = lambda **kwargs: None
        op.pre_first_fuser_forward = lambda: None
        op.pre_fuser_forward = lambda **kwargs: None
        op.num_extra_inputs, op.num_extra_outputs = inputs, outputs
        basic["__init__"](op)
        op._lock_extra_tensor_channels = MethodType(basic["_lock_extra_tensor_channels"], op)
        op.fuser_forward = MethodType(methods["fuser_forward"], op)
        op.fuser_backward = MethodType(methods["fuser_backward"], op)
    registered = env["torch"].ops.transformer_engine_ep
    args = {}

    def record(name, fn):
        def run(*xs):
            args[name] = xs
            fn(*xs)

        return run

    for name in ops:
        setattr(registered, name, record(name, getattr(registered, name)))
    results = set()
    for dtype, flags in product(("i32", "i64", F), product((Buffer, View), repeat=4)):
        seen.clear()
        called.clear()
        token, index, weight, expert = flags
        x, idx, w = token((1, 512), B), index((1, 2), dtype), weight((1, 2), F)
        out, counts, recv = forward(dispatch_mod, x, idx, w)
        y = forward(combine_mod, expert((384, 512), B), idx)
        assert out.shape == (384, 512) and counts.shape == (3,) and recv.shape == (384,)
        assert y.shape == (1, 512)
        native = args["prepare_and_dispatch"]
        assert native[1] is idx and native[2] is x and native[3] is w
        assert native[6] == 2 and native[8] is out
        assert args["combine"][5] == dtype
        assert seen == list(ops)[:2]
        results.add((tuple(called), args["combine"][1].is_contiguous()))
    ((calls, contiguous),) = results
    assert calls in ((), tuple(ops)[:2])
    assert contiguous
    env["torch"].is_grad_enabled = lambda: True
    Buffer.is_floating_point = lambda self: self.dtype in (F, B)
    Buffer.requires_grad_ = lambda self, v: setattr(self, "requires_grad", v)
    for grad, weights, combined in product((Buffer, View), repeat=3):
        x, idx, w = Buffer((1, 512), B), Buffer((1, 2), "i32"), Buffer((1, 2), F)
        x.requires_grad = w.requires_grad = True
        out, _, _ = forward(dispatch_mod, x, idx, w)
        out.requires_grad = True
        forward(combine_mod, out, idx)
        seen.clear()
        called.clear()
        dy, *none = backward(combined((1, 512), B))
        assert dy.shape == out.shape and none == [None] * 5
        dx, *none, dw = backward(grad((384, 512), B), None, weights((384,), F))
        assert dx.shape == x.shape and dw.shape == w.shape and none == [None] * 5
        assert seen == list(ops)[2:] and tuple(called) == (tuple(ops)[2:] if calls else ())
        assert all(t.is_contiguous() for name in seen for t in args[name] if isinstance(t, Buffer))
    return str(bool(calls)).lower()


def checks():
    cpp = (ROOT / "csrc/extensions/ep.cpp").read_text()
    cpp = re.sub(r"//[^\n]*", "", cpp)
    bodies = dict(
        re.findall(
            r"^(?:DType|void|std::vector<at::Tensor>) (\w+)\([^{};]*\) \{(.*?)^\}", cpp, re.S | re.M
        )
    )
    for op in ops:
        assert f'm.def("ep_{op}", &ep_{op},' in cpp
    for op in ("ep_dispatch", "ep_prepare_and_dispatch_fused"):
        assert (
            bodies[op]
            .strip()
            .startswith("ep_dispatch_impl(handle_mem, topk_idx, tokens, topk_weights,")
        )
    entry = bodies["ep_prepare_and_dispatch"]
    for op in ("ep_prepare", "ep_dispatch", "ep_prepare_and_dispatch_fused"):
        assert f"{op}(handle_mem, topk_idx," in entry
    for op in ("ep_prepare", "ep_dispatch_impl"):
        assert "auto idx_dtype = get_contiguous_topk_idx_te_dtype(topk_idx);" in bodies[op]
    assert (
        "return get_topk_idx_te_dtype(topk_idx.scalar_type());"
        in bodies["get_contiguous_topk_idx_te_dtype"]
    )
    types = {"Long": "i64", "Int": "i32", "Float": "fp32"}
    guard = re.match(r"\s*NVTE_CHECK\(([^,]+),", bodies["get_topk_idx_te_dtype"])[1]
    kind = [types[re.fullmatch(r"dtype == at::k(\w+)", term)[1]] for term in guard.split(" || ")]
    yield "(" + " || ".join("k == ." + tag for tag in kind) + ")"
    for op, inputs in (
        ("get_contiguous_topk_idx_te_dtype", {"topk_idx": "index"}),
        ("ep_dispatch_impl", {"tokens": "tokens", "topk_weights": "weights"}),
        ("ep_combine", {}),
        ("ep_dispatch_bwd", {}),
        ("ep_combine_bwd", {}),
    ):
        for tensor in re.findall(r"NVTE_CHECK\((\w+)\.is_contiguous\(\),", bodies[op]):
            yield inputs.get(tensor, "true")


lines = ["namespace MoE.Layout", "inductive Kind | i32 | i64 | fp32 deriving BEq, DecidableEq"]
for path in ("real", "fake"):
    invoked = transport(path, False, False, 512, observe)
    lines.append(f"def {path} (k : Kind) (tokens index weights : Bool) : Bool :=")
    lines.append(f"  !{invoked} || (" + " && ".join(checks()) + ")")
Path("ExtractedMoELayout.lean").write_text("\n".join(lines + ["end MoE.Layout", ""]))

# Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# See LICENSE for license information.

"""Trace BF16 and rowwise MXFP8 EP buffers, including eager receive sizing."""

import ast
import builtins
import math
from dataclasses import dataclass
from itertools import product
from pathlib import Path
from types import SimpleNamespace as NS

from abstract import ROOT, Tensor, F, load
from correctness import Meta, Quantized, called, describe, ops, registration, seen


class Dimension(int):
    def __new__(cls, value, name):
        obj = int.__new__(cls, value)
        obj.name = name
        return obj

    def __str__(self):
        return self.name

    def __mul__(self, rhs):
        return Dimension(int(self) * int(rhs), f"({self} * {rhs})")

    def __floordiv__(self, rhs):
        return Dimension(int(self) // int(rhs), f"({self} / {rhs})")


class BF16(str):
    itemsize = 2


B = BF16("bf16")


class Byte(str):
    itemsize = 1


U8, E4 = Byte("u8"), Byte("e4m3")
block = next(
    ast.literal_eval(n.value)
    for n in ast.parse((ROOT / "constants.py").read_text()).body
    if isinstance(n, ast.Assign) and ast.unparse(n.targets[0]) == "MXFP8_BLOCK_SCALING_SIZE"
)


class Buffer(Meta):
    def view(self, arg):
        if isinstance(arg, Byte):
            assert self.dtype in (U8, E4)
            return Buffer(self.shape, arg)
        if arg == -1:
            a, b = self.shape
            return Buffer((a * b,), self.dtype)
        return super().view(arg)

    def detach(self):
        return self

    def numel(self):
        if len(self.shape) == 1:
            return self.shape[0]
        return super().numel()

    def element_size(self):
        return self.dtype.itemsize

    def __getitem__(self, key):
        row, col = key
        assert row.start is row.step is col.start is col.step is None
        assert row.stop <= self.shape[0] and col.stop == self.shape[1]
        return Buffer((row.stop, col.stop), self.dtype)


class Storage(Quantized):
    pass


class MX:
    def __init__(self, dtype, *, rowwise, columnwise):
        assert dtype == E4 and rowwise and not columnwise
        self.rowwise_usage = True
        self.columnwise_usage = False
        self.dtype = dtype

    def __call__(self, x):
        assert self.internal and x.dtype == B
        q = Storage(x.shape, B)
        q._fp8_dtype = self.dtype
        q._with_gemm_swizzled_scales = False
        for key, (shape, dtype) in self.inner_tensor_specs(x.shape).items():
            setattr(q, key, Buffer(shape, dtype))
        return q


class Grouped(Buffer):
    def __init__(
        self, *, shape, dtype, num_tensors, quantizer, data, scale_inv, first_dims, tensor_offsets
    ):
        assert first_dims is tensor_offsets and quantizer.dtype == E4
        super().__init__(shape, dtype)
        self.groups = num_tensors
        self.data = data
        self.scales = scale_inv
        self.counts = first_dims


def local_import(name, globals_, locals_, names, level):
    if not level:
        return builtins.__import__(name, globals_, locals_, names, level)
    assert level == 1
    return {
        "tensor.grouped_tensor": NS(GroupedTensor=Grouped),
        "tensor.mxfp8_tensor": NS(MXFP8Quantizer=MX),
        "constants": NS(MXFP8_BLOCK_SCALING_SIZE=block),
    }[name]


def allocate(*shape, dtype, device=None, pin_memory=False):
    if pin_memory:
        assert device is None and dtype == "i64" and shape == (1,)
        device = "pinned"
    return Buffer(shape, dtype, device)


def packet(x, counts):
    if not isinstance(x, Grouped):
        return f"⟨{describe(x)}, none, none, none⟩"
    assert x.counts is counts
    return (
        f"⟨{describe(x)}, some ({describe(x.data)}), some ({describe(x.scales)}), some {x.groups}⟩"
    )


def transport(path, send, receive, height, probe=None):
    t = Dimension(71 if probe is None else 1, "d.tokens")
    h = Dimension(height, "d.hidden")
    n = Dimension(384, "d.slots")
    k = Dimension(2, "d.topK")
    experts = Dimension(3, "d.experts")
    torch = NS(
        Tensor=Tensor,
        float32=F,
        bfloat16=B,
        int64="i64",
        int32="i32",
        uint8=U8,
        float8_e4m3fn=E4,
        empty=allocate,
        zeros=allocate,
    )
    tex = NS(
        splits_to_offsets=lambda counts, hidden: counts,
        ep_handle_mem_size=lambda k, align: Dimension(2048, "d.handle"),
        ep_get_zero_copy=lambda: False,
    )
    group = object()
    eager = path == "eager"
    resident = []
    env = dict(
        __name__=__name__,
        dataclass=dataclass,
        math=math,
        __builtins__={**vars(builtins), "__import__": local_import},
        torch=torch,
        tex=tex,
        TensorSpec=NS,
        QuantizedTensorStorage=Quantized,
        MXFP8TensorStorage=Storage,
        DType=NS(kFloat8E4M3=E4),
        MXFP8_BLOCK_SCALING_SIZE=block,
        _BOOTSTRAPPED=True,
        _BOOTSTRAP_SETTINGS={"payload_dtype": B, "drop_on_overflow": False},
        _EP_GROUP=group,
        _EAGER=eager,
        mark_not_offload=resident.append,
        super=lambda: object(),
    )
    load(env, "utils.py", ["ceil_div", "round_up_to_nearest_multiple"])
    for key, fn in load(
        env, "tensor/mxfp8_tensor.py", ["inner_tensor_specs", "get_scale_shape"], "MXFP8Quantizer"
    ).items():
        setattr(MX, key, fn)
    load(
        env,
        "ep.py",
        [
            "EpConfig",
            "_check_non_negative_int",
            "get_ep_group",
            "get_ep_drop_on_overflow",
            "_DispatchState",
            "_CombineState",
            "_ep_prepare_and_dispatch_fwd",
            "_ep_dispatch_bwd",
            "_ep_combine_fwd",
            "_ep_combine_bwd",
            "_alloc_io",
            "_scale_alloc_io",
            "_require_payload_dtype",
            "quantize_for_ep",
            "_quantize_mxfp8",
            "_make_grouped_mxfp8",
        ],
    )
    load(env, "ops/_common.py", ["is_quantized_tensor", "maybe_dequantize", "validate_ep_buffer"])
    # Preserve names of dimensions converted from int to int.
    env["EpBuffer"] = load({**env, "int": lambda n: n}, "ep.py", ["EpBuffer"])["EpBuffer"]
    if eager:

        def dispatch_op(handle, idx, x, w, counts, total, top, align, *, tokens_scale_inv):
            called.append("prepare_and_dispatch")
            assert (tokens_scale_inv is not None) == send
            return Buffer((n, h), x.dtype), Buffer((n,), F), Buffer((n, h // block), U8)

        tex.ep_prepare_and_dispatch = dispatch_op
        tex.ep_combine = lambda *a: called.append("combine")
        tex.ep_combine_bwd = lambda *a: called.append("combine_bwd")
        tex.ep_dispatch_bwd = lambda *a: called.append("dispatch_bwd")
    else:
        torch.ops = NS(
            transformer_engine_ep=NS(**{key: registration(key, path == "fake", env) for key in ops})
        )

    def fuser(name, owner, *validators):
        file = f"ops/basic/{name}.py"
        load(env, file, validators)
        return load(env, file, ["__init__", "fuser_forward", "fuser_backward"], owner)

    dispatch = fuser(
        "dispatch", "MoeDispatch", "_validate_dispatch_input", "_validate_routing_inputs"
    )
    combine = fuser(
        "combine", "MoeCombine", "_validate_combine_inputs", "_validate_combine_grad_output"
    )
    options = dict(
        hidden_dim=h,
        top_k=k,
        alignment=128,
        max_tokens_per_rank=128,
        num_local_experts=experts,
        payload_dtype=B,
        dispatch_fwd_quant_recipe=object() if send else None,
        combine_bwd_quant_recipe=object() if receive else None,
        recv_capacity_per_rank=None if eager else n,
    )
    buf = env["EpBuffer"](device="gpu", **options)
    cfg = env["EpConfig"](ep_group=group, **options)
    assert buf.total_recv_tokens.device == ("pinned" if eager else "gpu")
    assert resident == ([buf.handle_mem] if eager else [buf.handle_mem, buf.total_recv_tokens])
    dispatch_mod, combine_mod = NS(), NS()
    dispatch["__init__"](dispatch_mod, cfg, buf)
    combine["__init__"](combine_mod, cfg, buf)
    dc, cc = NS(requires_grad=True), NS(requires_grad=True)
    kw = dict(
        prev_op_grad_output_quantizer=None, next_op_input_quantizer=None, basic_op_kwargs=[{}]
    )
    idx = Buffer((t, k), "i64")
    seen.clear()
    called.clear()
    x, [(counts, w)] = dispatch["fuser_forward"](
        dispatch_mod,
        [dc],
        Buffer((t, h), B),
        basic_op_extra_inputs=[(idx, Buffer((t, k), F))],
        **kw,
    )
    y, _ = combine["fuser_forward"](
        combine_mod, [cc], Buffer((n, h), B), basic_op_extra_inputs=[(idx,)], **kw
    )
    a, b = dc.dispatch_state, cc.combine_state
    assert a.handle_mem is b.handle_mem is buf.handle_mem and b.token_counts is counts
    assert buf.num_local_tokens is t and a.layer_args == b.layer_args == (k, 128, idx.dtype)
    assert a.eager == b.eager and b.bwd_quant_recipe is buf.combine_bwd_quant_recipe
    dy, _, _ = combine["fuser_backward"](
        combine_mod, [cc], Buffer((t, h), B), basic_op_grad_extra_outputs=[()]
    )
    dx, _, [(none, dw)] = dispatch["fuser_backward"](
        dispatch_mod, [dc], Buffer((n, h), B), basic_op_grad_extra_outputs=[(None, None)]
    )
    assert none is None and tuple(seen) == (() if eager else tuple(ops))
    assert tuple(called) == (() if path == "fake" else tuple(ops))
    if probe is not None:
        return probe(env, dispatch_mod, combine_mod, dispatch, combine)
    return (
        f"⟨{packet(x,counts)}, {describe(w)}, {describe(y)}, {describe(dx)}, "
        f"{describe(dw)}, {packet(dy,counts)}, {str(a.is_scaled).lower()}, {str(a.eager).lower()}⟩"
    )


if __name__ == "__main__":
    lines = ["import MoETransportSpec", "", "namespace MoE.Transport", "open MoE.Check"]
    for path in ("real", "fake", "eager"):
        lines.extend(
            [
                f"\ndef {path} (d : Dims) (send receive : Bool) : Exchange :=",
                "  match send, receive with",
            ]
        )
        for send, receive in product((False, True), repeat=2):
            (result,) = {transport(path, send, receive, h) for h in (512, 1536)}
            lines.append(f"  | {str(send).lower()}, {str(receive).lower()} => {result}")
    Path("ExtractedMoETransport.lean").write_text("\n".join(lines + ["", "end MoE.Transport", ""]))

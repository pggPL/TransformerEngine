# Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# See LICENSE for license information.

"""Trace FusedMoE saves, recomputation, collective calls and weight destinations."""

import json
from itertools import product
from pathlib import Path
from types import SimpleNamespace as NS
from typing import NamedTuple

from abstract import load


B, F = "bf16", "fp32"
T, H, K, N, G, D = 67, 512, 2, 1024, 3, 768
GPU = "gpu"
M = "ops/fused/moe_overlap.py"


class Tensor:
    def __init__(self, name, shape=(), dtype=B):
        self.name, self.shape, self.dtype, self.device = name, shape, dtype, GPU

    def contiguous(self):
        return self

    def is_contiguous(self):
        return True

    def view(self, *args):
        assert self.shape == (args[0] if isinstance(args[0], tuple) else args)
        return self

    def __getitem__(self, key):
        assert self.dtype == "i64"
        if key == slice(1, None):
            assert self.shape == (G + 2,)
            return Tensor("offsets", (G + 1,), self.dtype)
        assert self.name == "offsets" and key == slice(None, -1)
        return Tensor("starts", (G,), self.dtype)

    def to(self, dtype, *, memory_format=None, copy=False):
        if copy:
            assert self.name == "external" and memory_format == "contiguous" and dtype == F
            return Tensor("copy", self.shape, F)
        assert self.dtype == dtype
        return self


def empty(*shape, dtype, device):
    assert device == GPU
    return Tensor("alloc", shape[0] if isinstance(shape[0], tuple) else shape, dtype)


def zeros(rows, dtype, device):
    assert (rows, dtype, device) == (N, F, GPU)
    return Tensor("zero", (rows,), dtype)


class Packed(NS):
    @staticmethod
    def make_grouped_tensor_from_rowwise_data(**kw):
        return Packed(**kw)


class Quantizer:
    def __init__(self, dtype, *, rowwise, columnwise):
        assert dtype == "e4"
        self.row, self.col = rowwise, columnwise

    def set_usage(self, *, rowwise, columnwise):
        self.row = rowwise
        if columnwise is not None:
            self.col = columnwise


class Storage:
    def __init__(self, data, scale, col, colscale, dtype, quant, swizzled, *, fake_dtype):
        assert dtype == "e4" and fake_dtype == B
        self._rowwise_data, self._rowwise_scale_inv = data, scale
        self._columnwise_data, self._columnwise_scale_inv = col, colscale
        self.swizzled = swizzled


class Base:
    def __init__(self, ops):
        self.basic_ops = ops


def layer(name, src, dst, mode, primary):
    shape = (G, dst, src)
    weight = Packed(
        rowwise_data=Tensor(name, shape),
        logical_shape=shape,
        columnwise_data=Tensor(name + "C"),
        quantizer=Quantizer("e4", rowwise=True, columnwise=False) if primary else None,
        requires_grad=bool(mode),
        accumulate=mode == 3,
        marked=False,
        main_grad=Tensor("main" + name, shape, F),
    )
    return NS(
        in_features=src,
        out_features=dst,
        weight=weight,
        num_groups=G,
        _get_weight_tensors=lambda: [weight],
        need_backward_dw=lambda: False,
        get_quantizer=lambda *args: Quantizer("e4", rowwise=True, columnwise=False),
        single_grouped_weight=True,
        has_bias=False,
        _accumulate_into_main_grad=mode >= 2,
    )


def weight_operands(weight, q, groups, backward):
    assert groups == G
    if q is None:
        q = weight.quantizer
        weight = weight.rowwise_data
    else:
        assert q.optimize_for_gemm
    assert q.row and q.col == backward
    name = weight.name
    col = NS(_columnwise_data=Tensor(name + "C"), _columnwise_scale_inv=Tensor(name + "S"))
    return weight, col if backward else None


def mark(weights):
    (w,) = weights
    w.marked = True
    return [None]


def context(needs):
    ctx = NS(requires_grad=needs, saved_tensors=())
    ctx.save_for_backward = lambda *xs: setattr(ctx, "saved_tensors", xs)
    return ctx


def operand(q, rows, cols, device):
    assert rows == N and device == GPU and q.internal
    return NS(
        name=f"mx{int(q.row)}{int(q.col)}{int(q.optimize_for_gemm)}",
        shape=(rows, cols),
        _columnwise_data=Tensor("column"),
        _columnwise_scale_inv=Tensor("scale"),
    )


def tag(t):
    return "_" if t is None else t.name


def tags(xs):
    return [tag(t) for t in xs]


def remember(key, inputs, result):
    records = traces.setdefault(key, {})
    assert records.setdefault(inputs, result) == result


def run(precision, first, second, eager, dx, external, offload, gate, wide, symm):
    mx = precision != 0
    primary = precision == 2
    train = bool(first or second or dx)
    a = layer("first", H, 2 * D, first, primary)
    b = layer("second", D, H, second, primary)
    buf = NS(
        device=GPU,
        hidden_dim=H,
        num_local_experts=G,
        top_k=K,
        alignment=256,
        eager=eager,
        recv_capacity_per_rank=None if eager else N,
        handle_mem=object(),
        tokens_per_expert=Tensor("counts", (G,), "i64"),
        total_recv_tokens=object(),
    )
    dispatch = NS(config=NS(combine_chunk_hidden=256), buffer=buf)
    activation = NS(glu_interleave_size=None if gate else 32)
    fused = env["FusedMoE"](
        dispatch=dispatch,
        fc1=a,
        activation=activation,
        fc2=b,
        combine=dispatch,
        recipe=1 if mx else None,
        _validated=True,
    )
    ops = fused._operands
    ctx = [context(z) for z in (dx, bool(first), False, bool(second), False)]
    idx = Tensor("indices", (T, K), "i64" if wide else "i32")
    w = Tensor("weights", (T, K), F)
    x = Tensor("x", (T, H))
    states = {}
    calls = []
    kept = []
    host = []

    def prepare(handle, ids, counts, k, alignment, total, starts):
        assert (handle, ids, counts, k, alignment, total, tag(starts)) == (
            buf.handle_mem,
            idx,
            buf.tokens_per_expert,
            K,
            256,
            buf.total_recv_tokens,
            "starts",
        )
        calls.append("prepare")

    def dispatch_forward(
        handle,
        ids,
        tokens,
        weights,
        fc1,
        counts,
        offsets,
        k,
        align,
        total,
        cap,
        rq,
        aq,
        *,
        glu_gate_then_up,
        counts_ready,
        combine_chunk_hidden,
        **transport,
    ):
        assert (handle, ids, tokens, weights, tag(fc1), counts, k, align, total, cap) == (
            buf.handle_mem,
            idx,
            x,
            w,
            "first",
            buf.tokens_per_expert,
            K,
            256,
            buf.total_recv_tokens,
            buf.recv_capacity_per_rank,
        )
        assert (
            glu_gate_then_up == gate
            and (counts_ready is not None) == eager
            and combine_chunk_hidden == 256
        )
        assert tag(offsets) == "offsets"
        states["offsets"] = offsets
        if mx:
            assert rq is ops.dispatch_transport and aq is ops.gemm_rowwise
            assert transport["transport_quantizer"] is rq and transport["symm_input"] == symm
            assert (transport["transport_out"] is not None) == symm
            recv = NS(_rowwise_data=Tensor("data"), _rowwise_scale_inv=Tensor("scales"))
        else:
            assert rq is None and aq is None and not transport
            recv = Tensor("recv", (N, H))
        calls.append("dispatch")
        return recv, Tensor("routing", (N,), F), Tensor("pre", (N, 2 * D)), Tensor("act", (N, D))

    def combine_forward(
        handle, act, offsets, fc2, expert, out, k, align, itype, weights, *, combine_chunk_hidden
    ):
        assert (
            handle,
            tag(act),
            offsets,
            tag(fc2),
            expert.shape,
            out.shape,
            k,
            align,
            itype,
            combine_chunk_hidden,
        ) == (
            buf.handle_mem,
            "act",
            states["offsets"],
            "second",
            (N, H),
            (T, H),
            K,
            256,
            idx.dtype,
            256,
        )
        states["combineWeight"] = tag(weights)
        out.name = "result"
        calls.append("combine")

    def record_grad(fc, weight, wgrad_input, weight_grad, accumulate_weight_grad):
        name = fc.weight.rowwise_data.name
        assert tag(weight._columnwise_data if mx else weight) == (name + "C" if mx else name)
        dest = (
            "none"
            if weight_grad is None
            else "main" if weight_grad is fc.weight.main_grad else "new"
        )
        states[name] = (dest, accumulate_weight_grad, weight_grad)
        if weight_grad is not None:
            assert weight_grad.shape == fc.weight.logical_shape
        if mx and name == "first" and wgrad_input is not None:
            assert tag(wgrad_input._columnwise_data) == "column"
            wgrad_input = wgrad_input._rowwise_data
        return tag(wgrad_input)

    def combine_backward(
        handle,
        grad,
        pre,
        routing,
        offsets,
        weight,
        dout,
        dpre,
        dw,
        k,
        align,
        itype,
        *,
        act_out,
        glu_gate_then_up,
        wgrad_input,
        weight_grad,
        accumulate_weight_grad,
        combine_chunk_hidden,
        **transport,
    ):
        assert (handle, tag(grad), tag(pre), tag(routing), offsets, k, align, itype) == (
            buf.handle_mem,
            "g",
            "pre",
            "routing",
            states["offsets"],
            K,
            256,
            idx.dtype,
        )
        assert glu_gate_then_up == gate and combine_chunk_hidden == 256
        assert dout.shape == (N, H) and dpre.shape == (N, 2 * D)
        if mx:
            assert transport["transport_quantizer"] is ops.combine_bwd_transport
            assert transport["symm_input"] == symm
        else:
            assert not transport
        states["gradBuffers"] = [tag(dout), tag(dpre), tag(act_out)]
        states["secondInput"] = record_grad(
            b, weight, wgrad_input, weight_grad, accumulate_weight_grad
        )
        states["incoming"] = tag(dw)
        dpre.name = "dpre"
        dw.name = "merged"
        calls.append("combineB")

    def dispatch_backward(
        handle,
        dpre,
        dw,
        offsets,
        weight,
        drecv,
        tokens,
        weights,
        k,
        align,
        itype,
        *,
        wgrad_input,
        weight_grad,
        accumulate_weight_grad,
        combine_chunk_hidden,
    ):
        assert (handle, tag(dpre), tag(dw), offsets, k, align, itype, combine_chunk_hidden) == (
            buf.handle_mem,
            "dpre",
            "merged",
            states["offsets"],
            K,
            256,
            idx.dtype,
            256,
        )
        assert drecv.shape == (N, H) and tokens.shape == x.shape and weights.shape == w.shape
        states["firstInput"] = record_grad(
            a, weight, wgrad_input, weight_grad, accumulate_weight_grad
        )
        tokens.name, weights.name = "dx", "dw"
        calls.append("dispatchB")

    env.update(
        tex=NS(
            ep_prepare=prepare,
            ep_dispatch_gemm_fwd=dispatch_forward,
            ep_combine_gemm_fwd=combine_forward,
            ep_combine_gemm_bwd=combine_backward,
            ep_dispatch_gemm_bwd=dispatch_backward,
            ep_empty_operand=operand,
            ep_mxfp8_weight_operands=weight_operands,
        ),
        _get_or_create_dispatch_window=lambda *args: 1 if symm else None,
        is_cpu_offload_enabled=lambda: offload,
        start_offload=lambda *xs: host.extend(xs),
        mark_not_offload=lambda *xs: kept.extend(xs),
    )
    y, extras = fused.fuser_forward(
        ctx,
        x,
        basic_op_extra_inputs=[(idx, w), (), (), (), ()],
        prev_op_grad_output_quantizer=None,
        next_op_input_quantizer=None,
        basic_op_kwargs=[{}] * 5,
    )
    assert (
        tag(y) == "result"
        and extras[0][0] is buf.tokens_per_expert
        and tag(extras[0][1]) == "routing"
    )
    assert extras[1:] == [()] * 4 and buf.num_local_tokens == T
    remember("scale", (mx,), states["combineWeight"])
    if not train:
        assert all(not c.saved_tensors for c in ctx)
    else:
        assert ctx[1].buffer is buf and ctx[1].expert_token_offsets is states["offsets"]
        saved = ctx[1].saved_tensors
        remember("stash", (mx, bool(first), bool(second)), tags(saved))
        if offload:
            remember("offload", (mx, bool(first), bool(second)), [tags(host), tags(kept)])
        else:
            assert not host and not kept
        extra = Tensor("external", (N,), F) if external else None
        dt, params, routes = fused.fuser_backward(
            ctx, Tensor("g", (T, H)), basic_op_grad_extra_outputs=[(None, extra), (), (), (), ()]
        )
        assert routes[0][0] is None and routes[1:] == [(None,)] * 4
        assert params[0] == params[2] == params[4] == ()
        assert tag(extra) == ("external" if external else "_")
        remember("reverse", (dx, external), [states["incoming"], tag(dt), tag(routes[0][1])])
        remember(
            "gemm",
            (mx, bool(first), bool(second)),
            states["gradBuffers"] + [states["firstInput"], states["secondInput"]],
        )
        for layer_op, mode, grads in ((a, first, params[1]), (b, second, params[3])):
            dest, acc, written = states[layer_op.weight.rowwise_data.name]
            assert len(grads) == 1 and (grads[0] is None or grads[0] is written)
            remember(
                "dest", (mode,), [dest, bool(acc), layer_op.weight.marked, grads[0] is not None]
            )
    remember("calls", (eager, train), calls)


env = dict(
    FusedOperation=Base,
    NamedTuple=NamedTuple,
    GroupedTensor=Packed,
    MXFP8TensorStorage=Storage,
    MXFP8Quantizer=Quantizer,
    DType=NS(kFloat8E4M3="e4"),
    torch=NS(
        Tensor=Tensor,
        bfloat16=B,
        float32=F,
        int64="i64",
        int32="i32",
        contiguous_format="contiguous",
        is_autocast_enabled=lambda: False,
        empty=empty,
        zeros=zeros,
        cuda=NS(is_current_stream_capturing=lambda: False, Event=lambda: NS(record=lambda: None)),
    ),
    _deterministic_requested=lambda: False,
    OUTPUT_BUFFER_KEY="out",
    GRAD_INPUT_BUFFER_KEY="grad",
    validate_ep_buffer=lambda name, cfg, buf: buf,
    TensorSpec=NS,
    QuantizedTensorStorage=type("Q", (), {}),
    _dispatch_window_view=lambda *args: object(),
    clear_tensor_data=lambda *args: None,
    mark_grouped_tensor=lambda *args: None,
    mark_activation_offload=lambda *args: None,
    is_distributed_weight=lambda w: False,
    mark_wgrads_accumulated=mark,
    weight_grad_dtype=lambda *args: F,
    get_main_grad_from_param=lambda w, **kw: w.main_grad,
    view_main_grad_as_grouped_buffer=lambda g, *args, **kw: g,
    get_accumulate_flag_in_param=lambda w: w.accumulate,
)
load(env, "ops/basic/dispatch.py", ["_validate_dispatch_input", "_validate_routing_inputs"])
load(env, "ops/_common.py", ["is_quantized_tensor", "maybe_dequantize"])
load(
    env,
    "ops/fused/grouped_mlp.py",
    ["_prepare_weight_grad", "_postprocess_param_grads", "_bf16_packed_weight"],
)
load(
    env,
    M,
    [
        "FusedMoE",
        "_BackwardInputs",
        "_Bf16Operands",
        "_MXFP8Operands",
        "_check_deterministic",
        "_bf16_grad_output",
        "_MXFP8WeightOperands",
        "_mxfp8_quantizer",
        "_make_mxfp8_storage",
        "_mxfp8_weight_operands",
        "_bf16_weight_operand",
    ],
)
traces = {}
for combo in product(range(3), range(4), range(4), *((False, True),) * 7):
    run(*combo)

lines = ["import MoEOverlapSpec", "", "namespace MoE.Overlap"]
for name, rows in traces.items():
    count = len(next(iter(rows)))
    argtype = "Mode" if name == "dest" else "Bool"
    typ = {"scale": "String", "dest": "Destination", "offload": "List (List String)"}.get(
        name, "List String"
    )
    args = ", ".join(f"x{i}" for i in range(count))
    lines.append(
        f"\ndef {name} ({args.replace(',','')} : {argtype}) : {typ} :=\n  match {args} with"
    )
    for inputs, result in rows.items():
        key = ", ".join(str(x).lower() for x in inputs)
        if name == "dest":
            key = [".frozen", ".regular", ".overwrite", ".accumulate"][inputs[0]]
            out = "⟨" + ", ".join(map(json.dumps, result)) + "⟩"
        else:
            out = json.dumps(result)
        lines.append(f"  | {key} => {out}")
Path("ExtractedMoEOverlap.lean").write_text("\n".join(lines + ["", "end MoE.Overlap", ""]))

# Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# See LICENSE for license information.

"""Trace the graph-mode EP fusers through the four actual custom-op registrations."""

import ast
import copy
from dataclasses import dataclass
from itertools import product
from pathlib import Path
from types import SimpleNamespace as NS

from abstract import ROOT, Tensor, B, F, load


class Elements:
    def __init__(self, rows, cols):
        self.rows, self.cols = rows, cols

    def __floordiv__(self, divisor):
        assert self.cols == divisor
        return self.rows


class Meta(Tensor):
    def is_contiguous(self):
        return True

    def view(self, shape):
        assert self.shape == shape
        return self

    def numel(self):
        return Elements(*self.shape)

    def dim(self):
        return self.ndim

    def to(self, dtype):
        return self if self.dtype == dtype else Meta(self.shape, dtype, self.device)


class Quantized(Meta):
    def dequantize(self, dtype):
        return Meta(self.shape, dtype, self.device)


def alloc(*shape, dtype, device):
    return Meta(shape, dtype, device)


ops = {
    "prepare_and_dispatch": (
        "handle_mem",
        "tokens_per_expert",
        "total_recv_tokens",
        "recv_tokens",
        "recv_topk_weights",
        "recv_scale_inv",
    ),
    "combine": ("result",),
    "combine_bwd": ("grad_expert_out", "grad_expert_out_scale_inv"),
    "dispatch_bwd": ("grad_tokens", "grad_topk_weights"),
}
tree = ast.parse((ROOT / "ep.py").read_text())


def registration(name, fake, env):
    symbol = f"_{name}_op"
    real = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == symbol)
    (registered,) = [
        n
        for n in tree.body
        if isinstance(n, ast.FunctionDef)
        and any(ast.unparse(d) == symbol + ".register_fake" for d in n.decorator_list)
    ]
    (decorator,) = real.decorator_list
    assert ast.unparse(decorator.func) == "torch.library.custom_op"
    assert ast.literal_eval(decorator.args[0].values[-1]) == "::" + name
    declarations = next(
        ast.literal_eval(k.value) for k in decorator.keywords if k.arg == "mutates_args"
    )
    assert declarations == ops[name]
    args = [x.arg for x in real.args.args]
    node = registered if fake else real
    bare = copy.copy(node)
    bare.name = name
    bare.decorator_list = []
    module = ast.Module(
        body=[ast.ImportFrom("__future__", [ast.alias("annotations")], 0), bare], type_ignores=[]
    )
    exec(compile(ast.fix_missing_locations(module), str(ROOT / "ep.py"), "exec"), env)

    def run(*values):
        bound = dict(zip(args, values, strict=True))

        def native(*operands):
            assert all(a is b for a, b in zip(values, operands, strict=True))
            assert all(isinstance(bound[key], (Tensor, type(None))) for key in declarations)
            called.append(name)

        setattr(env["tex"], "ep_" + name, native)
        result = env[name](*values)
        assert result is None
        seen.append(name)

    return run


def shape(xs):
    return "[" + ", ".join(map(str, xs)) + "]"


def describe(x):
    assert x.device == "gpu" and x.is_contiguous()
    return f'dense d "{x.dtype}" {shape(x.shape)}'


def trace(fake, training, idx, quant_y, quant_u, missing):
    seen.clear()
    called.clear()
    torch = NS(
        Tensor=Tensor, float32=F, bfloat16=B, int64="i64", uint8="u8", zeros=alloc, empty=alloc
    )
    env = dict(
        __name__=__name__,
        dataclass=dataclass,
        torch=torch,
        tex=NS(),
        TensorSpec=NS,
        QuantizedTensorStorage=Quantized,
        MXFP8TensorStorage=Quantized,
        validate_ep_buffer=lambda name, cfg, buf: buf,
    )
    torch.ops = NS(transformer_engine_ep=NS(**{key: registration(key, fake, env) for key in ops}))
    load(
        env,
        "ep.py",
        [
            "_ep_prepare_and_dispatch_fwd",
            "_ep_dispatch_bwd",
            "_ep_combine_fwd",
            "_ep_combine_bwd",
            "_DispatchState",
            "_CombineState",
            "_alloc_io",
            "_require_payload_dtype",
        ],
    )
    load(env, "ops/_common.py", ["is_quantized_tensor", "maybe_dequantize"])

    def fuser(name, owner, *validators):
        path = f"ops/basic/{name}.py"
        load(env, path, validators)
        return load(env, path, ["fuser_forward", "fuser_backward"], owner)

    dispatch = fuser(
        "dispatch", "MoeDispatch", "_validate_dispatch_input", "_validate_routing_inputs"
    )
    combine = fuser(
        "combine", "MoeCombine", "_validate_combine_inputs", "_validate_combine_grad_output"
    )
    m, n, h, k = "d.tokens", "d.slots", "d.hidden", "d.topK"
    buf = NS(
        device="gpu",
        hidden_dim=h,
        top_k=k,
        alignment="d.alignment",
        payload_dtype=B,
        dispatch_fwd_quant_recipe=None,
        combine_bwd_quant_recipe=None,
        eager=False,
        zero_copy=False,
        recv_capacity_per_rank=n,
        handle_mem=Meta(("d.handle",), "u8"),
        tokens_per_expert=Meta(("d.experts",), "i64"),
        total_recv_tokens=Meta((1,), "i64"),
    )
    mod = NS(config=buf, buffer=buf)
    dc, cc = NS(requires_grad=training), NS(requires_grad=training)
    kw = dict(
        prev_op_grad_output_quantizer=None, next_op_input_quantizer=None, basic_op_kwargs=[{}]
    )
    indices = Meta((m, k), idx)
    rx, [(counts, rw)] = dispatch["fuser_forward"](
        mod, [dc], Meta((m, h), B), basic_op_extra_inputs=[(indices, Meta((m, k), F))], **kw
    )
    y = (Quantized if quant_y else Meta)((n, h), B)
    out, extra = combine["fuser_forward"](mod, [cc], y, basic_op_extra_inputs=[(indices,)], **kw)
    assert extra == [()] and counts is buf.tokens_per_expert and buf.topk_idx_dtype == idx
    outputs = ", ".join(map(describe, [rx, counts, rw, out]))
    state, grads = "none", "[]"
    if training:
        a, b = dc.dispatch_state, cc.combine_state
        assert dc.prev_op_grad_output_quantizer is None
        assert a.handle_mem is b.handle_mem is buf.handle_mem and b.token_counts is counts
        assert a.layer_args == b.layer_args and a.hidden_dim == h and a.top_k == k
        assert b.device == "gpu" and b.grad_out is b.bwd_quant_recipe is None
        assert not (a.eager or a.is_scaled or b.eager or b.zero_copy)
        top, align, dtype = a.layer_args
        state = (
            f"some ⟨{describe(a.handle_mem)}, {describe(b.token_counts)}, {shape(a.tokens_shape)}, "
            f'{shape(a.topk_weights_shape)}, {shape(b.expert_out_shape)}, "{b.expert_out_dtype}", '
            f'"{dtype}", {a.tokens_T_flat}, {a.topk_T_flat}, {top}, {align}⟩'
        )
        gy, params, extras = combine["fuser_backward"](
            mod, [cc], Meta((m, h), B), basic_op_grad_extra_outputs=[()]
        )
        assert params == [()] and extras == [(None,)]
        u = (Quantized if quant_u else Meta)((n, h), B)
        v = None if missing else Meta((n,), F)
        gx, params, [(di, gw)] = dispatch["fuser_backward"](
            mod, [dc], u, basic_op_grad_extra_outputs=[(None, v)]
        )
        assert params == [()] and di is None
        grads = f"[some ({describe(gx)}), none, some ({describe(gw)}), some ({describe(gy)}), none]"
    else:
        assert not hasattr(dc, "dispatch_state") and not hasattr(cc, "combine_state")
    assert tuple(seen) == (tuple(ops) if training else tuple(ops)[:2])
    assert called == ([] if fake else seen)
    return f"⟨{buf.num_local_tokens}, [{outputs}], {state}, {grads}⟩"


seen, called = [], []


def main():
    lines = ["import MoECorrectnessSpec", "", "namespace MoE.Check"]
    for fake, name in ((False, "realEP"), (True, "fakeEP")):
        lines += [
            f"\ndef {name} (d : Dims) (train wide : Bool) : Result :=",
            "  match train, wide with",
        ]
        for train, wide in product((False, True), repeat=2):
            results = {
                trace(fake, train, "i64" if wide else "i32", *flags)
                for flags in product((False, True), repeat=3)
            }
            (result,) = results
            lines.append(f"  | {str(train).lower()}, {str(wide).lower()} => {result}")
    Path("ExtractedMoECorrectness.lean").write_text("\n".join(lines + ["", "end MoE.Check", ""]))


if __name__ == "__main__":
    main()

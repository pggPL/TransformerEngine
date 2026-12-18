# Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# See LICENSE for license information.

"""Trace LayerNormLinear column parallelism down to torch.distributed calls."""

import ast
import dataclasses
import json
from types import SimpleNamespace as NS

from abstract import B, load
from layers.NormLinear.correctness_support import snapshot
from metadata import Dim, TP
from symbolic import explore, render
from values import Value, gemm, option
from extract import assignment, one, fragment

P = TP("p")
K, N = Dim("d.k"), Dim("d.n")


class Gathered(Dim):
    def __mod__(self, value):
        assert value == P
        return 0

    def __floordiv__(self, value):
        assert value == P
        return M


class Local(Dim):
    def __mul__(self, value):
        assert value == P
        return Gathered(super().__mul__(value))


M = Local("d.m")


def install(env):
    load(
        env,
        "distributed.py",
        ["gather_along_first_dim", "reduce_scatter_along_first_dim", "allreduce"],
    )
    torch = env["torch"]
    torch.contiguous_format = object()
    torch.cuda.current_device = lambda: "gpu"

    def allocate(shape, *, dtype, device, **kw):
        assert dtype in (B, "fp32") and device == "gpu"
        result = Value(tuple(shape), "unused")
        result.dtype = dtype
        return result

    torch.empty = allocate


def trace(env, configure, init, mode, side, flags):
    c, layer, x = configure(env, {k: bool(v) for k, v in flags.items()})
    x.shape = (M, K)
    layer.tp_size = layer.tp_group = 1 if mode == "single" else P
    layer.parallel_mode = None if mode == "single" else "column"
    exec(
        init,
        env,
        dict(
            self=layer,
            sequence_parallel=mode == "sp",
            return_layernorm_output=c.returnNorm,
            return_layernorm_output_gathered=c.gathered,
        ),
    )
    state = NS(events=[], slots=[])

    def event(name):
        state.events.append(name)

    def transfer(name, out, src, group, async_op):
        assert group == P and out.dtype == src.dtype == B
        event(name)
        out.term = (
            f"({name} a.order {src.term})" if name != "reduceAll" else f"(reduceAll {src.term})"
        )
        return NS(wait=lambda: event("wait_" + name)) if async_op else None

    torch = env["torch"]
    torch.compiler.is_compiling = lambda: True
    dist = torch.distributed
    dist.all_reduce = lambda x, **kw: transfer("reduceAll", x, x, **kw)
    dist.all_gather_into_tensor = lambda y, x, **kw: transfer("gather", y, x, **kw)
    dist.reduce_scatter_tensor = lambda y, x, **kw: transfer("scatter", y, x, **kw)
    tex = env["tex"]
    fwd = tex.rmsnorm_fwd if c.rms else tex.layernorm_fwd
    bwd = tex.rmsnorm_bwd if c.rms else tex.layernorm_bwd

    def normalize(*args):
        event("norm")
        z, mu, s = fwd(*args)
        z.term = "a.z"
        state.mu, state.s = mu, s
        return z, mu, s

    def backward(g, *args):
        event("pull")
        assert args[0] is x and args[-3] is layer.layer_norm_weight
        assert args[-4] is state.s and (c.rms or args[-5] is state.mu)
        dx, *rest = bwd(g, *args)
        state.dz = g.term
        dx.term = f"(a.pull {g.term})"
        return dx, *rest

    def kernel(a, ta, b, tb, *args, **kwargs):
        out, *rest = gemm(a, ta, b, tb, *args, **kwargs)
        name = "project" if ta else ("weightGrad" if tb else "inputGrad")
        event(name)
        assert args[3] is None
        out.term = f"({name} t {a.term} {b.term})"
        return out, *rest

    setattr(tex, "rmsnorm_fwd" if c.rms else "layernorm_fwd", normalize)
    setattr(tex, "rmsnorm_bwd" if c.rms else "layernorm_bwd", backward)
    tex.generic_gemm = kernel

    def to(t):
        return env["to_tensor_spec"](t) if side == "fake" and t is not None else t

    def compiled(args):
        torch.is_grad_enabled = lambda: False
        assert args.tp_group == args.tp_size == layer.tp_size
        assert args.sequence_parallel == (mode == "sp")
        assert args.parallel_mode == layer.parallel_mode
        assert args.return_layernorm_output_gathered == (c.gathered and c.returnNorm)
        assert not args.fp8 and not args.return_input and args.bias is None
        inputs = {
            name: to(getattr(args, name)) for name in ("inp", "weight", "ln_weight", "ln_bias")
        }
        args = dataclasses.replace(args, **inputs)
        y, z, ws, save, attrs = env["_layernorm_linear_forward_" + side](args)
        assert ws is None and attrs["ln_out_needs_gather"] == (mode == "sp" and c.dw)
        state.slots.extend(snapshot((y, z), inputs, {}))
        state.slots.extend(snapshot(save, inputs, {}, attrs["saved_tensor_aliases"]))
        b = env["LayerNormLinearBwdArgs"]()
        restored = env["_layernorm_linear_setup_ctx"](b, args, (y, z, ws), attrs, save)
        b.setup_saved_tensors(NS(saved_tensors=restored))
        g = to(Value(y.shape, "a.g"))
        total = mode == "sp" and c.gathered
        h = to(Value(z.shape, "a.total" if total else "a.h")) if z is not None else None
        b.setup_grad_outputs((g, h, None))
        grads = env["_layernorm_linear_backward_" + side](b)
        state.slots.extend(snapshot(grads, {}, {}))
        if side == "impl" and c.dx and c.dw:
            dx, _, _, dw, db = grads
            assert db is None
            state.values = (
                y.term,
                option(None if total else z),
                option(z if total else None),
                state.dz,
                dx.term,
                dw.term,
            )
        return y, z, ws

    env["_layernorm_linear_op"] = compiled
    outputs = layer.forward(x)
    assert isinstance(outputs, tuple) == c.returnNorm and len(state.slots) == 15
    return state


def emit(env, configure, init):
    install(env)
    lines = ["namespace NormLinearChecked.Parallel", "open NormMeta Joint"]
    row = fragment(
        one(
            s
            for s in init.body
            if isinstance(s, ast.If) and ast.unparse(s.test) == "self.parallel_mode == 'row'"
        )
    )
    try:
        exec(row, env, dict(self=NS(parallel_mode="row")))
    except NotImplementedError:
        lines.append("def rowRejected := true")
    else:
        lines.append("def rowRejected := false")
    route = fragment(
        assignment(init, "self.sequence_parallel"),
        assignment(init, "self.return_layernorm_output_gathered"),
    )
    bits = ["rms", "returnNorm", "gathered", "dx", "dw"]
    for mode in ("single", "tp", "sp"):

        def run(side, flags):
            return trace(env, configure, route, mode, side, flags)

        for side in ("impl", "fake"):

            def get_slots(flags):
                state = run(side, flags)
                row = state.slots
                if side == "impl":
                    row.append(json.dumps(state.events))
                return row

            terms, count = explore(bits, get_slots)
            if side == "impl":
                lines.append(f"def {mode}Events (c : Config) : List String := {render(terms[-1])}")
                terms = terms[:-1]
            slots = ",\n   ".join(map(render, terms))
            p = "p" if " p)" in slots else "_p"
            lines.append(
                f"def {mode}{side} (c : Config) (d : Dims) ({p} : Nat) : List Slot :=\n  [{slots}]"
            )
            print("LayerNormLinear parallel", mode, side, count, "paths")
        terms, _ = explore(
            bits[:3], lambda flags: run("impl", dict(flags, dx=True, dw=True)).values
        )
        body = ",\n   ".join(map(render, terms))
        length = "(m*p)" if mode == "sp" else "m"
        lines.append(
            f"def {mode} {{m n k p : Nat}} (t : Tex n k) (c : Config) "
            f"(a : Inputs p m n k {length}) : Result p m n k {length} :=\n  ⟨{body}⟩"
        )
    lines.append("end NormLinearChecked.Parallel")
    return "\n\n".join(lines)

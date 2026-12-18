# Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# See LICENSE for license information.

"""Run column sequence parallelism through Userbuffers and cuBLASMp."""

import dataclasses
from pathlib import Path
from types import SimpleNamespace as NS

from layers.NormLinear import check_admission as public
from layers.NormLinear import correctness as layer
from layers.NormLinear.correctness_support import snapshot
import collectives as comm
import public_linear
import values
from constructor import constructor
from abstract import B
from symbolic import explore, render
from values import Value, option

FLAGS = "rms returnNorm fp8 dw ag rsD bulkD bulkW mp".split()
DIMS = {comm.L: "d.m", comm.K: "d.k", comm.N: "d.n", comm.M: "(d.m * p)"}


class Buffer(comm.Buffer):
    reduced = False

    def get_buffer(self, shape, local_chunk=False):
        if local_chunk and self.full is not None and not self.reduced:
            return Value(tuple(shape), f"(net.chunk {self.full.term})")
        return super().get_buffer(shape, local_chunk)


def transports(env, c, model):
    buffers = dict(
        fc1_fprop=Buffer(c.mp, c.fp8),
        fc1_dgrad=Buffer(c.mp, c.fp8 and model.ub_bulk_dgrad),
        fc1_wgrad=Buffer(c.mp, False),
    )
    env["get_ub"] = lambda name, fp8: buffers[name]
    torch, tex = env["torch"], env["tex"]
    torch.compiler.is_compiling = lambda: True
    state = NS(slots=[], reductions=[], gathers=[])

    def kernel(a, ta, b, tb, *args, **kw):
        ub = kw["comm_overlap"]
        if kw["comm_type"] == "RS":
            assert not ta and ub is buffers["fc1_wgrad" if tb else "fc1_dgrad"]
            assert tb == kw["bulk_overlap"]
            ub.reduced = True
            state.reductions.append(".wgrad" if tb else ".dgrad")
        if kw["comm_type"] == "AG":
            assert not tb and ub is buffers["fc1_fprop" if ta else "fc1_dgrad"]
            assert ta != kw["bulk_overlap"]
            state.gathers.append(".fused" if ta else ".bulk")
        return comm.native(a, ta, b, tb, *args, **kw)

    def rs(*args, **kwargs):
        state.reductions.append(".nccl")
        return comm.reduce(*args, scatter=True, **kwargs)

    def ag(*args, **kwargs):
        state.gathers.append(".nccl")
        return env["gather"](*args, **kwargs)

    env["gather_along_first_dim"] = ag
    env["reduce_scatter_along_first_dim"] = rs
    tex.generic_gemm = kernel
    return state


def linear_capture(env, scope, side, flags):
    c = NS(**flags)
    scope["mp"] = c.mp
    obj = scope["Linear"](
        16,
        16,
        tp_group=2,
        params_dtype=B,
        parallel_mode="column",
        sequence_parallel=True,
        ub_name="fc1",
        ub_overlap_ag=c.ag,
        ub_overlap_rs_dgrad=c.rsD,
        ub_bulk_dgrad=c.bulkD,
        ub_bulk_wgrad=bool(c.bulkW),
        bias=False,
    )
    assert obj.tp_size == obj.tp_group == 2 and obj.parameter_split_sizes == [8]
    c.parallel, c.sequence, c.group = "column", True, comm.P
    c.fsdp_group, c.fsdp2, c.overlap = None, False, ""
    c.returnB = c.save = c.extra = c.delay = c.fuse = False
    c.override = c.known = c.fp8_output = c.fp8_grad = c.compiling = False
    x = Value((comm.L, comm.K), "a.z")
    w = Value((comm.N, comm.K), "a.w")
    x.requires_grad, w.requires_grad = True, c.dw

    def q(role):
        if not c.fp8:
            return None
        quantizer = env["Float8CurrentScalingQuantizer"]()
        quantizer.role = role
        return quantizer

    model = public_linear.module(env, c, w, None, q, None)
    vars(model).update(vars(obj))
    model.tp_size = model.tp_group = comm.P
    assert model.weight is w and not model.use_bias
    env["using_cublasmp_backend"] = lambda: c.mp
    env["_cublasmp_keeps_gathered_input"] = lambda: False
    state = transports(env, c, model)
    torch = env["torch"]
    if side == "eager":
        y, _, _, ctx = public_linear.forward(env, c, model, x, True)
        assert y.shape == (comm.M, comm.N)
        dw, dx, db, meta = env["_Linear"].backward(ctx, Value((comm.M, comm.N), "a.g"), None, None)
        assert meta is db is None
        state.values = (y.term, dx.term, option(dw))
    else:

        def to(t):
            return env["to_tensor_spec"](t) if side == "fake" and t is not None else t

        def compiled(args):
            torch.is_grad_enabled = lambda: False
            assert args.tp_size is args.tp_group is comm.P and args.sequence_parallel
            assert args.inp is x and args.weight is w and args.bias is None
            inputs = {"inp": to(x), "weight": to(w)}
            args = dataclasses.replace(args, **inputs)
            y, ws, saved, attrs = env["_linear_forward_" + side](args)
            assert ws is None
            state.slots.extend(snapshot((y,), inputs, DIMS))
            state.slots.extend(snapshot(saved, inputs, DIMS, attrs["saved_tensor_aliases"]))
            b = env["LinearBwdArgs"]()
            b.inputmat, b.weight_fp8, b.saved_weight, b.bias = env["_linear_setup_ctx"](
                b, args, (y, ws), attrs, saved
            )
            assert y.shape == (comm.M, comm.N)
            b.grad_output = to(Value((comm.M, comm.N), "a.g"))
            grads = env["_linear_backward_" + side](b)
            state.slots.extend(snapshot(grads, {}, DIMS))
            if side == "impl":
                dw, dx, db = grads
                assert db is None
                state.values = (y.term, dx.term, option(dw))
            return y, ws

        env["_linear_op"] = compiled
        env["FP8GlobalStateManager"].is_fp8_enabled = lambda: c.fp8
        env["FP8GlobalStateManager"].get_fp8_recipe = lambda: NS(
            backward_override=None, custom=lambda: False
        )
        torch.is_grad_enabled = lambda: True
        torch.compiler.is_compiling = lambda: True
        model.forward(x)
        assert len(state.slots) == 8
    if side == "fake":
        return state.slots
    return (*state.slots, "[" + ", ".join(state.reductions) + "]", *state.values)


def linear(side):
    env = values.setup()
    scope = constructor(env)
    scope["warnings"] = env["warnings"]
    if side != "fake":
        comm.install(env)
        env["gather"] = env["gather_along_first_dim"]
        env["torch"].cuda.current_device = lambda: "gpu"
        quantize = env["tex"].quantize
        env["tex"].quantize = lambda *a, **k: comm.tag(quantize(*a, **k))
    terms, count = explore(FLAGS[2:], lambda flags: linear_capture(env, scope, side, flags))
    print("Linear overlap", side, count, "paths", flush=True)
    words = list(map(render, terms))
    name = "linear" + side.title()
    result = ""
    if side != "eager":
        slots = ",\n   ".join(words[:8])
        result = (
            f"def {name}Slots (c : Request) (d : Dims) (p : Nat) : List Slot :=\n  [{slots}]\n\n"
        )
    if side != "fake":
        body = ",\n   ".join(words[-3:])
        result += (
            f"def {name}Reductions (c : Request) : List Launch := {words[-4]}\n\n"
            f"def {name} {{p m n k : Nat}} (t : Products p m n k) (net : Network p m k) "
            "(q : Quant p m n k) (c : Request) (a : Inputs p m n k (m*p)) "
            f": Projection p m n k :=\n  ⟨{body}⟩"
        )
    return result


def capture(env, scope, side, flags):
    settings = dict(flags, column=True, multi=True, sp=True, dx=True)
    c, model, x = public.fresh(env, scope, settings, layer.configure)
    assert model.tp_size == model.tp_group == 2
    model.tp_size = model.tp_group = comm.P
    model.weight.shape = (comm.N, comm.K)
    x.shape = (comm.L, comm.K)
    state = transports(env, c, model)
    torch, tex = env["torch"], env["tex"]
    pull = "rmsnorm_bwd" if c.rms else "layernorm_bwd"
    original = getattr(tex, pull)

    def backward(g, *args):
        state.dz = g.term
        dx, *rest = original(g, *args)
        dx.term = f"(a.pull {g.term})"
        return dx, *rest

    setattr(tex, pull, backward)

    def to(t):
        return env["to_tensor_spec"](t) if side == "fake" and t is not None else t

    def compiled(args):
        torch.is_grad_enabled = lambda: False
        assert args.tp_size is args.tp_group is comm.P and args.sequence_parallel
        assert args.bias is None and not args.return_layernorm_output_gathered
        inputs = {key: to(getattr(args, key)) for key in layer.NAMES}
        args = dataclasses.replace(args, **inputs)
        y, z, ws, saved, attrs = env["_layernorm_linear_forward_" + side](args)
        assert ws is None and attrs["ln_out_needs_gather"] == c.dw
        state.slots.extend(snapshot((y, z), inputs, DIMS))
        state.slots.extend(snapshot(saved, inputs, DIMS, attrs["saved_tensor_aliases"]))
        b = env["LayerNormLinearBwdArgs"]()
        restored = env["_layernorm_linear_setup_ctx"](b, args, (y, z, ws), attrs, saved)
        b.setup_saved_tensors(NS(saved_tensors=restored))
        g = to(Value(y.shape, "a.g"))
        h = to(Value(z.shape, "a.h")) if z is not None else None
        b.setup_grad_outputs((g, h, None))
        grads = env["_layernorm_linear_backward_" + side](b)
        state.slots.extend(snapshot(grads, {}, DIMS))
        if side == "impl":
            dx, _, _, dw, db = grads
            assert db is None
            state.values = (y.term, option(z), state.dz, dx.term, option(dw))
        return y, z, ws

    env["_layernorm_linear_op"] = compiled
    out = model.forward(x)
    assert isinstance(out, tuple) == c.returnNorm and len(state.slots) == 15
    if side == "fake":
        return state.slots
    return (
        *state.slots,
        "[" + ", ".join(state.reductions) + "]",
        "[" + ", ".join(state.gathers) + "]",
        *state.values,
    )


def extract(side):
    env, scope = public.setup()
    if side == "impl":
        comm.install(env)
        env["gather"] = env["gather_along_first_dim"]
        env["torch"].cuda.current_device = lambda: "gpu"
        env["tex"].quantize = lambda *a, **k: comm.tag(env["quantize"](*a, **k))
    terms, count = explore(FLAGS, lambda flags: capture(env, scope, side, flags))
    print("LayerNormLinear overlap", side, count, "paths", flush=True)
    slots = ",\n   ".join(map(render, terms[:15]))
    result = f"def {side} (c : Request) (d : Dims) (p : Nat) : List Slot :=\n  [{slots}]"
    if side == "impl":
        values = ",\n   ".join(map(render, terms[17:])).replace("nf.y", "a.z")
        result += (
            f"\n\ndef launches (c : Request) : List Launch := {render(terms[15])}\n\n"
            f"def gathers (c : Request) : List Gather := {render(terms[16])}\n\n"
            "def execute {p m n k : Nat} (t : Products p m n k) (net : Network p m k) "
            "(q : Quant p m n k) (c : Request) (a : Inputs p m n k (m*p)) "
            f": Output p m n k :=\n  ⟨{values}⟩"
        )
    return result


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("The extractor requires Python assertions")
    Path("ExtractedNormLinearOverlap.lean").write_text(
        "import NormLinearOverlapSpec\n\n"
        "namespace NormLinearOverlap\nopen NormLinearChecked NormLinearChecked.Parallel NormMeta\n"
        + extract("impl")
        + "\n\n"
        + extract("fake")
        + "\n\n"
        + "\n\n".join(map(linear, ("impl", "fake", "eager")))
        + "\nend NormLinearOverlap\n"
    )

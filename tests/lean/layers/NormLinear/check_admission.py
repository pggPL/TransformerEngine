# Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# See LICENSE for license information.

"""Run LayerNormLinear.__init__, public routing and recipe admission on abstract parameters."""

import ast
import copy
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import patch

from abstract import B, ROOT, discard, load
from layers.NormLinear import correctness as layer
from symbolic import explore, render
from admission import recipe_policy
from constructor import Base
from extract import assignment, function, one
from values import Value

INIT = (
    "rms badNorm badMode row column multi sp delay ag rsD bulkD bulkW named ready "
    "odd split badSize unaligned primary"
).split()
OVERLAP = "column multi sp ag rsD rsF bulkD bulkW mp".split()
ROUTE = layer.GUARD + ["compile", "fsdp2", "known", "first", "hit"]
WIRING = "rms centered bias returnB returnInput returnNorm gathered fuse delay dx dw trainB".split()
CTOR_NAMES = """
self in_features out_features eps sequence_parallel fuse_wgrad_accumulation tp_group tp_size
get_rng_state_tracker init_method bias normalization return_bias params_dtype parallel_mode
return_layernorm_output return_layernorm_output_gathered parameters_split zero_centered_gamma device
ub_overlap_ag ub_overlap_rs ub_overlap_rs_dgrad ub_bulk_wgrad ub_bulk_dgrad ub_name delay_wgrad_compute
symmetric_ar_type name return_input
""".split()


class Storage:
    def __init__(self, *sizes, **kwargs):
        self.shape = sizes

    def __getitem__(self, key):
        assert isinstance(key, slice)
        return Storage(len(range(self.shape[0])[key]), *self.shape[1:])

    def to(self, **kwargs):
        return Value((0,), "absent")


class Parameters(Base):
    init_fp8_metadata = discard

    def register_parameter(self, name, param, **kwargs):
        super().register_parameter(name, param, **kwargs)
        setattr(self, name, param)


def setup():
    env = layer.setup()
    cls = copy.copy(
        one(
            n
            for n in layer.TREE.body
            if isinstance(n, ast.ClassDef) and n.name == "LayerNormLinear"
        )
    )
    for fn, names in (
        (layer.INIT, CTOR_NAMES),
        (function("forward", cls), "self inp is_first_microbatch fp8_output fp8_grad".split()),
    ):
        assert [a.arg for a in fn.args.args] == names
        assert not (fn.args.kwonlyargs or fn.args.vararg or fn.args.kwarg or fn.args.posonlyargs)
    cls.bases = [ast.Name(id="Parameters", ctx=ast.Load()), ast.Name(id="Linear", ctx=ast.Load())]
    cls.body = [layer.INIT]
    module = ast.Module(
        body=[ast.ImportFrom("__future__", [ast.alias("annotations")], 0), cls], type_ignores=[]
    )
    modes = assignment(ast.parse((ROOT / "constants.py").read_text()), "GemmParallelModes")
    scope = dict(
        env,
        Parameters=Parameters,
        te_device_type=lambda: "cuda",
        torch=NS(empty=Storage, Tensor=Storage, nn=NS(Parameter=lambda t: Value(t.shape, "param"))),
        os=NS(getenv=lambda key, default: default),
        GemmParallelModes=ast.literal_eval(modes.value),
        get_default_init_method=discard,
        init_method_constant=discard,
        check_ub_name_initialized=discard,
    )
    load(scope, "utils.py", ["divide", "ensure_divisibility"])
    exec(compile(ast.fix_missing_locations(module), layer.SOURCE, "exec"), scope)
    return env, scope


def request(flags):
    fields = dict.fromkeys(INIT + OVERLAP + ROUTE + WIRING, False)
    fields.update(ready=True, named=True, opaque=True, train=True)
    fields.update(flags)
    return NS(**fields)


def construct(scope, c):
    scope["using_cublasmp_backend"] = lambda: c.mp
    scope["is_ub_initialized"] = lambda: c.ready
    scope["FP8GlobalStateManager"].with_fp8_parameters = lambda: c.primary
    mode = "bad" if c.badMode else "row" if c.row else "column" if c.column else None
    norm = "bad" if c.badNorm else "RMSNorm" if c.rms else "LayerNorm"
    out = 15 if c.odd else 16
    split = None
    if c.split:
        width = 7 if c.unaligned else 8
        split = dict(left=width, right=out - width + int(bool(c.badSize)))
    return scope["LayerNormLinear"](
        16,
        out,
        eps="a.eps",
        params_dtype=B,
        device="cuda",
        normalization=norm,
        zero_centered_gamma=c.centered,
        bias=c.bias,
        return_bias=c.returnB,
        return_input=c.returnInput,
        return_layernorm_output=c.returnNorm,
        return_layernorm_output_gathered=c.gathered,
        tp_group=2 if c.multi else None,
        parallel_mode=mode,
        sequence_parallel=c.sp,
        fuse_wgrad_accumulation=c.fuse,
        delay_wgrad_compute=c.delay,
        parameters_split=split,
        ub_name="fc1" if c.named else None,
        ub_overlap_ag=c.ag,
        ub_overlap_rs=c.rsF,
        ub_overlap_rs_dgrad=c.rsD,
        ub_bulk_wgrad=bool(c.bulkW),
        ub_bulk_dgrad=c.bulkD,
    )


def accepted(scope, flags):
    c = request(flags)
    try:
        mod = construct(scope, c)
    except (ValueError, RuntimeError, AssertionError):
        return ("false",)
    parts = [7 if c.unaligned else 8] if c.split else []
    parts.append((15 if c.odd else 16) - sum(parts))
    p = 2 if c.multi and c.column else 1
    assert mod.out_features == sum(parts) // p
    assert mod.parameter_split_sizes == [size // p for size in parts]
    assert [getattr(mod, name).shape for name in mod.weight_names] == [
        (size // p, 16) for size in parts
    ]
    return ("true",)


def run(env, scope, flags):
    c = request(flags)
    mod = construct(scope, c)
    mod.fp8, mod.fp8_calibration = c.fp8, False
    mod.activation_dtype = B
    mod.fsdp_group = 1 if c.manual else None
    mod.is_fsdp2 = c.fsdp2
    mod.is_debug_iter = lambda: False
    mod.prepare_forward = lambda x, **kw: x
    mod.end_forward = discard
    mod._warn_missing_output_quantizer_role = discard
    mod._enable_weight_preswizzle = lambda *args: False
    env["is_cpu_offload_enabled"] = lambda: c.offload
    env["is_value_opaque_quantizer"] = lambda q: c.opaque
    state = env["FP8GlobalStateManager"]
    state.fp8_graph_capturing = lambda: c.skip
    state.quantization_state.skip_fp8_weight_update_tensor = object()
    state.is_fp8_enabled = lambda: c.fp8
    state.get_fp8_recipe = lambda: NS(backward_override=None)

    def q():
        return env["Float8CurrentScalingQuantizer"]() if c.fp8 else None

    mod.quantizers = dict(scaling_fwd=[q(), q(), q()], scaling_bwd=[q(), q()])
    old = object()
    mod._fp8_workspaces = {"weight": old} if c.hit else {}
    for name, p in mod.params.items():
        p.requires_grad = True
        assert bool(getattr(p, "skip_backward_post_hook", False)) == (
            bool(c.delay) and name in ("weight", "bias")
        )
    mod.weight.requires_grad = c.dw
    mod.bias.requires_grad = c.trainB if c.bias else False
    x = Value((8, 16), "x")
    x.requires_grad = c.dx
    env["torch"].compiler.is_compiling = lambda: c.compile
    env["torch"].is_grad_enabled = lambda: c.train
    ctx = NS()

    def record(args, compiled):
        assert args.weight is mod.weight and args.inp is x
        assert args.ln_weight is mod.layer_norm_weight and args.ln_bias is mod.layer_norm_bias
        assert args.wgrad_store is (None if compiled else mod.wgrad_store)
        assert args.weight_workspace is None or args.weight_workspace is old
        assert args.is_grad_enabled == c.train
        ctx.args = args
        ctx.compiled = compiled
        ctx.y = Value((8, mod.out_features), "y")
        ctx.z = Value(x.shape, "z") if args.return_layernorm_output else None
        return ctx.y, ctx.z, None

    def eager(inp, gamma, beta, w, b, args, train):
        assert inp is x and gamma is mod.layer_norm_weight and beta is mod.layer_norm_bias
        assert w is mod.weight and b is args.bias and train == c.train
        return *record(args, False), inp if args.return_input else None

    env["_layernorm_linear_op"] = lambda args: record(args, True)
    env["_layernorm_linear_eager"] = eager
    out = mod.forward(x, bool(c.first) if c.known else None, c.quantOut, c.quantIn)
    y, *rest = out if isinstance(out, tuple) else (out,)
    assert y is ctx.y
    if c.returnB:
        assert rest.pop(0) is mod.bias
        assert mod.bias.shape == ((mod.out_features,) if c.bias else (0,))
    if c.returnNorm:
        assert rest.pop(0) is ctx.z
    if c.returnInput:
        assert rest.pop(0) is x
    assert not rest
    return ctx


def overlap(env, scope, flags):
    a = run(env, scope, flags).args
    assert not a.ub_overlap_rs_fprop and not a.ub_overlap_ag_dgrad
    return tuple(
        map(
            layer.boolean,
            (
                a.tensor_parallel,
                a.sequence_parallel,
                a.ub_overlap_ag_fprop,
                a.ub_overlap_rs_dgrad,
                a.ub_bulk_dgrad,
                a.ub_bulk_wgrad,
            ),
        )
    )


def dispatch(env, scope, flags):
    ctx = run(env, scope, flags)
    a = ctx.args
    return tuple(
        map(
            layer.boolean,
            (
                ctx.compiled,
                a.cache_weight,
                a.weight_workspace is not None,
                a.is_first_microbatch is not None,
                a.is_first_microbatch is True,
                a.output_quantizer is not None,
                a.grad_input_quantizer is not None,
            ),
        )
    )


def wiring(env, scope, flags):
    a = run(env, scope, flags).args
    return tuple(
        map(
            layer.boolean,
            (
                a.normalization == "RMSNorm",
                a.zero_centered_gamma,
                a.ln_bias is not None,
                a.bias is not None,
                a.bias_requires_grad,
                a.input_requires_grad,
                a.weight_requires_grad,
                a.return_input,
                a.return_layernorm_output,
                a.return_layernorm_output_gathered,
                a.fuse_wgrad_accumulation,
                a.wgrad_store.delay_wgrad_compute(),
            ),
        )
    )


def fresh(env, scope, flags, prepare):
    c, template, x = prepare(env, flags)
    public = request(dict(flags, delay=c.delay, returnB=c.returnB))
    model = construct(scope, public)
    for name in (
        "fp8",
        "fp8_calibration",
        "activation_dtype",
        "fsdp_group",
        "is_fsdp2",
        "quantizers",
        "_fp8_workspaces",
        "is_debug_iter",
        "prepare_forward",
        "end_forward",
        "_warn_missing_output_quantizer_role",
        "_enable_weight_preswizzle",
        "_trigger_wgrad_accumulation_and_reduce_hooks",
    ):
        setattr(model, name, getattr(template, name))
    for name, param in model.params.items():
        expected = getattr(template, name)
        width = 8 if public.multi and public.column and name in ("weight", "bias") else 16
        assert param.shape == (width,) + (16,) * (len(expected.shape) - 1)
        setattr(model, name, expected)
    if not c.bias:
        model.bias.requires_grad = False
    return c, model, x


def constructed():
    env, scope = setup()
    prepare = layer.configure

    def build(env, flags):
        return fresh(env, scope, flags, prepare)

    with patch.object(layer, "configure", build):
        result, count = explore(layer.TRAIN, lambda flags: layer.eager(env, flags))
    print("LayerNormLinear constructed training", count, "paths", flush=True)
    nf, nb, *terms = map(render, result)
    name = (
        "y returnedNorm returnedInput returnedB dx dgamma dbeta dw bias lateW lateB before main"
        " marked queued workspace"
    )
    body = "\n    ".join(f"{key} := {v}" for key, v in zip(name.split(), terms, strict=True))
    return (
        "open NormLinearChecked NormLinear Joint\n"
        "def constructed {m n k : ℕ} (u : Norm m k) (t : Tex n k) (q : Quant m n k) "
        "(c : Train) (a : Inputs m n k) (old : TELinear.Mat n k) : Trace m n k :=\n"
        f"  let nf := {nf}\n  let nb := {nb}\n  {{ {body} }}"
    )


def emit():
    if not __debug__:
        raise RuntimeError("The extractor requires Python assertions")
    env, scope = setup()
    lines = ["import NormLinearAdmissionSpec", "namespace NormLinearPublic", recipe_policy()]
    for name, keys, fn, args, output in (
        ("constructorOK", INIT, accepted, (scope,), "Bool"),
        ("overlap", OVERLAP, overlap, (env, scope), "Transport"),
        ("dispatch", ROUTE, dispatch, (env, scope), "Routing"),
        ("wiring", WIRING, wiring, (env, scope), "Arguments"),
    ):
        terms, count = explore(keys, lambda flags: fn(*args, flags))
        print("LayerNormLinear", name, count, "paths", flush=True)
        expr = ",\n   ".join(map(render, terms))
        if len(terms) > 1:
            expr = "⟨" + expr + "⟩"
        profile = dict(
            constructorOK="Constructor", overlap="Overlap", dispatch="Dispatch", wiring="Wiring"
        )[name]
        lines.append(f"def {name} (c : {profile}) : {output} :=\n  {expr}")
    lines.extend([constructed(), "end NormLinearPublic"])
    Path("ExtractedNormLinearAdmission.lean").write_text("\n\n".join(lines) + "\n")


if __name__ == "__main__":
    emit()

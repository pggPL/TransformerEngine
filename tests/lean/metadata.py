# Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# See LICENSE for license information.

"""Run Linear fake and real separately with symbolic shapes, then emit Lean terms."""

import itertools
import sys
from pathlib import Path
from types import SimpleNamespace as NS

from abstract import B, F, Tensor, discard, load, make_env

MODE = ("single", "column", "row", "colSP", "rowSP", "vector")
RECIPE = ("plain", "current", "dequant", "high")
CACHE = ("off", "miss", "hit", "rowOnly", "fsdp2", "primary")
GRAD = ("disabled", "quantizedOutput", "neither", "dx", "dw", "both")
AXES = dict(
    activation=(B, "fp16", F),
    recipe=RECIPE,
    grad=GRAD,
    cache=CACHE,
    mode=MODE,
    save=(False, True),
    bias=("absent", "frozen", "trainable"),
    nonTN=(False, True),
    x32=(False, True),
    w32=(False, True),
)
FIELDS = ("out", "workspace", "saveX", "saveW", "param", "bias", "dw", "dx", "db")
MID = object()


class Dim(str):
    def __mul__(self, other):
        return Dim(f"({self} * {other})")

    def __floordiv__(self, other):
        return Dim(f"({self} / {other})")


class TP(Dim):
    def __gt__(self, value):
        assert value == 1
        return True


def shape_code(shape):
    chunks = ["d.mid" if v is MID else f"[{v}]" for v in shape]
    return "(" + " ++ ".join(chunks) + ")"


def collect(x, group, *, scatter=False, async_op=False, **kwargs):
    s, *tail = x.shape
    size = s // group if scatter else s * group
    return Tensor((size, *tail), x.dtype), NS(wait=discard) if async_op else None


def gemm(w, x, *, out_dtype, layout="TN", bias=None, quantization_params=None, **kw):
    assert kw.get("out") is None
    if layout == "TN":
        assert w.shape[-1] == x.shape[-1]
        shape = (*x.shape[:-1], w.shape[0])
    elif layout == "NN":
        assert w.shape[0] == x.shape[-1]
        shape = (*x.shape[:-1], w.shape[1])
    else:
        assert layout == "NT"
        shape = (x.shape[-1], w.shape[-1])
    db = Tensor((shape[0],), out_dtype) if layout == "NT" and bias is not None else None
    result = Tensor(shape, out_dtype)
    if quantization_params is not None:
        result = quantization_params(result)
    return result, db, None, None


def slot(env, t, alias=None):
    if alias is not None:
        assert t is None
        return ".alias ." + {"weight_workspace": "old", "new_weight_workspace": "fresh"}.get(
            alias, alias
        )
    if t is None:
        return ".absent"
    assert t.device == "gpu"
    shape = shape_code(t.shape)
    if isinstance(t, env["TensorSpec"]):
        parts = dict(zip(t.inner_names(), t.create_inner_tensors(), strict=True))
        if not t.is_quantized:
            leaf = parts["data"]
            assert (leaf.shape, leaf.dtype, leaf.device) == (t.shape, t.dtype, t.device)
            return f".plain (dense {shape}) .{t.dtype} d.device"
        quantizer = t.quantizer
    elif isinstance(t, env["Float8TensorStorage"]):
        quantizer = t._quantizer
        parts = {k: v for k, _ in t._INNER_TENSORS if (v := getattr(t, k)) is not None}
    else:
        return f".plain (dense {shape}) .{t.dtype} d.device"
    assert all(v.device == t.device for v in parts.values())
    inner = ", ".join(
        f"⟨.{name[1:]}, dense {shape_code(v.shape)}, .{v.dtype}, d.device⟩"
        for name, v in parts.items()
    )
    return f".fp8 {shape} .{t.dtype} d.device .{quantizer.role} [{inner}]"


def check_supported(env, args):
    module = NS(
        _get_weight_and_bias_tensors=lambda: (args.weight, args.bias),
        fsdp_group=args.fsdp_group,
        wgrad_store=env["WeightGradStore"](False),
        fuse_wgrad_accumulation=args.fuse_wgrad_accumulation,
        return_input=args.return_input,
    )
    env["FP8GlobalStateManager"] = NS(is_fp8_enabled=lambda: args.fp8)
    reason = env["_compile_eager_fallback_reason"](
        module,
        args.inp,
        args.skip_fp8_weight_update,
        args.fp8_output,
        False,
        args.is_grad_enabled,
        args.debug,
    )
    assert reason is None, reason
    assert args.compile_unsupported_reason() is None


def run(env, side, cfg):
    dtype, recipe, grad, cache, mode, save, bias, env["nonTN"], x32, w32 = cfg
    fp8 = recipe != "plain"
    active = grad not in ("disabled", "quantizedOutput")
    dx, dw = grad in ("dx", "both"), grad in ("dw", "both")

    def q(role):
        quantizer = env["Float8CurrentScalingQuantizer"]()
        quantizer.role = role
        return quantizer

    k, n, s, g = map(Dim, ("d.k", "d.n", "d.s", "d.g"))
    x = Tensor((k,) if mode == "vector" else (s, MID, k), F if x32 else dtype)
    w = Tensor((n, k), F if w32 else dtype)
    p = TP("d.p") if mode not in ("single", "vector") else 1
    if fp8 and cache == "primary":
        w = q("weight")(w)
    old = None
    if fp8 and cache in ("hit", "rowOnly"):
        oq = q("weight")
        oq.set_usage(rowwise=True, columnwise=cache == "hit")
        oq.internal = False
        old = oq(w)
    mode_name = dict(
        single=None, vector=None, column="column", row="row", colSP="column", rowSP="row"
    )[mode]
    args = env["LinearFwdArgs"](
        inp=x,
        weight=w,
        bias=Tensor((n,), w.dtype) if bias != "absent" else None,
        weight_workspace=old,
        activation_dtype=dtype,
        fp8=fp8,
        debug=False,
        input_quantizer=q("input") if fp8 else None,
        weight_quantizer=q("weight") if fp8 else None,
        grad_output_quantizer=q("gradOutput") if fp8 and active else None,
        grad_input_quantizer=None,
        grad_weight_quantizer=None,
        output_quantizer=q("output") if grad == "quantizedOutput" and fp8 else None,
        fp8_output=grad == "quantizedOutput" and fp8,
        return_input=False,
        fp8_calibration=False,
        save_original_input=save,
        cache_weight=cache in ("hit", "rowOnly", "miss"),
        is_grad_enabled=active,
        weight_requires_grad=dw,
        input_requires_grad=dx,
        bias_requires_grad=bias == "trainable",
        is_first_microbatch=None if cache == "off" else cache == "miss",
        backward_override=dict(high="high_precision", dequant="dequantized").get(recipe),
        tp_size=p,
        tp_group=p,
        parallel_mode=mode_name,
        sequence_parallel=mode.endswith("SP"),
        tensor_parallel=mode not in ("single", "vector"),
        backward_input_needs_gather=dw and mode == "colSP",
        is_fsdp2=cache == "fsdp2",
        fsdp_group=None,
        custom=False,
        cpu_offloading=False,
        skip_fp8_weight_update=None,
        symmetric_ar_type=None,
        fuse_wgrad_accumulation=False,
        ub_name=None,
        ub_overlap_ag_fprop=False,
        ub_overlap_rs_fprop=False,
        ub_overlap_ag_dgrad=False,
        ub_overlap_rs_dgrad=False,
        ub_bulk_dgrad=False,
        ub_bulk_wgrad=False,
        wgrad_store=None,
    )
    x.requires_grad = dx
    w.requires_grad = dw
    if args.bias is not None:
        args.bias.requires_grad = args.bias_requires_grad
    if side == "real":
        check_supported(env, args)
    else:
        for key in ("inp", "weight", "bias", "weight_workspace"):
            v = getattr(args, key)
            if v is not None:
                setattr(args, key, env["to_tensor_spec"](v))
    name = "_linear_forward_impl" if side == "real" else "_linear_forward_fake"
    y, ws, saved, ctx = env[name](args)
    if side == "fake":
        assert y.requires_grad == (active and (dx or dw or args.bias_requires_grad))
    result = [slot(env, y), slot(env, ws)]
    if not active:
        assert saved is None and ctx is None
        return result + [".absent"] * 7
    assert not ctx["fsdp_shapes"] and len(saved) == len(ctx["saved_tensor_aliases"]) == 4
    result += [slot(env, t, a) for t, a in zip(saved, ctx["saved_tensor_aliases"])]
    b = env["LinearBwdArgs"]()
    b.inputmat, b.weight_fp8, b.saved_weight, b.bias = env["_linear_setup_ctx"](
        b, args, (y, ws), ctx, saved
    )
    b.grad_output = Tensor((n,) if mode == "vector" else (g, MID, n), dtype)
    if side == "fake":
        b.grad_output = env["to_tensor_spec"](b.grad_output)
    bfn = "_linear_backward_impl" if side == "real" else "_linear_backward_fake"
    grads = env[bfn](b)
    assert len(grads) == 3
    return result + [slot(env, t) for t in grads]


def compress(rows, axes):
    if rows.count(rows[0]) == len(rows):
        return rows[0]
    axis, vals = axes[0]
    assert len(rows) % len(vals) == 0
    width = len(rows) // len(vals)
    choices = [compress(rows[i : i + width], axes[1:]) for i in range(0, len(rows), width)]
    expr = choices[-1]
    for v, branch in reversed(list(zip(vals, choices))[:-1]):
        if branch != choices[-1]:
            test = f"c.{axis} = .{v}" if isinstance(v, str) else f"c.{axis} = false"
            expr = f"(if {test} then {branch} else {expr})"
    return expr


def emit():
    if not __debug__:
        raise RuntimeError("The extractor requires Python assertions")
    env = make_env()
    env["torch"].device = lambda device: device
    env["torch"].empty = Tensor
    env["Float8CurrentScalingQuantizer"].alloc_tensors = load(
        env, "quantized_tensor.py", ["alloc_tensors"], "Quantizer"
    )["alloc_tensors"]
    load(
        env,
        "module/linear.py",
        ["LinearFwdArgs", "_fake_workspace_valid", "_linear_forward_impl", "_linear_forward_fake"],
    )
    load(env, "module/linear.py", ["_compile_eager_fallback_reason"], "Linear")
    env.update(
        gather_along_first_dim=collect,
        reduce_scatter_along_first_dim=lambda x, p, **kw: collect(x, p, scatter=True, **kw),
        allreduce=lambda x, *a, **kw: (x, None),
        general_gemm=gemm,
        is_value_opaque_quantizer=lambda q: isinstance(q, env["Float8CurrentScalingQuantizer"]),
        sum_bias_grad=lambda g: Tensor((g.shape[-1],), g.dtype),
    )
    cases = list(itertools.product(*AXES.values()))
    print("Linear metadata", len(cases), "configurations")
    chunks = ["import Metadata\n\nnamespace LinearMeta"]
    for axis, vals in AXES.items():
        if isinstance(vals[0], str):
            chunks.append(
                "inductive "
                + axis.title()
                + " where\n  | "
                + " | ".join(vals)
                + "\n  deriving DecidableEq"
            )
    chunks.append(
        "structure Config where\n"
        + "\n".join(
            f"  {k} : " + (k.title() if isinstance(v[0], str) else "Bool") for k, v in AXES.items()
        )
    )

    for side in ("real", "fake"):
        data = []
        for cfg in cases:
            try:
                data.append(tuple(map(sys.intern, run(env, side, cfg))))
            except Exception:
                print("failed", side, cfg)
                raise
        for field, column in zip(FIELDS, zip(*data, strict=True), strict=True):
            expr = compress(column, list(AXES.items()))
            c = "c" if "c." in expr else "_c"
            d = "d" if "d." in expr else "_d"
            expr = expr.replace(" (if ", "\n    (if ").replace(" then .", " then\n      .")
            chunks.append(
                f"def {side}_{field} ({c} : Config) ({d} : Dims) : Slot :=\n  {expr.strip()}"
            )
        args = ",\n   ".join(f"{side}_{f} c d" for f in FIELDS)
        chunks.append(f"def {side} (c : Config) (d : Dims) : Result :=\n  ⟨{args}⟩")
        if side == "real":
            reference = data
        else:
            mismatches = 0
            for cfg, real, fake in zip(cases, reference, data, strict=True):
                if real != fake:
                    if not mismatches:
                        print("First metadata mismatch", dict(zip(AXES, cfg)))
                        for field, a, b in zip(FIELDS, real, fake, strict=True):
                            if a != b:
                                print(field, "real", a, "fake", b)
                    mismatches += 1
            print("Metadata mismatches", mismatches)

    chunks.append("end LinearMeta")
    Path("ExtractedMeta.lean").write_text("\n\n".join(chunks) + "\n")


if __name__ == "__main__":
    emit()

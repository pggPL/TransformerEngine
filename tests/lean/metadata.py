# Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# See LICENSE for license information.

"""Run Linear fake and real separately with symbolic shapes, then emit Lean terms."""

import contextlib
import itertools
import math
import re
import sys
from pathlib import Path
from types import SimpleNamespace as NS

import blocks
from abstract import B, F, Tensor, discard, load, make_env
from symbolic import Flag, explore, render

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
BLOCKS = dict(
    recipe=blocks.RECIPES,
    grad=("disabled", "neither", "dx", "dw", "both"),
    cache=CACHE,
    mode=MODE[:-1],
    override=("normal", "dequant", "high"),
    save=(False, True),
    bias=("absent", "trainable"),
    x32=(False, True),
    w32=(False, True),
)
OUTPUTS = dict(
    recipe=blocks.BLOCK_FP8 + ("mx8", "nv4", "nvSingle", "nvInputSingle", "nvStochastic"),
    grad=("quantizedOutput",),
    cache=CACHE,
    mode=MODE[:-1],
    activation=(B, "fp16", F),
    x32=(False, True),
    w32=(False, True),
)
OVERLAP = dict(
    recipe=("plain", "current", "mx8"),
    overlap=(
        "agF",
        "rsD",
        "agFrsD",
        "bulkD",
        "bulkW",
        "bulkDW",
        "agFbulkD",
        "agFbulkW",
        "agFbulkDW",
        "rsF",
        "agD",
        "rsFagD",
    ),
    grad=GRAD,
    cache=("off", "miss", "hit"),
    save=(False, True),
    bias=("absent", "trainable"),
    nonTN=(False, True),
    fp8_rs=(False, True),
)
MP = dict(
    OVERLAP,
    recipe=("plain", "current", "mx8", "nv4"),
    overlap=("agF", "rsD", "agFrsD", "rsF", "agD", "rsFagD"),
    mp=(True,),
    fp8_rs=(False,),
    retained=(False, True),
)
REPLAY = dict(
    recipe=RECIPE + blocks.RECIPES,
    cache=("off", "miss", "cold", "hit", "rowOnly"),
    grad=("dx", "dw", "both"),
    mode=MODE[:-1],
    save=(False, True),
    nonTN=(False, True),
    reentrant=(False, True),
)
REPLAY_UB = dict(
    OVERLAP,
    grad=("dx", "dw", "both"),
    cache=("off", "miss", "cold", "hit"),
    reentrant=(False, True),
)
REPLAY_MP = dict(
    MP, grad=("dx", "dw", "both"), cache=("off", "miss", "cold", "hit"), reentrant=(False, True)
)


class Precision:
    """Keep the incoming dtype symbolic until Python tests it, e.g. for an alias."""

    def __init__(self, flag, activation):
        self.flag = flag
        self.activation = activation

    def __eq__(self, other):
        if self is other:
            return True
        return (F if self.flag else self.activation) == other


def precision(flag, activation):
    if activation != F and isinstance(flag, Flag):
        return Precision(flag, activation)
    return F if activation == F or flag else activation


def dtype_code(dtype):
    if isinstance(dtype, Precision):
        return f"(if c.{dtype.flag.key} then .fp32 else .{dtype.activation})"
    return "." + dtype


def resolve_dtype(slot, bits):
    def choose(match):
        return match[2] if bits[match[1]] else match[3]

    result = re.sub(r"\(if c\.(\w+) then (\.\w+) else (\.\w+)\)", choose, slot)
    assert "c." not in result, result
    return result


class Dim(str):
    def __rmul__(self, value):
        assert value == 1
        return self

    def __add__(self, other):
        return Dim(f"({self} + {other})")

    def __sub__(self, other):
        return Dim(f"({self} - {other})")

    def __mod__(self, other):
        assert other in (2, 128)  # FP4 packing and MXFP8 Userbuffers alignment.
        return 0

    def __mul__(self, other):
        return Dim(f"({self} * {other})")

    def __floordiv__(self, other):
        return Dim(f"({self} / {other})")


MID = Dim("d.mid.prod")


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
    ub = kw.get("ub")
    if ub and ub.with_cublasmp() and not kw.get("bulk_overlap"):
        result, _ = collect(result, ub.group, scatter=kw["ub_type"] == "RS")
    if kw.get("out") is not None:
        assert kw["out"].shape == result.shape
        result = kw["out"]
    if quantization_params is not None:
        result = quantization_params(result)
    return result, db, None, kw.get("extra_output")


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
            return f".plain (dense {shape}) {dtype_code(t.dtype)} d.device"
        quantizer = t.quantizer
    elif isinstance(t, env["QuantizedTensorStorage"]):
        quantizer = t._quantizer
        parts = {k: v for k, _ in t._INNER_TENSORS if (v := getattr(t, k)) is not None}
    else:
        return f".plain (dense {shape}) {dtype_code(t.dtype)} d.device"
    assert all(v.device == t.device for v in parts.values())
    inner = ", ".join(
        f"⟨.{name[1:]}, dense {shape_code(v.shape)}, .{v.dtype}, d.device⟩"
        for name, v in parts.items()
    )
    return (
        f".quantized {shape} {dtype_code(t.dtype)} d.device"
        f" .{quantizer.kind} .{quantizer.role} [{inner}]"
    )


def guard_reasons(env, args):
    module = NS(
        _get_weight_and_bias_tensors=lambda: (args.weight, args.bias),
        fsdp_group=args.fsdp_group,
        wgrad_store=env["WeightGradStore"](False),
        fuse_wgrad_accumulation=args.fuse_wgrad_accumulation,
        return_input=args.return_input,
        ub_overlap_rs_dgrad=args.ub_overlap_rs_dgrad,
        ub_bulk_wgrad=args.ub_bulk_wgrad,
    )
    reason = env["_compile_eager_fallback_reason"](
        module,
        args.inp,
        args.skip_fp8_weight_update,
        args.fp8_output,
        args.grad_input_quantizer is not None,
        args.is_grad_enabled,
        args.debug,
    )
    return reason, args.compile_unsupported_reason()


def run(
    env,
    side,
    *,
    activation=B,
    recipe,
    grad,
    cache,
    mode="single",
    save=False,
    bias="trainable",
    nonTN=True,
    x32=False,
    w32=False,
    override=None,
    overlap="",
    mp=False,
    fp8_rs=False,
    retained=False,
    workspace=None,
    first_pass=False,
    quantized_dx=None,
):
    env["nonTN"] = nonTN
    dtype = activation
    ag_f, rs_f = overlap.startswith("agF"), overlap.startswith("rsF")
    ag_d, rs_d = overlap.endswith("agD"), overlap.endswith("rsD")
    bulk_d, bulk_w = "bulkD" in overlap, overlap.endswith("W")
    if overlap:
        mode = "rowSP" if rs_f or ag_d else "colSP"
    fp8 = recipe != "plain"
    if quantized_dx is None:
        quantized_dx = rs_d and fp8_rs
    env["FP8GlobalStateManager"].is_fp8_enabled = lambda: fp8
    active = grad not in ("disabled", "quantizedOutput")
    dx, dw = grad in ("dx", "both"), grad in ("dw", "both")

    def q(role):
        return blocks.quantizer(env, recipe, role)

    k, n, s, g = map(Dim, ("d.k", "d.n", "d.s", "d.g"))
    x = Tensor((k,) if mode == "vector" else (s, MID, k), precision(x32, dtype))
    w = Tensor((n, k), precision(w32, dtype))
    p = TP("d.p") if mode not in ("single", "vector") else 1
    if overlap:
        buffers = dict(
            fprop=ag_f or (rs_f and grad == "quantizedOutput"),
            dgrad=ag_d or bulk_d or quantized_dx,
            wgrad=ag_d and recipe == "mx8",
        )
        install_overlap(env, p, dtype, mp, retained, buffers)
    if fp8 and cache == "primary":
        w = q("weight")(w)
    cache_weight = cache in ("hit", "rowOnly", "miss", "cold")
    old = None if cache == "miss" else workspace
    if old is None and fp8 and cache in ("hit", "rowOnly"):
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
        grad_input_quantizer=q("gradInput") if fp8 and active and quantized_dx else None,
        grad_weight_quantizer=None,
        output_quantizer=q("output") if grad == "quantizedOutput" and fp8 else None,
        fp8_output=grad == "quantizedOutput" and fp8,
        return_input=False,
        fp8_calibration=False,
        save_original_input=save,
        cache_weight=cache_weight,
        cache_for_recompute=env["_cache_for_recompute"](cache_weight, active),
        is_grad_enabled=active,
        weight_requires_grad=dw,
        input_requires_grad=dx,
        bias_requires_grad=bias == "trainable",
        is_first_microbatch=None if cache == "off" else cache == "miss",
        backward_override=dict(high="high_precision", dequant="dequantized").get(
            override or recipe
        ),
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
        ub_name="fc1" if overlap else None,
        ub_overlap_ag_fprop=ag_f,
        ub_overlap_rs_fprop=rs_f,
        ub_overlap_ag_dgrad=ag_d,
        ub_overlap_rs_dgrad=rs_d,
        ub_bulk_dgrad=bulk_d,
        ub_bulk_wgrad=bulk_w,
        wgrad_store=None,
    )
    x.requires_grad = dx
    w.requires_grad = dw
    if args.bias is not None:
        args.bias.requires_grad = args.bias_requires_grad
    if side == "guards":
        return guard_reasons(env, args)
    if side == "real":
        reasons = guard_reasons(env, args)
        assert reasons == (None, None), reasons
        # A compiled kernel may run after the FP8 context has exited.
        env["FP8GlobalStateManager"].is_fp8_enabled = lambda: False
    else:
        for key in ("inp", "weight", "bias", "weight_workspace"):
            v = getattr(args, key)
            if v is not None and not isinstance(v, env["TensorSpec"]):
                setattr(args, key, env["to_tensor_spec"](v))
    name = "_linear_forward_impl" if side == "real" else "_linear_forward_fake"
    y, ws, saved, ctx = env[name](args)
    if side == "fake":
        assert y.requires_grad == (active and (dx or dw or args.bias_requires_grad))
    result = [slot(env, y), slot(env, ws)]
    if not active:
        assert saved is None and ctx is None
        return result + [".absent"] * 7, ws if ws is not None else old
    assert not ctx["fsdp_shapes"] and len(saved) == len(ctx["saved_tensor_aliases"]) == 4
    result += [slot(env, t, a) for t, a in zip(saved, ctx["saved_tensor_aliases"])]
    if first_pass:
        return result + [".absent"] * 3, ws if ws is not None else old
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
    return result + [slot(env, t) for t in grads], ws


def install_overlap(env, group, dtype, mp, retained, buffers):
    def get_ub(name, fp8):
        is_fp8 = fp8 and buffers[name.split("_")[-1]]

        def copy_into_buffer(t, local_chunk):
            assert local_chunk and t.dtype == ("u8" if is_fp8 else dtype)

        return NS(
            group=group,
            with_cublasmp=lambda: mp,
            is_fp8_ubuf=lambda: is_fp8,
            copy_into_buffer=copy_into_buffer,
            get_buffer=lambda shape, local_chunk=False: Tensor(
                tuple(shape), "u8" if is_fp8 else dtype
            ),
            get_communication_stream=lambda: (None, None),
        )

    env.update(
        get_ub=get_ub,
        using_cublasmp_backend=lambda: mp,
        _cublasmp_keeps_gathered_input=lambda: retained,
    )


def observe(env, side, cfg, replay=False):
    if not replay:
        return run(env, side, **cfg)[0]
    region = env["activation_recompute_forward"]
    cfg = cfg.copy()
    reentrant = cfg.pop("reentrant")
    with region(True, False):
        first, ws = run(
            env, side, first_pass=True, **dict(cfg, grad="disabled" if reentrant else cfg["grad"])
        )
    with region(True, True):
        again, _ = run(env, side, **dict(cfg, workspace=ws))
    assert not region._is_first_fp8_module
    assert first[0] == again[0]
    if cfg["cache"] != "miss":
        assert again[1] == ".absent"
    return first + again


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


def setup_common():
    if not __debug__:
        raise RuntimeError("The extractor requires Python assertions")
    env = make_env()
    env["torch"].device = lambda device: device
    env["torch"].empty = lambda shape, **kw: Tensor(tuple(shape), **kw)
    env["torch"].cuda = NS(stream=contextlib.nullcontext)
    env["torch"].distributed = NS(get_world_size=lambda p: p, all_gather_into_tensor=discard)
    env["tex"].CommOverlapType = NS(AG="AG", RS="RS")
    env["tex"].bulk_overlap_ag_with_external_gemm = discard
    env.update(
        warnings=NS(warn=discard),
        AbstractContextManager=contextlib.AbstractContextManager,
        ContextDecorator=contextlib.ContextDecorator,
        FP8GlobalStateManager=NS(quantization_state=NS(is_first_fp8_module=True)),
        _IN_ACTIVATION_RECOMPUTE_REGION=False,
        _ACTIVATION_RECOMPUTE_PHASE=False,
    )
    load(
        env,
        "distributed.py",
        [
            "activation_recompute_forward",
            "is_fp8_activation_recompute_enabled",
            "in_fp8_activation_recompute_phase",
        ],
    )
    env["Float8CurrentScalingQuantizer"].alloc_tensors = load(
        env, "quantized_tensor.py", ["alloc_tensors"], "Quantizer"
    )["alloc_tensors"]
    load(
        env,
        "module/linear.py",
        ["LinearFwdArgs", "_fake_workspace_valid", "_linear_forward_impl", "_linear_forward_fake"],
    )
    load(env, "module/linear.py", ["_compile_eager_fallback_reason"], "Linear")
    load(
        env,
        "module/base.py",
        ["fill_userbuffers_buffer_for_all_gather", "get_cublasmp_all_gather_output"],
    )
    blocks.install(env)
    return env


def setup():
    env = setup_common()
    env.update(
        gather_along_first_dim=collect,
        reduce_scatter_along_first_dim=lambda x, p, **kw: collect(x, p, scatter=True, **kw),
        allreduce=lambda x, *a, **kw: (x, None),
        general_gemm=gemm,
        sum_bias_grad=lambda g: Tensor((g.shape[-1],), g.dtype),
    )
    return env


def profile(env, name, axes, replay=False):
    flags = [k for k, v in axes.items() if v == (False, True)]
    fixed = {k: v for k, v in axes.items() if k not in flags}
    cases = list(itertools.product(*fixed.values()))
    print("Linear metadata", name, math.prod(map(len, axes.values())), "configurations", flush=True)
    chunks = ["namespace " + name]
    for axis, vals in axes.items():
        if len(vals) > 1 and isinstance(vals[0], str):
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
            f"  {k} : " + (k.title() if isinstance(v[0], str) else "Bool")
            for k, v in axes.items()
            if len(v) > 1
        )
    )

    fields = (*("first_" + f for f in FIELDS), *FIELDS) if replay else FIELDS
    values = {}

    def intern(value):
        if not value.startswith(".quantized"):
            return value
        if value not in values:
            ref = f"buffer{len(values)}"
            param = " (c : Config)" if "c." in value else ""
            chunks.append(f"def {ref}{param} (d : Dims) : Slot := {value}")
            values[value] = ref + (" c d" if param else " d")
        return values[value]

    for side in ("real", "fake"):
        data = []
        paths = 0
        for cfg in cases:
            try:
                args = dict(zip(fixed, cfg, strict=True))

                def trace(bits):
                    return map(sys.intern, observe(env, side, {**args, **bits}, replay))

                row, count = explore(flags, trace, resolve_dtype)
                paths += count
                data.append(row)
            except Exception:
                print("failed", side, cfg)
                raise
        print(side, paths, "paths")
        for field, column in zip(fields, zip(*data, strict=True), strict=True):
            expr = compress([render(v, intern) for v in column], list(fixed.items()))
            c = "c" if "c." in expr or " c d" in expr else "_c"
            d = "d" if "d." in expr or "buffer" in expr else "_d"
            expr = expr.replace(" (if ", "\n    (if ").replace(" then .", " then\n      .")
            chunks.append(
                f"def {side}_{field} ({c} : Config) ({d} : Dims) : Slot :=\n  {expr.strip()}"
            )
        for prefix in ("first_", "") if replay else ("",):
            args = ",\n   ".join(f"{side}_{prefix}{f} c d" for f in FIELDS)
            chunks.append(f"def {prefix}{side} (c : Config) (d : Dims) : Result :=\n  ⟨{args}⟩")
        if side == "real":
            reference = data
        else:
            mismatches = 0
            for cfg, real, fake in zip(cases, reference, data, strict=True):
                if real != fake:
                    if not mismatches:
                        print("First metadata mismatch", dict(zip(fixed, cfg)))
                        for field, a, b in zip(fields, real, fake, strict=True):
                            if a != b:
                                print(field, "real", a, "fake", b)
                    mismatches += 1
            print("Metadata mismatches", mismatches)

            assert mismatches == 0, name
    chunks.append("end " + name)
    return chunks


def guard_checks(env):
    class DelayedScaling:
        pass

    def rejected(compiling):
        state = dict(
            DelayedScaling=DelayedScaling,
            Float8CurrentScaling=type(None),
            torch=NS(compiler=NS(is_compiling=lambda: compiling)),
            check_fp8_support=lambda: (True, ""),
        )
        load(state, "quantization.py", ["check_recipe_support"])
        try:
            state["check_recipe_support"](DelayedScaling())
        except RuntimeError as err:
            assert "DelayedScaling" in str(err)
            return "true"
        return "false"

    def blocked(mp):
        reasons = run(
            env,
            "guards",
            recipe="current",
            grad="both",
            cache="off",
            overlap="rsD",
            mp=mp,
            quantized_dx=True,
        )
        assert reasons[0] == reasons[1]
        if reasons[0] is not None:
            assert "fp8_grad" in reasons[0]
            return "true"
        return "false"

    return [
        (
            f"def delayedRejected (compiling : Bool) := if compiling then {rejected(True)} else"
            f" {rejected(False)}"
        ),
        f"def quantizedRsRejected (mp : Bool) := if mp then {blocked(True)} else {blocked(False)}",
    ]


def emit():
    env = setup()
    chunks = ["import Metadata\n\nnamespace LinearMeta"]
    chunks.extend(guard_checks(env))
    for name, axes in (
        ("Core", AXES),
        ("Blocks", BLOCKS),
        ("Outputs", OUTPUTS),
        ("Overlap", OVERLAP),
        ("CublasMp", MP),
        ("Replay", REPLAY),
        ("ReplayUB", REPLAY_UB),
        ("ReplayMp", REPLAY_MP),
    ):
        chunks.extend(profile(env, name, axes, name.startswith("Replay")))
    chunks.append("end LinearMeta")
    Path("ExtractedMeta.lean").write_text("\n\n".join(chunks) + "\n")


if __name__ == "__main__":
    emit()

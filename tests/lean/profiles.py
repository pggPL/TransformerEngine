# Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# See LICENSE for license information.

"""Extract Linear values for recipe, parallel, sharding and replay profiles."""

import itertools
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace as NS

import blocks
import collectives as comm
import metadata
import public_linear
import values
from abstract import B, Tensor, load
from collectives import K, L, M, N, P
from values import Value, option

RECIPES = ("plain", "delayed", "current", *blocks.RECIPES)
MODES = ("single", "column", "row", "colSP", "rowSP")


def install_custom(env):
    class Identity(Tensor):
        def __init__(self, hp_data, fake_dtype, quantizer):
            super().__init__(hp_data.shape, fake_dtype)
            self.hp_data = hp_data
            self._quantizer = quantizer

        def update_usage(self, **kw):
            pass

        def dequantize(self, dtype=B):
            return self.hp_data.to(dtype)

    class Hybrid(Tensor):
        def __init__(self, rowwise_storage, columnwise_storage, quantizer, fake_dtype):
            super().__init__((rowwise_storage or columnwise_storage).shape, fake_dtype)
            self._rowwise_storage = rowwise_storage
            self._columnwise_storage = columnwise_storage
            self._quantizer = quantizer

    storage = "HybridQuantizedTensorStorage"
    for name in ("update_usage", "rowwise_sub_storage", "columnwise_sub_storage", "dequantize"):
        fn = load(env, "tensor/storage/hybrid_tensor_storage.py", [name], storage)[name]
        setattr(Hybrid, name, fn)
    env.update(IdentityTensorStorage=Identity, HybridQuantizedTensorStorage=Hybrid)
    env["QuantizedTensor"] = env["QuantizedTensorStorage"] = (
        *env["QuantizedTensorStorage"],
        Identity,
        Hybrid,
    )
    common = load(env, "quantized_tensor.py", ["__call__", "quantize", "set_usage"], "Quantizer")
    for kind, name, helper in (
        ("identity", "IdentityQuantizer", "_maybe_cast"),
        ("hybrid", "HybridQuantizer", "_columnwise_src_from_rowwise"),
    ):
        methods = load(env, f"tensor/{kind}_tensor.py", [helper, "quantize_impl"], name)
        env[name] = type(name, (), dict(common, **methods, internal=True, dtype=None))


def setup():
    env = values.setup()
    comm.install(env)
    current = env["Float8CurrentScalingQuantizer"]
    methods = load(
        env,
        "quantized_tensor.py",
        ["__call__", "quantize", "set_usage", "is_requantization_safe"],
        "Quantizer",
    )
    methods.update(
        load(
            env,
            "tensor/float8_tensor.py",
            ["quantize_impl", "supports_only_rowwise_all_gather"],
            "Float8Quantizer",
        )
    )
    delayed = type(
        "Float8Quantizer",
        (),
        dict(methods, internal=True, rowwise_usage=True, columnwise_usage=False, copy=current.copy),
    )
    env["Float8Quantizer"] = delayed
    env["_NATIVE_GEMM_INPUT_STORAGES"] = env["QuantizedTensorStorage"]
    env["_NATIVE_GEMM_OUTPUT_QUANTIZERS"] = (current, delayed, blocks.BlockQuantizer)
    install_custom(env)

    cached = {
        cls: type("Cached" + cls.__name__, (comm.Cached, cls), {})
        for cls in (env["Float8TensorStorage"], *(env[name] for _, name in blocks.TYPES.values()))
    }

    def quantize(x, q, out=None, noop=None):
        assert noop is None
        cls = getattr(q, "storage", env["Float8TensorStorage"])
        if not q.internal:
            cls = cached[cls]
        result = cls(x, q) if out is None else out
        result._row_scaled_nvfp4 = getattr(q, "row_scaled_nvfp4", False)
        result.term = f"(q.{q.role} {x.term})"
        result.column = f"(q.{q.role}Col {x.term})"
        return comm.tag(result)

    def dequantize(x, dtype=B):
        assert dtype == B
        column = isinstance(x, env["MXFP4TensorStorage"]) and x._rowwise_data is None
        return comm.operand(x, column)

    for name, storage in blocks.TYPES.values():
        env[name].quantize_impl = lambda q, x: quantize(x, q)
        env[storage].dequantize = dequantize
        env[storage].detach = lambda x: x
    env["Float8TensorStorage"].dequantize = dequantize
    env["tex"].quantize = quantize
    env["tex"].bgrad_quantize = lambda g, q: (
        Value((N,), f"(t.reduce {g.term})"),
        quantize(g, q),
    )
    return env


def run(
    env,
    recipe,
    mode,
    *,
    overlap="",
    mp=False,
    retained=False,
    bias="use",
    extra=False,
    override="normal",
    fsdp="off",
    compiling=False,
    replay="off",
    save=False,
    output=False,
    grad=False,
    fuse=False,
    delay=False,
    first=False,
):
    fp8 = recipe != "plain"
    c = NS(
        recipe=recipe,
        fp8=fp8,
        parallel=dict(single=None, colSP="column", rowSP="row").get(mode, mode),
        group=1 if mode == "single" else P,
        sequence=mode.endswith("SP"),
        overlap=overlap,
        mp=mp,
        retained=retained,
        fsdp_group=object() if fsdp.startswith("manual") else None,
        fsdp2=fsdp == "fsdp2",
        fp8_output=output,
        fp8_grad=grad,
        extra=extra,
        returnB=bias == "returnB",
        delay=delay,
        fuse=fuse,
        override=override != "normal",
        dequant=override == "dequant",
        save=save,
        known=fsdp != "manual" and recipe not in ("identity", "hybrid"),
        first=first,
        compiling=compiling,
    )
    comm.buffers(env, c)
    x = Value((L if mode == "colSP" else M, K), "a.x")
    w = Value((N, K), "a.w")
    b = Value((N,), "a.b") if bias != "absent" else None
    for v in (x, w, b):
        if v is not None:
            v.data = v
            v.requires_grad = True
    w.main_grad = Value(w.shape, "a.old")

    def quantizer(role):
        if not fp8:
            return None
        if recipe == "identity":
            return env["IdentityQuantizer"]()
        if recipe == "hybrid":
            q = env["HybridQuantizer"]()
            q.columnwise_source = "original"
            q.rowwise_quantizer = blocks.quantizer(
                env, "current" if role == "grad" else "mx8", role
            )
            q.columnwise_quantizer = blocks.quantizer(
                env, "current" if role == "weight" else "mx4", role
            )
            q.rowwise_quantizer.set_usage(rowwise=True, columnwise=False)
            q.columnwise_quantizer.set_usage(rowwise=False, columnwise=True)
            return q
        if recipe == "delayed":
            q = env["Float8Quantizer"]()
            q.role = role
            return q
        return blocks.quantizer(env, recipe, role)

    layer = public_linear.module(env, c, w, b, quantizer, None)
    region = env["activation_recompute_forward"]
    if replay != "off":
        with region(True, False):
            first, fb, fx, _ = public_linear.forward(env, c, layer, x, replay == "nonReentrant")
            original = (first.term, option(fb), option(fx))
    with region(True, True) if replay != "off" else nullcontext():
        y, rb, rx, ctx = public_linear.forward(env, c, layer, x, not output)
    if replay != "off":
        assert (y.term, option(rb), option(rx)) == original
    assert rx is (x if extra else None) and rb is (b if c.returnB else None)
    cache = layer._fp8_workspaces.get("weight")
    result = dict(y=y.term, cache=option(cache))
    if replay != "off":
        result["initial"] = original[0]
    if output:
        return result
    g = Value((L if mode == "rowSP" else M, N), "a.g")
    r = Value(x.shape, "a.r") if rx is not None else None
    dw, dx, db, _ = env["_Linear"].backward(ctx, g, None, r)
    if delay:
        assert dw is None and w.main_grad.term == "a.old"
        layer.backward_dw()
        assert layer.wgrad_store.context.empty()
        dw = w.grad
        if b is not None and b.grad is not None:
            assert db is None
            db = b.grad
    if rb is not None:
        assert db is None
        db = Value((N,), "a.h")
    elif hasattr(y, "external_bias"):
        assert db is None and y.external_bias is b
        db = g.sum((0,))
    if fuse:
        assert dw is None and w.grad is None
        return dict(result, dx=dx.term, main=w.main_grad.term, bias=option(db))
    assert w.main_grad.term == "a.old"
    if fsdp == "manualCached" and fp8:
        again, _, _, second = public_linear.forward(env, c, layer, x, True)
        dw2, dx2, db2, _ = env["_Linear"].backward(second, g, None, r)
        assert layer._fp8_workspaces["weight"] is cache
        assert (again.term, dx2.term, dw2.term, option(db2)) == (
            y.term,
            dx.term,
            dw.term,
            option(db) if not hasattr(y, "external_bias") else "none",
        )
    return dict(result, dx=dx.term, dw=dw.term, bias=option(db))


def scenarios():
    for recipe, mode, bias, extra in itertools.product(
        ("identity", "hybrid"), MODES[:3], ("use", "absent", "returnB"), (False, True)
    ):
        yield dict(recipe=recipe, mode=mode, bias=bias, extra=extra)
    for recipe, mode in itertools.product(RECIPES, MODES):
        yield dict(recipe=recipe, mode=mode, fsdp="manualCached")
        overrides = ("normal",) if recipe in ("plain", "delayed") else ("normal", "dequant", "high")
        for override, bias, extra, fsdp in itertools.product(
            overrides, ("absent", "use", "returnB"), (False, True), ("off", "fsdp2", "manual")
        ):
            yield dict(
                recipe=recipe, mode=mode, override=override, bias=bias, extra=extra, fsdp=fsdp
            )
        for replay, fsdp, compiling, save, bias, extra in itertools.product(
            ("reentrant", "nonReentrant"),
            ("off", "fsdp2"),
            (False, True),
            (False, True),
            ("use", "returnB"),
            (False, True),
        ):
            if recipe == "delayed" and (compiling or save):
                continue
            yield dict(
                recipe=recipe,
                mode=mode,
                replay=replay,
                fsdp=fsdp,
                compiling=compiling,
                save=save,
                bias=bias,
                extra=extra,
            )
        for delay, fsdp in itertools.product((False, True), ("off", "fsdp2")):
            if delay:
                yield dict(recipe=recipe, mode=mode, delay=True, fsdp=fsdp)
            if recipe.startswith("nvRow") or (recipe == "mx4" and mode.endswith("SP")):
                continue
            for first, override in itertools.product((False, True), overrides):
                yield dict(
                    recipe=recipe,
                    mode=mode,
                    delay=delay,
                    fsdp=fsdp,
                    fuse=True,
                    first=first,
                    override=override,
                )
    for mp, profile in ((False, metadata.OVERLAP), (True, metadata.MP)):
        for recipe, overlap, retained, replay, fsdp in itertools.product(
            (*profile["recipe"], "delayed"),
            profile["overlap"],
            (False, True) if mp else (False,),
            ("off", "reentrant", "nonReentrant"),
            ("off", "fsdp2"),
        ):
            mode = "rowSP" if overlap.startswith("rsF") or overlap.endswith("agD") else "colSP"
            case = dict(
                recipe=recipe,
                mode=mode,
                overlap=overlap,
                mp=mp,
                retained=retained,
                replay=replay,
                fsdp=fsdp,
                compiling=recipe != "delayed",
            )
            yield case
            yield dict(case, fuse=True, first=True)
            yield dict(case, fuse=True, first=False)
    for recipe in ("current", "delayed", *metadata.OUTPUTS["recipe"]):
        yield dict(recipe=recipe, mode="single", output=True)
        yield dict(recipe=recipe, mode="single", grad=True)


def trace():
    env = setup()
    for case in scenarios():
        try:
            yield case, run(env, **case)
        except Exception:
            print("Failed configuration", case, flush=True)
            raise


def index(case, values):
    mode = case["mode"]
    quant = case["recipe"] not in ("plain", "identity")
    precision = case.get("override", "normal") if quant else "plain"
    bias = case.get("bias", "use")
    col_fallback = case["recipe"] == "mx4" and mode == "colSP"
    row_fallback = case["recipe"] == "mx4" and mode == "rowSP"
    if col_fallback:
        yield "recastY", (bias == "use",), values["y"]
    elif case.get("output"):
        yield "output", (), values["y"]
    else:
        yield "y", (mode, quant, bias == "use"), values["y"]
    if "initial" in values:
        if col_fallback:
            yield "recastFirst", (bias == "use",), values["initial"]
        else:
            yield "initial", (mode, quant, bias == "use"), values["initial"]
    enabled = (
        quant and case.get("fsdp", "off") in ("off", "manualCached") and case["recipe"] != "hybrid"
    )
    yield "cache", (enabled,), values["cache"]
    if "dx" in values:
        if row_fallback and precision == "normal":
            yield "recastDX", (case.get("extra", False),), values["dx"]
        elif case.get("grad"):
            yield "quantDX", (), values["dx"]
        else:
            yield "dx", (mode, precision, case.get("extra", False)), values["dx"]
        if "main" in values:
            yield "mainGrad", (mode, precision, case["first"]), values["main"]
        elif col_fallback and precision == "normal":
            yield "recastColDW", (), values["dw"]
        elif row_fallback and precision == "normal":
            yield "recastRowDW", (), values["dw"]
        else:
            yield "dw", (mode, precision), values["dw"]
        separate = mode in ("row", "rowSP") or (
            case["recipe"] in (*blocks.BLOCK_FP8, "hybrid", "identity")
            and case.get("override", "normal") == "normal"
        )
        route = dict(absent="absent", returnB="returned", use="separate" if separate else "fused")
        yield "bias", (route[bias],), values["bias"]


def emit():
    if not __debug__:
        raise RuntimeError("The extractor requires Python assertions")
    tables = {}
    count = 0
    for case, values in trace():
        count += 1
        for field, key, value in index(case, values):
            old = tables.setdefault(field, {}).setdefault(key, value)
            if value != old:
                raise ValueError(f"{case} disagrees on {field} {key}: {value} vs {old}")
    lines = [
        "import Parallel",
        "namespace ParallelLinear",
        "open Joint TELinear",
        "variable {l m n k : ℕ} (net : Network l m n k) (t : Tex n k) (q : Quant n k)",
    ]
    fields = dict(
        y=("Bool → Bool → ", "Mat (yRows d l m) n"),
        initial=("Bool → Bool → ", "Mat (yRows d l m) n"),
        dx=("Precision → Bool → ", "Mat (xRows d l m) k"),
        dw=("Precision → ", "Mat n k"),
        mainGrad=("Precision → Bool → ", "Mat n k"),
        bias=("Bias → ", "Option (Vec n)"),
    )
    for name, (params, result) in fields.items():
        head = "(d : Mode) : " if name == "bias" else ": (d : Mode) → "
        lines.append(f"def {name} {head}{params}Data d l m n k → {result}")
        for key, value in tables[name].items():
            args = [str(x).lower() if isinstance(x, bool) else "." + x for x in key]
            binder = "a" if "a." in value else "_"
            lines.append(f"  | {', '.join(args)}, {binder} => {value}")
    lines.extend(
        [
            "def cache (d : Mode) : Bool → Data d l m n k → Option (Mat n k)",
            "  | true, a => " + tables["cache"][True,],
            "  | false, _ => " + tables["cache"][False,],
        ]
    )
    for name, mode, result in (
        ("output", "single", "Mat m n"),
        ("quantDX", "single", "Mat m k"),
        ("recastY", "colSP", "Mat m n"),
        ("recastFirst", "colSP", "Mat m n"),
        ("recastDX", "rowSP", "Mat m k"),
        ("recastColDW", "colSP", "Mat n k"),
        ("recastRowDW", "rowSP", "Mat n k"),
    ):
        data = f"Data .{mode} l m n k"
        if () in tables[name]:
            lines.append(f"def {name} (a : {data}) : {result} := {tables[name][()]}")
        else:
            lines.append(f"def {name} : Bool → {data} → {result}")
            for (key,), value in tables[name].items():
                lines.append(f"  | {str(key).lower()}, a => {value}")
    lines.append("end ParallelLinear")
    Path("ExtractedParallel.lean").write_text("\n".join(lines) + "\n")
    print("Public Linear", count, "runs,", sum(map(len, tables.values())), "distinct keys")


if __name__ == "__main__":
    emit()

# Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# See LICENSE for license information.

"""Extract Linear values for recipe, parallel, sharding and replay profiles."""

import functools
import itertools
import math
import os
from contextlib import nullcontext
from multiprocessing import Pool
from pathlib import Path
from types import SimpleNamespace as NS

import blocks
import collectives as comm
import public_linear
import values
from abstract import B, F, Tensor, load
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
        methods = load(
            env,
            f"tensor/{kind}_tensor.py",
            [helper, "quantize_impl", "is_requantization_safe"],
            name,
        )
        methods.update(
            load(env, "quantized_tensor.py", ["supports_only_rowwise_all_gather"], "Quantizer")
        )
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


class AutocastWeight(Value):
    def __init__(self):
        super().__init__((N, K), "uncastWeight")
        self.dtype = F

    def to(self, dtype):
        assert dtype == B
        return Value(self.shape, "a.w")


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
    inference=False,
    output=False,
    grad=False,
    fuse=False,
    delay=False,
    first=False,
    known=True,
    present=False,
    overwrite=False,
    need_dx=True,
    need_dw=True,
    train_bias=True,
    autocast=False,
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
        known=known,
        first=first,
        compiling=compiling,
    )
    comm.buffers(env, c)
    x = Value((L if mode == "colSP" else M, K), "a.x")
    w = AutocastWeight() if autocast else Value((N, K), "a.w")
    b = Value((N,), "a.b") if bias != "absent" else None
    for v in (x, w, b):
        if v is not None:
            v.data = v
    x.requires_grad = need_dx
    w.requires_grad = need_dw
    w.overwrite_main_grad = overwrite
    if b is not None:
        b.requires_grad = train_bias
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

    workspace = None
    if present:
        qw = quantizer("weight")
        qw.internal = False
        qw.set_usage(rowwise=True, columnwise=True)
        workspace = env["tex"].quantize(w, qw)
    layer = public_linear.module(env, c, w, b, quantizer, workspace)
    region = env["activation_recompute_forward"]
    if replay != "off":
        with region(True, False):
            initial, fb, fx, _ = public_linear.forward(env, c, layer, x, replay == "nonReentrant")
            original = (initial.term, option(fb), option(fx))
        comm.buffers(env, c)
        assert x.data is x, "checkpoint input was sharded in place"
    with region(True, True) if replay != "off" else nullcontext():
        y, rb, rx, ctx = public_linear.forward(env, c, layer, x, not inference)
    if replay != "off":
        assert (y.term, option(rb), option(rx)) == original
    assert x.data is x, "public input was sharded in place"
    assert rx is (x if extra else None) and rb is (b if c.returnB else None)
    cache = layer._fp8_workspaces.get("weight")
    result = dict(y=y.term, cache=option(cache))
    if replay != "off":
        result["initial"] = original[0]
    if inference:
        assert w.main_grad.term == "a.old"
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
        assert db is None and b.grad is None
        db = Value((N,), "a.h")
    elif hasattr(y, "external_bias"):
        assert db is None and y.external_bias is b and b.grad is None
        db = g.sum((0,))
    if not train_bias or b is None:
        assert b is None or b.grad is None
        db = None
    assert (dx is not None) == need_dx
    assert (dw is not None) == (need_dw and not fuse)
    assert (db is not None) == (b is not None and train_bias)
    if need_dx:
        result["dx"] = dx.term
    if fuse and need_dw:
        assert w.grad is None
        return dict(result, main=w.main_grad.term, bias=option(db))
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
    if need_dw:
        result["dw"] = dw.term
    return dict(result, bias=option(db))


def configurations(line):
    size, recipe, mode, overlap, backend, precision, fsdp, *axes = line.split()
    inputs = [axis.split(",") for axis in axes]
    assert len(inputs) == 8 and all(len(set(xs)) == len(xs) for xs in inputs)
    assert math.prod(map(len, inputs)) == int(size)
    fixed = dict(
        recipe=recipe,
        mode=mode,
        overlap="" if overlap == "off" else overlap,
        mp=backend in ("mp", "retained"),
        retained=backend == "retained",
        override="normal" if precision == "plain" else precision,
        fsdp=fsdp,
    )
    seen = set()
    for request, micro, write, bias, replay, save, compiling, extra in itertools.product(*inputs):
        case = dict(
            fixed,
            need_dx=request in ("both", "dx", "quantBoth", "quantDX"),
            need_dw=request in ("both", "dw", "quantBoth"),
            grad=request in ("quantBoth", "quantDX"),
            output=request == "output",
            inference=request in ("output", "inference"),
            known=micro != "off",
            first=micro in ("first", "refresh"),
            present=micro in ("hit", "refresh"),
            delay=write.startswith("delayed"),
            fuse=write not in ("direct", "delayed"),
            overwrite=write in ("overwrite", "delayedOverwrite"),
            bias={"frozen": "use", "returnFrozen": "returnB"}.get(bias, bias),
            train_bias=bias in ("use", "returnB"),
            replay=replay,
            save=save == "true",
            compiling=compiling == "true",
            extra=extra == "true",
        )
        seen.add(tuple(case.values()))
        yield case
    assert len(seen) == int(size), f"Configuration alias in {line}"


def additional_cases():
    for compiling in (False, True):
        yield dict(
            recipe="plain",
            mode="single",
            fsdp="fsdp2",
            autocast=True,
            compiling=compiling,
            bias="absent",
            need_dw=False,
        )
    for recipe, mode in itertools.product(RECIPES, MODES):
        yield dict(recipe=recipe, mode=mode, fsdp="manualCached")


def index(case, values):
    mode = case["mode"]
    recipe = case["recipe"]
    quant = recipe not in ("plain", "identity")
    precision = case.get("override", "normal") if quant else "plain"
    bias = case.get("bias", "use")
    col_fallback = recipe in ("mx4", "hybrid") and mode == "colSP"
    row_fallback = recipe in ("mx4", "hybrid") and mode == "rowSP"
    if col_fallback:
        yield "recastY", (bias == "use",), values["y"]
    elif case.get("output"):
        yield "output", (mode, bias == "use"), values["y"]
    else:
        yield "y", (mode, quant, bias == "use"), values["y"]
    if case.get("replay", "off") != "off":
        if col_fallback:
            yield "recastFirst", (bias == "use",), values["initial"]
        else:
            yield "initial", (mode, quant, bias == "use"), values["initial"]
    enabled = quant and case.get("fsdp") != "fsdp2" and case.get("known", True)
    yield "cache", (enabled,), values["cache"]
    if case.get("inference"):
        return
    if case.get("need_dx", True):
        if case.get("grad"):
            yield "quantDX", (mode, case["extra"]), values["dx"]
        elif row_fallback and precision == "normal":
            yield "recastDX", (case.get("extra", False),), values["dx"]
        elif (
            case.get("extra")
            and case.get("overlap", "").endswith("agD")
            and precision in ("plain", "normal")
        ):
            yield "lateDX", (quant,), values["dx"]
        else:
            yield "dx", (mode, precision, case.get("extra", False)), values["dx"]
    if case.get("need_dw", True):
        fused = case.get("fuse", False)
        field = "main" if fused else "dw"
        reset = case.get("first", False) or case.get("overwrite", False)
        if (col_fallback or row_fallback) and precision == "normal":
            prefix = "recastCol" if col_fallback else "recastRow"
            if fused:
                yield prefix + "Main", (reset,), values[field]
            else:
                yield prefix + "DW", (), values[field]
        elif fused:
            yield "mainGrad", (mode, precision, reset), values[field]
        else:
            yield "dw", (mode, precision), values[field]
    if not case.get("train_bias", True):
        bias = "absent"
    separate = values["bias"].startswith("(some (db ")
    route = dict(absent="absent", returnB="returned", use="separate" if separate else "fused")
    yield "bias", (route[bias],), values["bias"]


def insert(tables, field, key, value):
    old = tables.setdefault(field, {}).setdefault(key, value)
    if value != old:
        raise ValueError(f"Disagreement on {field} {key}: {value} vs {old}")


@functools.cache
def environment():
    return setup()


def check(cases):
    env = environment()
    tables = {}
    count = 0
    for case in cases:
        try:
            values = run(env, **case)
            for field, key, value in index(case, values):
                insert(tables, field, key, value)
        except Exception as exc:
            raise RuntimeError(f"Failed configuration {case}") from exc
        count += 1
    return count, tables


def check_block(line):
    count, results = check(configurations(line))
    assert count == int(line.split()[0])
    return line, count, results


def coverage(completed):
    axes = {}
    blocks = []
    for line in completed:
        _, recipe, mode, overlap, backend, precision, fsdp, *flags = line.split()
        name = axes.setdefault(tuple(flags), f"axes{len(axes)}")
        route = f"⟨.{recipe}, .{mode}, .{overlap}, .{backend}⟩"
        blocks.append(f"⟨{route}, .{precision}, .{fsdp}, {name}⟩")
    lines = ["import LinearConfig", "namespace ParallelLinear"]
    for flags, name in axes.items():
        fields = []
        for axis in flags:
            tags = [x if x in ("false", "true") else "." + x for x in axis.split(",")]
            fields.append("[" + ", ".join(tags) + "]")
        lines.append(f"private def {name} : Axes := ⟨{', '.join(fields)}⟩")
    groups = []
    for i in range(0, len(blocks), 48):
        name = f"batch{i}"
        groups.append(name)
        lines.append(f"private def {name} : List Block := [" + ",\n".join(blocks[i : i + 48]) + "]")
    lines.append("def checkedBlocks : List Block := [" + ", ".join(groups) + "].flatten")
    lines.append("end ParallelLinear")
    Path("CheckedBlocks.lean").write_text("\n".join(lines) + "\n")


def extract(lines):
    count, tables = check(additional_cases())
    jobs = int(os.environ.get("TE_LEAN_JOBS", min(24, os.cpu_count() or 1)))
    completed = []
    with Pool(jobs) as pool:
        for i, (line, n, batch) in enumerate(pool.imap(check_block, lines), 1):
            completed.append(line)
            count += n
            for field, rows in batch.items():
                for key, value in rows.items():
                    insert(tables, field, key, value)
            if i % 200 == 0:
                print("Checked", i, "of", len(lines), "configuration blocks", flush=True)
    coverage(completed)
    return count, tables


def emit():
    if not __debug__:
        raise RuntimeError("The extractor requires Python assertions")
    cases = Path("configs.txt").read_text().splitlines()
    count, tables = extract(cases)
    lines = [
        "import LinearConfig",
        "namespace ParallelLinear",
        "open Joint TELinear",
        "variable {l m n k : ℕ} (net : Network l m n k) (t : Tex n k) (q : Quant n k)",
    ]
    fields = dict(
        y=("Bool → Bool → ", "Mat (yRows d l m) n"),
        initial=("Bool → Bool → ", "Mat (yRows d l m) n"),
        output=("Bool → ", "Mat (yRows d l m) n"),
        quantDX=("Bool → ", "Mat (xRows d l m) k"),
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
        ("recastY", "colSP", "Mat m n"),
        ("recastFirst", "colSP", "Mat m n"),
        ("recastDX", "rowSP", "Mat m k"),
        ("lateDX", "rowSP", "Mat m k"),
        ("recastColMain", "colSP", "Mat n k"),
        ("recastRowMain", "rowSP", "Mat n k"),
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

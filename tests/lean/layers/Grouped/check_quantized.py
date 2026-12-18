# Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# See LICENSE for license information.

"""Trace quantized operands, cache lookups, and checkpoint column requirements."""

import ast
from itertools import product
from pathlib import Path
from types import SimpleNamespace as NS
from typing import Sequence, cast

import extract
from abstract import B, F, ROOT, Unsupported, load
from extract import K, M, N, SIZES, Buffer, Group, Stack

FLAGS = "cache first present columns dx dw save bias high dequant".split()
REPLAY = "cache recompute phase dx high dequant".split()


class Storage(Buffer):
    def __init__(self, tensor, q):
        self._quantizer = q
        self._rowwise_data = True if q.rowwise_usage else None
        self._columnwise_data = self._transpose = True if q.columnwise_usage else None
        super().__init__(tensor.shape, f"(q.{q.role} {tensor.term})")

    def update_usage(self, rowwise_usage=None, columnwise_usage=None):
        if rowwise_usage:
            assert self._rowwise_data
        if columnwise_usage:
            assert self._columnwise_data
        if rowwise_usage is False:
            self._rowwise_data = None
        if columnwise_usage is False:
            self._columnwise_data = None

    def dequantize(self, dtype):
        assert dtype == B and self._rowwise_data
        return Buffer(self.shape, f"(q.dequant{self._quantizer.role} {self.term})")

    def quantize_(self, tensor, noop_flag):
        if noop_flag:
            return
        self.term = f"(q.w {tensor.term})"


class FloatStorage(Storage):
    pass


class Quantizer:
    def __init__(self, role):
        self.role = role
        self.rowwise_usage = self.columnwise_usage = True
        self.internal = False

    def set_usage(self, rowwise, columnwise):
        self.rowwise_usage, self.columnwise_usage = rowwise, columnwise

    def quantize(self, x, dtype=B):
        assert dtype == B
        cls = FloatStorage if isinstance(self, (Current, Delayed)) else Storage
        return cls(x, self)


class Current(Quantizer):
    pass


class Delayed(Quantizer):
    pass


class MX(Quantizer):
    pass


class Block(Quantizer):
    pass


class NV(Quantizer):
    stochastic_rounding = False


def grouped(x, q, n, sizes, *, tensor_offsets=None, output=None, noop_flag=None):
    assert n == N
    if noop_flag:
        assert output is not None
        return output
    if isinstance(x, Stack):
        assert q.role == "w" and sizes is None
        pieces = x.slices
    else:
        assert sizes == SIZES and q.role in ("x", "g")
        assert tensor_offsets in (None, extract.offsets(x.shape[-1]))
        pieces = extract.split(x, sizes)
    out = Group.__new__(Group) if output is None else output
    out.quantizer = q
    out.quantized_tensors = [q.quantize(t) for t in pieces]
    out.columnwise_data = True if q.columnwise_usage else None
    out.rowwise_data = True if q.rowwise_usage else None
    return out


def configure():
    env = extract.setup()
    for cls, file, name in [
        (Current, "float8", "Float8CurrentScaling"),
        (Block, "float8_blockwise", "Float8Block"),
        (MX, "mxfp8", "MXFP8"),
        (NV, "nvfp4", "NVFP4"),
    ]:
        method = "is_requantization_safe"
        cls.is_requantization_safe = load(
            env, f"tensor/{file}_tensor.py", [method], f"{name}Quantizer"
        )[method]
    env["torch"].float32 = F
    env["torch"].bfloat16 = B
    env.update(
        Quantizer=Quantizer,
        QuantizedTensorStorage=Storage,
        Float8Quantizer=Delayed,
        Float8CurrentScalingQuantizer=Current,
        Float8BlockQuantizer=Block,
        MXFP8Quantizer=MX,
        NVFP4Quantizer=NV,
        DebugQuantizer=Unsupported,
        QuantizedTensor=Storage,
        Float8TensorStorage=FloatStorage,
        Float8BlockwiseQTensorStorage=Storage,
        MXFP8TensorStorage=Storage,
        NVFP4TensorStorage=Storage,
        MXFP4TensorStorage=Unsupported,
        HybridQuantizedTensorStorage=Unsupported,
        DebugQuantizedTensor=Unsupported,
        is_non_tn_fp8_gemm_supported=lambda: False,
        cast=cast,
        Sequence=Sequence,
        requires_grad=lambda *xs: any(x is not None and x.requires_grad for x in xs),
    )
    env["FP8GlobalStateManager"].is_first_fp8_module = lambda: False
    env["GroupedLinear"]._enable_weight_preswizzle = lambda *_: False
    load(env, "module/base.py", ["quantize_weight", "_is_weight_workspace_valid"])
    load(env, "module/_common.py", ["can_reconstruct_wgrad_input_from_original"])
    path = ROOT / "module/_split_quantization.py"
    defs = [
        n
        for n in ast.parse(path.read_text()).body
        if isinstance(n, ast.Assign) and ast.unparse(n.targets[0]).startswith("_NATIVE_")
    ]
    exec(compile(ast.Module(defs, []), str(path), "exec"), env)
    load(
        env,
        path,
        [
            "_supports_native_split_quantize",
            "_prefers_native_bgrad_quantize",
            "_split_quantize_non_hybrid",
        ],
    )

    def split(t, s, qs, **kw):
        assert not kw["disable_bulk_allocation"]
        return [q.quantize(x) for q, x in zip(qs, extract.split(t, s), strict=True)]

    native = env["tex"]
    native.split_quantize = split
    native.bgrad_quantize = lambda x, q: (x.sum(0), q.quantize(x))
    native.group_quantize = grouped
    native.bgrad_group_quantize = lambda x, q, n, s, **kw: (
        grouped(x, q, n, s, **kw),
        extract.grouped_dbias(x, extract.offsets(1), n),
    )
    return env


def configure_cache(layer, c, recipe):
    layer.fp8 = True
    layer.quantizers = {
        "scaling_fwd": [recipe(role) for _ in range(N) for role in ("x", "w", "y")],
        "scaling_bwd": [recipe(role) for _ in range(N) for role in ("g", "d")],
    }
    if layer.single_grouped_weight:
        layer.weight.logical_shape = layer.weight.shape
    if not c.present:
        return
    qs = layer._get_weight_quantizers()
    for q in qs:
        q.set_usage(True, c.columns)
    if layer.single_grouped_weight:
        ws = grouped(layer.weight.rowwise_data, qs[0], N, None)
        for i, w in enumerate(ws.quantized_tensors):
            w.term = f"(p.cached {i})"
        layer._fp8_workspaces["weight"] = ws
    else:
        for i, q in enumerate(qs):
            w = q.quantize(getattr(layer, f"weight{i}"))
            w.term = f"(p.cached {i})"
            layer._fp8_workspaces[f"weight{i}"] = w


def run(env, c, recipe, single, replay=False, observe=None, before=None):
    override = "high_precision" if c.high else "dequantized" if c.dequant else None
    env["FP8GlobalStateManager"].get_fp8_recipe = lambda: NS(
        backward_override=override, delayed=lambda: recipe is Delayed
    )
    env["torch"].is_grad_enabled = lambda: not replay
    env["is_fp8_activation_recompute_enabled"] = lambda: c.recompute
    env["in_fp8_activation_recompute_phase"] = lambda: c.phase
    layer = env["GroupedLinear"](
        N,
        K,
        M,
        bias=c.bias,
        params_dtype=B,
        use_grouped_tensor=c.grouped,
        single_grouped_weight=single,
        single_grouped_bias=single and c.bias,
        save_original_input=c.save,
        delay_wgrad_compute=c.delay,
        fuse_wgrad_accumulation=c.fuse,
    )
    weights = layer._get_weight_tensors()
    for i, w in enumerate(weights):
        w.requires_grad = c.dw
        w.grad = None
        w.main_grad = (
            Stack([Buffer((M, K), "0") for _ in range(N)]) if single else Buffer((M, K), "0")
        )
    configure_cache(layer, c, recipe)
    x = Buffer((sum(SIZES), K), "p.x")
    x.requires_grad = c.dx
    sizes = Buffer((N,))
    sizes.device = NS(type="gpu")
    sizes.dtype = "int64"
    sizes.tolist = lambda: list(SIZES)
    ctx = NS()
    ctx.save_for_backward = lambda *xs: setattr(ctx, "saved", xs)
    fn = env["_GroupedLinear"]
    fn.apply = lambda *args: fn.forward(ctx, *args)
    if before is not None:
        before(layer, x, sizes)
    y = layer.forward(x, sizes, c.first if c.cache else None)
    column = layer.quantizers["scaling_fwd"][1].columnwise_usage
    cache = layer._fp8_workspaces
    if single:
        saved = cache["weight"].quantized_tensors if cache else []
    else:
        saved = [cache[f"weight{i}"] for i in range(N)] if cache else []
    result = dict(y=y.term, column=column, cache=extract.items(t.term for t in saved))
    if replay:
        return result
    assert ctx.use_grouped_tensor_path == c.grouped
    state = ctx.backward_objects
    dx, _, *params = fn.backward(ctx, Buffer(y.shape, "p.g"), None)
    grads = extract.unpack(params[: len(weights)], single)
    db = extract.unpack(params[len(weights) :], single) if c.bias else []
    layer.backward_dw()
    if observe is not None:
        observe(state, x, y, dx, params, weights, cache, ctx.saved)
    if c.fuse:
        grads = extract.unpack([w.main_grad for w in weights], single)
    elif c.delay:
        grads = extract.unpack([w.grad for w in weights], single)
    result.update(
        dx=extract.option(dx),
        dw=extract.items(map(extract.option, grads)),
        db=extract.items(map(extract.option, db)),
        save=c.dw and state.save_original_input,
    )
    return result


def schema(k, v):
    if isinstance(v, bool):
        return str(v).lower()
    value = extract.normalize(k, v).replace("fun _ :", "fun i :")
    if value in ("[]", "none"):
        return "none"
    if k == "dx":
        assert value.startswith("(some ") and value.endswith(")")
        value = value[6:-1]
    constructor = "cat" if k in ("y", "dx") else "List.ofFn"
    wrapper = f"({constructor} fun i : Fin e => "
    assert value.startswith(wrapper) and value.endswith(")"), value
    value = value[len(wrapper) : -1]
    for key, name in {
        "(p.weight i)": "a.w",
        "(cut p p.x i)": "a.x",
        "(p.cached i)": "a.cached",
        "(p.bias i)": "a.b",
        "(cut p p.g i)": "a.g",
        "k.db ": "k.reduce ",
        "k.groupedDb ": "k.reduce ",
    }.items():
        value = value.replace(key, name)
    assert " i)" not in value
    return f"(some ({value}))" if k in ("dx", "cache") else value


def profiles(c):
    for recipe in (Current, MX, Block, NV, Delayed):
        if recipe is Delayed and (c.high or c.dequant or (c.dw and c.save)):
            continue
        yield recipe, False, False
        if not (c.high or c.dequant or recipe is Delayed):
            yield recipe, True, False
            yield recipe, True, True


def records(env, replay):
    flags = REPLAY if replay else FLAGS
    rows = []
    count = 0
    for bits in product((False, True), repeat=len(flags)):
        c = NS(
            delay=False,
            fuse=False,
            dw=False,
            bias=False,
            columns=True,
            present=False,
            save=False,
            first=True,
        )
        vars(c).update(zip(flags, bits))
        expected = None
        for recipe, c.grouped, single in profiles(c):
            raw = run(env, c, recipe, single, replay)
            if replay:
                raw = {"column": raw["column"]}
            row = {k: schema(k, v) for k, v in raw.items()}
            if expected is None:
                expected = row
            assert row == expected, (c, recipe, single, row, expected)
            count += 1
            if c.dw and c.first and c.cache:
                for c.delay, c.fuse in [(True, False), (False, True), (True, True)]:
                    result = run(env, c, recipe, single)
                    assert {k: schema(k, v) for k, v in result.items()} == row, (
                        c,
                        recipe,
                        single,
                        result,
                        raw,
                    )
                    count += 1
                c.delay = c.fuse = False
        rows.append(expected)
    print(f"Quantized GroupedLinear: {count} runs, {len(rows)} normalized profiles")
    return {k: extract.branch([row[k] for row in rows], flags) for k in rows[0]}


def main():
    env = configure()
    lines = [
        "import GroupedQuantizedSpec",
        "namespace GroupedQuantized",
        "open TEGrouped",
        "def python {X Y W : Type} (k : Kernels X Y W) (q : Quantizers X Y W)",
        "    (c : Flags) (a : Args X Y W) : Result X Y W where",
    ]
    for field, term in records(env, False).items():
        lines.append(f"  {field} := {term}")
    lines.append("def replayColumns (c : Replay) : Bool := " + records(env, True)["column"])
    lines.append("end GroupedQuantized")
    Path("ExtractedGroupedQuantized.lean").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()

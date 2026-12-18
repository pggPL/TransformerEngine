# Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# See LICENSE for license information.

"""Extract local, non-quantized fusible linear operations per batch entry or expert."""

import functools
import math
from itertools import product
from pathlib import Path
from types import SimpleNamespace as NS

from abstract import B, ROOT, Unsupported, discard, load
from layers.Grouped.extract import Buffer, Group, Stack, SIZES, N, K, M, branch, empty, offsets

SRC = ROOT / "ops/basic"
BITS = (False, True)


class Context:
    requires_grad = True

    def save_for_backward(self, *args):
        self.saved_tensors = args


def environment():
    env = dict(
        FP8GlobalStateManager=NS(is_fp8_enabled=lambda: False),
        maybe_autocast_dtype=lambda default_dtype: default_dtype,
        maybe_dequantize=lambda t, dtype: t.to(dtype),
        is_quantized_tensor=lambda t: False,
        is_cpu_offload_enabled=lambda: False,
        is_distributed_weight=lambda t: False,
        math=math,
    )
    load(
        env,
        "ops/_common.py",
        [
            "get_main_grad_from_param",
            "get_accumulate_flag_in_param",
            "mark_wgrads_accumulated",
            "view_main_grad_as_grouped_buffer",
        ],
    )
    return env


def option(t):
    return "none" if t is None else f"(some {t.term})"


def gemm(layout, a, b, out, accumulate=False, bias=None, scales=None):
    if layout == "TN":
        assert not accumulate
        out.term = f"(k.tn {a.term} {b.term} {option(bias)} {option(scales)})"
    elif layout == "NN":
        assert not accumulate and bias is None and scales is None
        out.term = f"(k.nn {a.term} {b.term})"
    else:
        assert layout == "NT" and bias is None and scales is None
        dw = f"(k.nt {a.term} {b.term})"
        out.term = f"({out.term} + {dw})" if accumulate else dw


class Batch(Buffer):
    device = NS(type="cuda")

    def to(self, dtype):
        assert dtype == B
        return self

    def is_contiguous(self):
        return True

    @property
    def ndim(self):
        return len(self.shape)

    def numel(self):
        return math.prod(self.shape)

    def view(self, shape):
        assert self.numel() == math.prod(shape)
        return Batch(tuple(shape), self.term)

    def __add__(self, bias):
        assert bias.shape == ((N, 1, M) if self.shape[0] == N else (N, M))
        return Batch(self.shape, f"({self.term}.map (· + {bias.term}))")

    def sum(self, dim):
        assert dim == ((1,) if self.shape[0] == N else (0,))
        return Batch((N, M), f"(k.db {self.term} none)")


def batched(c, dim, middle, save):
    env = environment()
    rows = math.prod(middle)

    def shape(dims, width):
        return (N, *dims, width) if dim == 0 else (*dims, N, width)

    def strided(a, b, out, *, batch_dim_a, batch_dim_b, batch_dim_out, layout, accumulate=False):
        x, y = shape((rows,), K), shape((rows,), M)
        w = (N, M, K)
        dims, sizes = {
            "TN": ((0, dim, dim), (w, x, y)),
            "NN": ((0, dim, dim), (w, y, x)),
            "NT": ((dim, dim, 0), (x, y, w)),
        }[layout]
        assert (batch_dim_a, batch_dim_b, batch_dim_out) == dims
        assert (a.shape, b.shape, out.shape) == sizes
        gemm(layout, a, b, out, accumulate)

    env.update(
        torch=NS(
            Tensor=Batch, empty=lambda *args, **kw: Batch(args[0] if len(args) == 1 else args)
        ),
        strided_batched_gemm=strided,
        MXFP8TensorStorage=Unsupported,
        _HIGH_PRECISION_DTYPES=(B,),
        devices_match=lambda a, b: a == b,
    )
    methods = load(
        env,
        SRC / "batched_linear.py",
        [
            "_validate_input",
            "_validate_parameters",
            "_gemm_shape",
            "_apply_bias",
            "_reduce_bias_gradient",
            "op_forward",
            "op_backward",
        ],
        "BatchedLinear",
    )
    layer = type("BatchedLinear", (), methods)()
    layer.batch_size, layer.in_features, layer.out_features = N, K, M
    layer.get_quantizer = discard
    layer.input_batch_dim, layer.save_original_input = dim, save
    layer._accumulate_into_main_grad = c.fuse
    layer.weight = Batch((N, M, K), "p.w").requires_grad_(c.dw)
    layer.weight.main_grad = Batch(layer.weight.shape, "p.main")
    layer.weight.overwrite_main_grad = c.overwrite
    layer.use_bias = c.bias
    layer.bias = Batch((N, M), "p.b").requires_grad_(c.db) if c.bias else None
    ctx = Context()
    y = layer.op_forward(
        ctx,
        Batch(shape(middle, K), "p.x"),
        prev_op_grad_output_quantizer=None,
        next_op_input_quantizer=None,
    )
    assert y.shape == shape(middle, M)
    dx, grads = layer.op_backward(ctx, Batch(y.shape, "p.g"))
    assert dx.shape == shape(middle, K) and len(grads) == 1 + c.bias
    return (
        y.term,
        dx.term,
        option(grads[0]),
        option(grads[1]) if c.bias else "none",
        "none",
        layer.weight.main_grad.term,
    )


class Part(Buffer):
    def unsqueeze(self, dim):
        assert dim == (0 if self.shape == (M,) and self.term.endswith(".b") else -1)
        return self

    def __mul__(self, scales):
        return Part((scales.shape[0], M), f"({scales.term}.map (k.mul {self.term}))")

    def add_(self, other):
        assert self.shape == other.shape
        self.term = f"(List.zipWith (· + ·) {self.term} {other.term})"


class Rows(Buffer):
    def __init__(self, width=None, key=None):
        tail = () if width is None else (width,)
        super().__init__((sum(SIZES), *tail))
        self.slices = [
            Part((size, *tail), f"p{i}.{key}" if key else None) for i, size in enumerate(SIZES)
        ]

    def reshape(self, *shape):
        assert shape == (-1, *self.shape[1:])
        return self

    def to(self, dtype):
        assert dtype == self.dtype
        return self


def split(t, sizes):
    assert tuple(sizes) == SIZES
    return t.slices


def legacy(
    a,
    b,
    out,
    params,
    dtype,
    layout="TN",
    *,
    m_splits,
    grad=False,
    accumulate=False,
    bias=None,
    use_bias=False,
    single_output=False,
):
    assert tuple(m_splits) == SIZES and not any(params) and dtype == B
    assert single_output == (layout != "NT") and grad == (layout != "TN")
    dest = out[0].slices if single_output else out
    for i in range(N):
        gemm(layout, a[i], b[i], dest[i], accumulate, bias[i] if use_bias else None)


def grouped_gemm(a, b, out, layout, *, bias=None, bias_scale=None, accumulate=False):
    def parts(t):
        return t.rowwise_data.slices if isinstance(t, Group) else t

    for i in range(N):
        gemm(
            layout,
            parts(a)[i],
            parts(b)[i],
            parts(out)[i],
            accumulate,
            parts(bias)[i] if bias is not None else None,
            bias_scale.slices[i] if bias_scale is not None else None,
        )


class Offsets:
    def __setitem__(self, key, value):
        assert key == slice(1, None) and value == offsets(1)[1:]
        self.value = (0, *value)


def reductions(dy, base, n, scales=None, bias=None):
    assert (base.value if isinstance(base, Offsets) else base) == offsets(1) and n == N
    ds = Rows()
    db = []
    for i, g in enumerate(dy.slices):
        sc = option(scales.slices[i]) if scales is not None else "none"
        db.append(Buffer((M,), f"(k.db {g.term} {sc})"))
        if bias is not None:
            ds.slices[i].term = f"(k.ds {g.term} {bias[i].term})"
    return Stack(db) if scales is None else (Stack(db), ds)


def grouped(c, sw, sb):
    env = environment()
    splits = NS(
        dtype="int64",
        device="gpu",
        tolist=lambda: SIZES,
        numel=lambda: N,
        cumsum=lambda dim: offsets(1)[1:],
    )

    def metadata(
        sizes, device, *, strides, include_leading_zero, dtypes, bulk_allocate, split_alignment
    ):
        assert sizes is splits and include_leading_zero == [False, True, True, True]
        assert dtypes == ["int32", "int64", "int64", "int64"] and bulk_allocate
        return SIZES, [
            offsets(s)[int(not zero) :] for s, zero in zip(strides, include_leading_zero)
        ]

    def alloc(buf, shape, dtype, device):
        assert buf is None and shape[0] == sum(SIZES) and dtype == B and device == "gpu"
        return Rows(shape[1])

    env.update(
        torch=NS(
            stack=Stack,
            empty=lambda shape, **kw: empty(*shape, **kw),
            split=split,
            int64="int64",
            int32="int32",
            float32="fp32",
            zeros=lambda *a, **kw: Offsets(),
        ),
        functools=functools,
        tex=NS(splits_to_offsets_multi=metadata),
        OUTPUT_BUFFER_KEY="out",
        GRAD_INPUT_BUFFER_KEY="dx",
        GroupedTensorStorage=Group,
        GroupedTensor=Group,
        validate_or_alloc_output=alloc,
        general_grouped_gemm=legacy,
        general_grouped_gemm_for_grouped_tensor=grouped_gemm,
        compute_grouped_dbias=reductions,
        compute_grouped_dbias_dscales=lambda dy, s, b, offsets: reductions(dy, offsets, N, s, b),
        is_op_fuser_grouped_tensor_path_supported=lambda *a, **kw: c.graph,
        weight_grad_dtype=lambda ws, dtype: dtype,
        clear_tensor_data=discard,
    )
    methods = load(
        env,
        SRC / "grouped_linear.py",
        [
            "has_bias",
            "_get_packed_bias_tensor",
            "_get_discrete_bias_tensors",
            "_get_grouped_weight_for_gemm",
            "_get_grouped_bias_for_gemm",
            "_get_discrete_weights_for_gemm",
            "_get_weight_tensors",
            "_forward_weight_list",
            "_backward_weight_setup",
            "_is_distributed_weight",
            "fuser_forward",
            "fuser_forward_save_ctx",
            "fuser_backward",
            "_fuser_forward_split_quantize",
            "_fuser_forward_grouped_tensor",
            "_fuser_backward_split_quantize",
            "_fuser_backward_grouped_tensor",
        ],
        "GroupedLinear",
    )
    layer = type("GroupedLinear", (), methods)()
    layer.num_groups, layer.in_features, layer.out_features = N, K, M
    layer.single_grouped_weight, layer.single_grouped_bias = sw, sb
    layer._scale_bias, layer.use_bias = c.scaled and c.bias, c.bias
    layer._accumulate_into_main_grad = c.fuse
    layer._resolve_split_alignment = lambda *a: 1
    layer.get_quantizer, layer.wgrad_store = discard, None
    ws = [Buffer((M, K), f"p{i}.w").requires_grad_(c.dw) for i in range(N)]
    bs = [Part((M,), f"p{i}.b").requires_grad_(c.dw) for i in range(N)]
    main = [Buffer((M, K), f"p{i}.main") for i in range(N)]
    if sw:
        layer.weight = Group.make_grouped_tensor_from_rowwise_data(N, (M, K), Stack(ws), B)
        layer.weight.requires_grad = c.dw
        layer.weight.main_grad = Stack(main)
        layer.weight.main_grad.is_contiguous = lambda: True
        layer.weight.overwrite_main_grad = c.overwrite
    else:
        for i, w in enumerate(ws):
            w.main_grad, w.overwrite_main_grad = main[i], c.overwrite
            setattr(layer, f"weight{i}", w)
    if sb:
        layer.bias = NS(rowwise_data=Stack(bs), requires_grad=c.dw)
    elif c.bias:
        for i, b in enumerate(bs):
            setattr(layer, f"bias{i}", b)
    scales = Rows(key="scales")
    scales.dtype = "fp32"
    ctx = Context()
    y, extra = layer.fuser_forward(
        [ctx],
        Rows(K, "x"),
        basic_op_extra_inputs=[(splits, scales) if layer._scale_bias else (splits,)],
        basic_op_kwargs=[{}],
        prev_op_grad_output_quantizer=None,
        next_op_input_quantizer=None,
    )
    assert extra == [()] and y.shape == (sum(SIZES), M)
    dx, [grads], [others] = layer.fuser_backward(
        [ctx], Rows(M, "g"), basic_op_grad_extra_outputs=[()]
    )
    assert dx.shape == (sum(SIZES), K) and others[0] is None
    assert len(others) == 1 + layer._scale_bias
    ds = others[1].slices if layer._scale_bias else [None] * N
    count = 1 if sw else N
    if sw and not sb and c.bias:
        db, dw = grads[:-count], grads[-count:]
    else:
        dw, db = grads[:count], grads[count:]
    if sw:
        dw = dw[0].slices if dw[0] is not None else [None] * N
    if sb:
        db = db[0].slices
    if not c.bias:
        assert not db
        db = [None] * N
    result = []
    for i in range(N):
        terms = (
            y.slices[i].term,
            dx.slices[i].term,
            option(dw[i]),
            option(db[i]),
            option(ds[i]),
            main[i].term,
        )
        result.append(tuple(term.replace(f"p{i}.", "p.") for term in terms))
    assert result[0] == result[1] == result[2]
    return result[0]


def main():
    lines = [
        "-- Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.",
        "--",
        "-- See LICENSE for license information.",
        "",
        "import GroupedOpsSpec",
        "namespace GroupedOps",
    ]
    for name, run, keys in [
        ("batched", batched, "bias db dw fuse overwrite"),
        ("grouped", grouped, "bias scaled dw fuse overwrite graph"),
    ]:
        flags = keys.split()
        cases = []
        count = 0
        for bits in product(BITS, repeat=len(flags)):
            c = NS(**dict(zip(flags, bits)))
            settings = (
                product((0, -2), ((), (5,), (5, 7)), BITS)
                if run is batched
                else product(
                    BITS if c.graph else (False,), BITS if c.graph and c.bias else (False,)
                )
            )
            rows = [run(c, *setting) for setting in settings]
            assert all(row == rows[0] for row in rows)
            count += len(rows)
            cases.append(rows[0])
        lines += [
            f"def {name} {{X Y W S : Type}} [Add Y] [Add W] (k : Kernels X Y W S) (c : Config)",
            "    (p : Params X Y W S) : Result X Y W S where",
        ]
        for key, values in zip(["y", "dx", "dw", "db", "ds", "main"], zip(*cases)):
            lines.append(f"  {key} := {branch(values,flags)}")
        print(f"{name}: {count} local forward/backward paths")
    Path("ExtractedGroupedOps.lean").write_text("\n".join([*lines, "end GroupedOps", ""]))


if __name__ == "__main__":
    main()

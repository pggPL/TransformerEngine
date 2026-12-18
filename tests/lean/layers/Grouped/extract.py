# Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# See LICENSE for license information.

"""Execute eager GroupedLinear on symbolic rows, parameters and gradient buffers."""

import functools
import itertools
import math
import queue
import re
import weakref
from contextlib import nullcontext
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace as NS

from abstract import B, ROOT, Unsupported, discard, load

FILE = ROOT / "module/grouped_linear.py"
SIZES = (128, 0, 256)
N, K, M = len(SIZES), 128, 256
FLAGS = "bias ret dx dw delay fuse first overwrite prior save grouped".split()


class Buffer:
    dtype = B
    device = "gpu"
    requires_grad = False

    def __init__(self, shape=(0,), term=None):
        self.shape = shape
        self.term = term

    def is_contiguous(self):
        return True

    def numel(self):
        return math.prod(self.shape)

    def size(self, dim=None):
        return self.shape if dim is None else self.shape[dim]

    def to(self, dtype, device="gpu"):
        assert dtype == B and device == self.device
        return self

    def contiguous(self):
        return self

    detach = contiguous

    def clone(self):
        return Buffer(self.shape, self.term)

    def copy_(self, other):
        assert self.shape == other.shape
        self.term = other.term

    def requires_grad_(self, value):
        self.requires_grad = value
        return self

    def __len__(self):
        return self.shape[0]

    def view(self, *shape):
        rows, width = shape[0] if len(shape) == 1 else shape
        assert rows in (-1, self.shape[0]) and width == self.shape[1]
        return self

    reshape = view

    def sum(self, dim):
        assert dim == 0
        return Buffer((M,), f"(k.reduce {self.term})")

    def add_(self, other):
        assert self.shape == other.shape
        self.term = f"({self.term} + {other.term})"


class Stack(Buffer):
    def __init__(self, slices, dim=0):
        assert dim == 0 and len(slices) == N
        assert all(t.shape == slices[0].shape for t in slices)
        super().__init__((N,) + slices[0].shape)
        self.slices = slices

    def __getitem__(self, i):
        return self.slices[i]

    def view(self, *shape):
        assert shape in ((-1,), self.shape, (self.shape,))
        return self

    reshape = view

    def add_(self, other):
        for dst, src in zip(self.slices, other.slices):
            dst.add_(src)


def empty(*shape, dtype, device):
    assert dtype == B and device == "gpu"
    if shape == (N, M, K):
        return Stack([Buffer((M, K)) for _ in range(N)])
    return Buffer(shape[0] if isinstance(shape[0], tuple) else shape)


def split(tensor, sizes):
    assert tuple(sizes) == SIZES and tensor.shape[0] == sum(sizes)
    return [Buffer((n, tensor.shape[1]), f"(cut p {tensor.term} {i})") for i, n in enumerate(sizes)]


def gemm(
    a,
    b,
    out,
    quantization_params,
    out_dtype,
    layout="TN",
    *,
    m_splits,
    grad=False,
    accumulate=False,
    bias=None,
    use_bias=False,
    single_output=False,
):
    assert tuple(m_splits) == SIZES and out_dtype == B and not any(quantization_params)
    assert len(a) == len(b) == N and grad == (layout != "TN")
    if single_output:
        assert not accumulate and layout in ("TN", "NN")
        width = M if layout == "TN" else K
        assert len(out) == 1 and out[0].shape == (sum(SIZES), width)
        parts = []
        for i, (w, x) in enumerate(zip(a, b)):
            assert w.shape == (M, K) and x.shape == (SIZES[i], K if layout == "TN" else M)
            if layout == "TN":
                opt = f"(some {bias[i].term})" if use_bias else "none"
                parts.append(f"k.fwd {w.term} {x.term} {opt}")
            else:
                assert not use_bias
                parts.append(f"k.dx {w.term} {x.term}")
        out[0].term = "(" + " ++ ".join(parts) + ")"
        return out, [], []
    assert layout == "NT" and len(out) == N
    db = []
    for i, (x, g, dest) in enumerate(zip(a, b, out)):
        assert x.shape == (SIZES[i], K) and g.shape == (SIZES[i], M) and dest.shape == (M, K)
        val = Buffer((M, K), f"(k.dw {x.term} {g.term})")
        if accumulate:
            dest.add_(val)
        else:
            dest.term = val.term
        db.append(Buffer((M,), f"(k.db {g.term})") if use_bias else None)
    return out, db, []


class Group(Buffer):
    def __init__(
        self,
        shape,
        dtype,
        num_tensors,
        quantizer,
        data,
        first_dims=None,
        tensor_offsets=None,
        shapes=None,
    ):
        assert num_tensors == N and quantizer is None and dtype == B
        assert shape == data.shape
        super().__init__(shape)
        self.rowwise_data = data
        self.quantizer = None
        if first_dims is None:
            assert isinstance(data, Stack)
            assert shapes in ([shape[1:]] * N, [(1, M)] * N)
            self.quantized_tensors = data.slices
        else:
            assert first_dims == SIZES and tensor_offsets == offsets(shape[1])
            assert shape[0] == sum(first_dims)
            self.quantized_tensors = split(data, first_dims)

    @classmethod
    def make_grouped_tensor_with_shapes(cls, num_tensors, shapes, quantizer, dtype, device):
        data = empty(num_tensors, *shapes[0], dtype=dtype, device=device)
        return cls(data.shape, dtype, num_tensors, quantizer, data, shapes=shapes)

    @classmethod
    def make_grouped_tensor_from_rowwise_data(cls, num_tensors, tensor_shape, rowwise_data, dtype):
        return cls(
            (num_tensors, *tensor_shape),
            dtype,
            num_tensors,
            None,
            rowwise_data,
            shapes=[tensor_shape] * num_tensors,
        )


def offsets(stride):
    return tuple(i * stride for i in itertools.accumulate(SIZES, initial=0))


def split_offsets(sizes, device, strides, include_leading_zero, dtypes, bulk_allocate):
    assert device == "gpu" and bulk_allocate and include_leading_zero == [True] * 3
    assert dtypes == ["int64"] * 3 and tuple(sizes.tolist()) == SIZES
    return SIZES, [offsets(s) for s in strides]


def grouped_dbias(dy, base_offsets, n):
    assert base_offsets == offsets(1) and n == N
    return Stack([Buffer((M,), f"(k.groupedDb {g.term})") for g in split(dy, SIZES)])


def grouped_gemm(a, b, out, layout, bias=None, accumulate=False):
    a = a.quantized_tensors if isinstance(a, Group) else a
    if layout == "NT":
        dest = out.quantized_tensors if isinstance(out, Group) else out
    else:
        dest = [out.rowwise_data]
    gemm(
        a,
        b.quantized_tensors,
        dest,
        [],
        B,
        layout,
        m_splits=SIZES,
        grad=layout != "TN",
        accumulate=accumulate,
        bias=bias.quantized_tensors if bias is not None else None,
        use_bias=bias is not None,
        single_output=layout != "NT",
    )


class Base:
    primary_weights_in_fp8 = fp8 = fp8_calibration = False
    activation_dtype = B
    set_tensor_parallel_group = set_nccl_overlap_warning_if_tp = end_forward = discard
    _trigger_wgrad_accumulation_and_reduce_hooks = reset_parameters = discard

    def __init__(self, name):
        self._fp8_workspaces = {}

    def prepare_forward(self, inp, **kwargs):
        return inp

    def is_debug_iter(self):
        return False

    def register_parameter(self, name, value, **kwargs):
        if value is not None:
            if name[-1].isdigit():
                kind, index = re.fullmatch(r"(weight|bias)(\d+)", name).groups()
                value.term = f"(p.{kind} {index})"
            value.requires_grad = True
        setattr(self, name, value)


def setup():
    env = dict(
        __name__=__name__,
        torch=NS(
            Tensor=Buffer,
            empty=empty,
            split=split,
            stack=Stack,
            no_grad=nullcontext,
            int64="int64",
            is_grad_enabled=lambda: True,
            device=lambda d: NS(type=d),
            nn=NS(Parameter=lambda t: t),
            autograd=NS(Function=object),
        ),
        TransformerEngineBaseModule=Base,
        dataclass=dataclass,
        queue=queue,
        functools=functools,
        weakref=weakref,
        no_torch_dynamo=lambda: lambda f: f,
        te_device_type=lambda: "gpu",
        GemmParallelModes=(None,),
        QuantizedTensorStorage=Unsupported,
        warn_if_single_grouped_parameters=discard,
        warnings=NS(warn=discard),
        GroupedTensorStorage=Group,
        GroupedTensor=Group,
        HybridQuantizer=Unsupported,
        IdentityQuantizer=Unsupported,
        mark_grouped_tensor=discard,
        set_tensor_model_parallel_attributes=discard,
        is_module_grouped_tensor_path_supported=lambda *a, **kw: True,
        general_grouped_gemm_for_grouped_tensor=grouped_gemm,
        compute_grouped_dbias=grouped_dbias,
        tex=NS(splits_to_offsets_multi=split_offsets),
        get_nvtx_range_context=lambda *_: nullcontext(),
        init_method_constant=discard,
        is_cpu_offload_enabled=lambda: False,
        is_distributed_weight=lambda _: False,
        clear_tensor_data=discard,
        general_grouped_gemm=gemm,
        FP8GlobalStateManager=NS(quantization_state=NS(skip_fp8_weight_update_tensor=None)),
        prepare_for_saving=lambda *ts: (ts, None),
        restore_from_func_ctx=lambda ctx: ctx.saved,
    )
    load(env, "module/_common.py", ["WeightGradStore"])
    load(env, "module/base.py", ["_get_high_precision_init_val"])
    load(env, "module/base.py", ["need_backward_dw"], "TransformerEngineBaseModule")
    Base.need_backward_dw = env["need_backward_dw"]
    load(env, "distributed_weight.py", ["weight_grad_dtype"])
    load(env, "utils.py", ["cast_if_needed"])
    env["_split_quantization"] = NS(
        **load(env, "module/_split_quantization.py", ["_split_quantize"])
    )
    load(
        env,
        FILE,
        [
            "GroupedLinearFwdArgs",
            "GroupedLinearBwdArgs",
            "_grouped_linear_eager",
            "_grouped_linear_configure_split_quantizers",
            "_grouped_linear_forward_impl",
            "_grouped_linear_setup_ctx",
            "_finish_wgrad",
            "_grouped_linear_backward_impl",
            "GroupedLinearGraphSafeBwdArgs",
            "_grouped_linear_graph_safe_forward",
            "_grouped_linear_graph_safe_setup",
            "_grouped_linear_graph_safe_backward",
            "_GroupedLinear",
            "GroupedLinear",
        ],
    )
    return env


def option(t):
    if t is None:
        return "none"
    assert t.term is not None, "uninitialized gradient"
    return f"(some {t.term})"


def items(terms):
    return "[" + ", ".join(terms) + "]"


def unpack(ts, packed):
    if not packed:
        assert len(ts) == N
        return ts
    (t,) = ts
    if t is None:
        return [None] * N
    if isinstance(t, Group):
        t = t.rowwise_data
    assert isinstance(t, Stack)
    return t.slices


def gradients(weights, single_w):
    main = unpack([w.main_grad for w in weights], single_w)
    grad = unpack([w.grad for w in weights], single_w)
    return dict(main=items(t.term for t in main), grad=items(map(option, grad)))


def run(
    env,
    c,
    microbatch,
    single_w,
    single_b,
    *,
    train=None,
    prefer=None,
    mode=None,
    tp=1,
    sp=False,
    buffers=None,
):
    ctx = NS()
    ctx.save_for_backward = lambda *ts: setattr(ctx, "saved", ts)
    fn = env["_GroupedLinear"]
    fn.apply = lambda *args: fn.forward(ctx, *args)
    layer = env["GroupedLinear"](
        N,
        K * (tp if mode == "row" else 1),
        M * (tp if mode == "column" else 1),
        bias=c.bias,
        parallel_mode=mode,
        tp_size=tp,
        sequence_parallel=sp,
        return_bias=c.ret,
        params_dtype=B,
        use_grouped_tensor=c.grouped if prefer is None else prefer,
        single_grouped_weight=single_w,
        single_grouped_bias=single_b,
        save_original_input=c.save,
        fuse_wgrad_accumulation=c.fuse,
        delay_wgrad_compute=c.delay,
    )
    assert (layer.in_features, layer.out_features, layer.sequence_parallel) == (K, M, tp > 1 and sp)
    weights = [layer.weight] if single_w else [getattr(layer, f"weight{i}") for i in range(N)]

    def initial(name):
        ts = [Buffer((M, K), f"(p.{name} {i})") for i in range(N)]
        return [Stack(ts)] if single_w else ts

    for idx, (w, main, old) in enumerate(zip(weights, initial("main"), initial("old"))):
        w.requires_grad = train[idx] if train is not None else c.dw
        w.overwrite_main_grad = c.overwrite
        w.main_grad = main
        w.grad = old if c.prior else None
    before = gradients(weights, single_w)
    x = Buffer((sum(SIZES), K), "p.x")
    x.requires_grad = c.dx
    sizes = Buffer((N,))
    sizes.device = NS(type="gpu")
    sizes.dtype = "int64"
    sizes.tolist = lambda: list(SIZES)
    result = layer.forward(x, sizes, microbatch, **(buffers or {}))
    assert ctx.use_grouped_tensor_path == c.grouped
    returned = "none"
    if isinstance(result, tuple):
        result, biases = result
        if single_b:
            assert biases is layer.bias
            biases = unpack([biases], single_b)
        else:
            assert isinstance(biases, list) and len(biases) == N
            assert all(b is getattr(layer, f"bias{i}") for i, b in enumerate(biases))
        if not c.bias:
            assert all(b.shape == (0,) for b in biases)
        returned = f"(some {items(option(b) if c.bias else 'none' for b in biases)})"
    assert result.shape == (sum(SIZES), M)
    dx, placeholder, *params = fn.backward(ctx, Buffer(result.shape, "p.g"), None)
    if buffers:
        if buffers["out"] is not None:
            assert buffers["out"] is result
        if buffers["dgrad_out"] is not None:
            if c.dx:
                assert dx is buffers["dgrad_out"]
            else:
                assert buffers["dgrad_out"].term is None
    assert placeholder is None
    dw = unpack(params[: len(weights)], single_w)
    db = params[len(weights) :]
    if c.bias:
        db = unpack(db, single_b)
    else:
        assert not db
    assert dx is None or dx.shape == x.shape
    assert all(t is None or t.shape == (M, K) for t in dw)
    assert all(t is None or t.shape == (M,) for t in db)
    q = layer.wgrad_store.context
    trace = dict(
        y=result.term,
        returned=returned,
        dx=option(dx),
        dw=items(map(option, dw)),
        db=items(map(option, db)),
        queued=str(0 if q is None else q.qsize()),
    )
    if c.delay:
        assert before == gradients(weights, single_w)
    layer.backward_dw()
    assert q is None or q.empty()
    return {**trace, **gradients(weights, single_w)}


def branch(values, flags):
    if len(set(values)) == 1:
        return values[0]
    half = len(values) // 2
    lo = branch(values[:half], flags[1:])
    hi = branch(values[half:], flags[1:])
    return lo if lo == hi else f"(if c.{flags[0]} then {hi} else {lo})"


def normalize(field, value):
    if field == "queued" or value in ("none", "[]"):
        return value
    wrapper = value.startswith("(some ")
    if wrapper:
        value = value[6:-1]
    batch = field in ("y", "dx")
    left, right, sep = ("(", ")", " ++ ") if batch else ("[", "]", ", ")
    assert value.startswith(left) and value.endswith(right)
    terms = value[1:-1].split(sep)
    assert len(terms) == N
    schemas = [term.replace(f" {i})", " i)") for i, term in enumerate(terms)]
    assert len(set(schemas)) == 1 and not re.search(r" \d+\)", schemas[0]), terms
    constructor = "cat" if batch else "List.ofFn"
    var = "_" if schemas[0] == "none" else "i"
    result = f"({constructor} fun {var} : Fin e => {schemas[0]})"
    return f"(some {result})" if wrapper else result


def normalized(trace):
    return {k: normalize(k, v) for k, v in trace.items()}


def other_counts(env, results):
    global N, SIZES
    for sizes in [(128,), (0, 256), (256, 128, 0, 128), (128,) * 12]:
        N, SIZES = len(sizes), sizes
        for index, bits in enumerate(itertools.product((False, True), repeat=len(FLAGS))):
            c = NS(**dict(zip(FLAGS, bits)))
            if (c.prior or c.overwrite or c.save) and not c.dw:
                continue
            trace = run(env, c, c.first, c.grouped and c.prior, c.grouped and c.bias and c.save)
            assert normalized(trace) == results[index], (sizes, bits)


def main():
    env = setup()
    results = []
    runs = 0
    for bits in itertools.product((False, True), repeat=len(FLAGS)):
        c = NS(**dict(zip(FLAGS, bits)))
        result = None
        for first, sw, sb in itertools.product(
            (True,) if c.first else (False, None),
            (False, True) if c.grouped else (False,),
            (False, True) if c.grouped and c.bias else (False,),
        ):
            trace = run(env, c, first, sw, sb)
            runs += 1
            if result is None:
                result = trace
            assert result == trace, (bits, first, sw, sb)
        results.append(normalized(result))
    other_counts(env, results)
    lines = [
        "-- Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.",
        "--",
        "-- See LICENSE for license information.",
        "",
        "import GroupedSpec",
        "",
        "namespace TEGrouped",
        "",
        "def python {e : Nat} {X Y W : Type} [Add W] (k : Kernels X Y W) (c : Config)",
        "    (p : Packed e X Y W) : Result X Y W where",
    ]
    for field in results[0]:
        term = branch([result[field] for result in results], FLAGS)
        lines.append(f"  {field} := {term}")
    Path("ExtractedGrouped.lean").write_text("\n".join([*lines, "", "end TEGrouped", ""]))
    print(f"GroupedLinear: {runs} runs, {len(results)} normalized profiles")


if __name__ == "__main__":
    main()

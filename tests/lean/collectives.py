# Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# See LICENSE for license information.

"""Symbolic rank-local contracts for Linear communication and native GEMMs."""

import copy
from functools import partial
from types import SimpleNamespace as NS

from abstract import B, F, Tensor, discard, load
from metadata import Dim, TP
from values import Value, gemm

P = TP("p")
L, N, K = map(Dim, ("local", "n", "k"))


class Rows(Dim):
    def __floordiv__(self, value):
        if value is P:
            return L
        return super().__floordiv__(value)


M = Rows(L * P)


def channels(x):
    if not hasattr(x, "term"):
        data = getattr(x, "_data", None)
        if data is None:
            data = x._rowwise_data or x._columnwise_data
        return channels(data.source)
    return x.term, getattr(x, "column", x.term)


def operand(x, column):
    if hasattr(x, "data"):
        assert x.data is x, "read of a sharded tensor"
    if isinstance(x, Cached):
        assert all(t is None or t.data is t for t in x.get_data_tensors())
    return Value(x.shape, channels(x)[column])


class Cached:
    def get_data_tensors(self):
        if hasattr(self, "_data"):
            return self._data, self._transpose
        return self._rowwise_data, self._columnwise_data


def tag(x):
    for name in ("_data", "_rowwise_data", "_columnwise_data"):
        data = getattr(x, name, None)
        if data is not None:
            data.source = x
            data.data = data
    return x


def gather(x, group, *, quantizer=None, async_op=False):
    assert group is P and x.shape[0] == L
    if quantizer is not None and isinstance(x, Value):
        x = quantizer(x)
    axis = {K: "gatherX", N: "gatherG"}[x.shape[1]]
    if hasattr(x, "data"):
        assert x.data is x
    result = copy.copy(x)
    if hasattr(result, "data"):
        result.data = result
    result.shape = (M, x.shape[1])
    result.term, result.column = [f"(net.{axis} {v})" for v in channels(x)]
    return result, NS(wait=discard) if async_op else None


def reduce(x, group, *, scatter=False, async_op=False, **kw):
    assert group is P and x.shape[0] == M
    axis = {K: "X", N: "Y"}[x.shape[1]]
    op = "scatter" if scatter else "reduce"
    y = Value((L if scatter else M, x.shape[1]), f"(net.{op}{axis} {x.term})")
    return y, NS(wait=discard) if async_op else None


class Buffer:
    def __init__(self, mp, fp8):
        self.mp, self.fp8 = mp, fp8
        self.gathered = None
        self.full = None

    def with_cublasmp(self):
        return self.mp

    def is_fp8_ubuf(self):
        return self.fp8

    def get_communication_stream(self):
        return None, None

    def copy_into_buffer(self, data, local_chunk):
        assert local_chunk and not self.mp
        self.gathered = gather(data.source if self.fp8 else data, P)[0]

    def get_buffer(self, shape, local_chunk=False):
        if self.gathered is not None:
            assert not local_chunk and self.gathered.shape == tuple(shape)
            if not self.fp8:
                return self.gathered
            data = Tensor(tuple(shape), "u8")
            data.source = self.gathered
            return data
        if not local_chunk:
            self.full = Value(tuple(shape), None)
            return self.full
        if self.full is None:
            return Value(tuple(shape), None)
        return reduce(self.full, P, scatter=True)[0]


class Scale:
    def __init__(self, tensor, axis):
        self.tensor = tensor
        self.axis = axis

    def view(self, *shape):
        self.factors = [(id(self.tensor), self.axis, shape)]
        return self

    def numel(self):
        if not self.tensor._row_scaled_nvfp4:
            return 1
        return self.tensor.shape[int(self.axis == "amax_columnwise")]

    def __mul__(self, other):
        return NS(factors=self.factors + other.factors)


def scaled_product(a, ta, b, tb, out, q, args, kw):
    assert q is args[1] is kw["C"] is None and not args[-1]
    expected = [
        (id(b), "amax_columnwise" if tb else "amax_rowwise", (-1, 1)),
        (id(a), "amax_rowwise" if ta else "amax_columnwise", (1, -1)),
    ]
    x, y = operand(a, not ta), operand(b, tb)
    result, *_ = gemm(
        x,
        ta,
        y,
        tb,
        None,
        None,
        B,
        *args[1:],
        comm_overlap=None,
        comm_type=None,
        extra_output=None,
        bulk_overlap=False,
        **kw,
    )

    class Scaled(Value):
        def mul_(self, scale):
            for factor in scale.factors:
                expected.remove(factor)

        def add_(self, extra, alpha=1):
            assert not expected and alpha == 1
            if ta:
                assert extra.shape == self.shape[1:]
                self.term = f"(t.tn {x.term} {y.term} (some {extra.term}))"
            else:
                assert not tb and extra.shape == self.shape
                self.term = f"(t.nn {x.term} {y.term} (some {extra.term}))"

        def to(self, dtype):
            assert dtype == B and not expected
            return Value(self.shape, self.term)

    if out is not None:
        assert out.shape == result.shape and out.dtype == F
    product = Scaled(result.shape, result.term)
    product.dtype = F
    return product, None, None, None


def native(a, ta, b, tb, out, q, *args, comm_overlap, comm_type, extra_output, bulk_overlap, **kw):
    ub = comm_overlap
    if comm_type == "AG" and ub.with_cublasmp():
        b = ub.gathered = gather(b, P)[0]
    if args[0] == F:
        return scaled_product(a, ta, b, tb, out, q, args, kw)
    a, b = operand(a, not ta), operand(b, tb)
    y, db, _, _ = gemm(
        a,
        ta,
        b,
        tb,
        out,
        None,
        *args,
        comm_overlap=None,
        comm_type=None,
        extra_output=None,
        bulk_overlap=False,
        **kw,
    )
    if q is not None:
        y = q(y)
    if comm_type == "RS":
        full = ub.full if bulk_overlap else y
        chunk = reduce(full, P, scatter=True)[0]
        if ub.with_cublasmp():
            y = chunk
        elif extra_output is not None:
            assert chunk.shape == extra_output.shape
            extra_output.term = chunk.term
        else:
            assert bulk_overlap
    return y, db, None, extra_output


def install(env):
    env["tex"].generic_gemm = native
    load(env, "cpp_extensions/gemm.py", ["_nvfp4_row_scaled_gemm_inputs"])
    env["_nvfp4_unit_amax_alias"] = lambda x, key: (x, Scale(x, key))

    def empty_like(tensor, dtype):
        buf = Value(tensor.shape, None)
        buf.dtype = dtype
        return buf

    env["torch"].empty_like = empty_like
    env["torch"].empty = lambda shape, **kw: Value(tuple(shape), None)

    def gather_buffer(dst, src, group, async_op=False):
        if not isinstance(src, Value):
            assert src.dtype == "u8"
            return None
        full, handle = gather(src, group, async_op=async_op)
        assert dst.shape == full.shape
        dst.term = full.term
        return handle

    def gather_quantized(src, group, *, quantizer, async_op, out_shape, **kw):
        full, handle = gather(src, group, quantizer=quantizer, async_op=async_op)
        assert full.shape == tuple(out_shape)
        return full, handle

    env["torch"].contiguous_format = None
    env["torch"].distributed.all_gather_into_tensor = gather_buffer
    load(env, "distributed.py", ["gather_along_first_dim"])
    env.update(
        _all_gather_fp8=gather_quantized,
        _all_gather_mxfp8=gather_quantized,
        _all_gather_nvfp4=gather_quantized,
        _start_all_gather_fp8_blockwise=gather_quantized,
        reduce_scatter_along_first_dim=partial(reduce, scatter=True),
        allreduce=reduce,
        symmetric_all_reduce=reduce,
    )
    # Internal quantized storage objects are not torch.Tensor instances.
    fs = dict(
        torch=NS(Tensor=(Value, Cached)),
        QuantizedTensor=env["QuantizedTensor"],
        split_tensor_into_1d_equal_chunks=lambda v, group, new_buffer: (v, group),
        gather_split_1d_tensor=lambda chunk, group: restore(chunk, group),
        safely_set_viewless_tensor_data=lambda v, data: setattr(v, "data", data),
    )

    def restore(chunk, group):
        original, source = chunk
        assert group is source
        return NS(view=lambda shape: original if original.shape == shape else None)

    env.update(
        load(
            fs, "distributed.py", ["_fsdp_targets", "_fsdp_scatter_tensors", "_fsdp_gather_tensors"]
        )
    )


def buffers(env, c):
    overlap = c.overlap
    quantized = dict(
        fprop=overlap.startswith("agF"),
        dgrad=overlap.endswith("agD") or "bulkD" in overlap,
        wgrad=c.recipe == "mx8" and overlap.endswith("agD"),
    )
    comms = {k: Buffer(c.mp, c.fp8 and v) for k, v in quantized.items()}
    env.update(
        get_ub=lambda name, fp8: comms[name.split("_")[-1]],
        using_cublasmp_backend=lambda: c.mp,
        _cublasmp_keeps_gathered_input=lambda: c.retained,
    )

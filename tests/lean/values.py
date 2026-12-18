# Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# See LICENSE for license information.

"""Trace local Linear values through the Python wrappers down to tex.generic_gemm."""

from pathlib import Path
from types import SimpleNamespace as NS

import public_linear
from abstract import B, Tensor
from symbolic import explore, render


class Extent:
    """Only equal axes and nonempty tensors are known during tracing."""

    def __eq__(self, other):
        if self is other:
            return True
        if type(other) is int and other == 0:
            return False
        raise ValueError("Shape-dependent branch in Linear")

    def __bool__(self):
        raise ValueError("Shape-dependent branch in Linear")


M, N, K = Extent(), Extent(), Extent()


class Value(Tensor):
    grad = None

    def __init__(self, shape, term):
        super().__init__(shape, B)
        self.term = term

    def is_contiguous(self):
        return True

    def numel(self):
        assert self.ndim == 1
        return self.shape[0]

    def to(self, dtype):
        if dtype == "fp32" and self.ndim == 1:
            return self
        assert dtype == self.dtype
        return self

    def clone(self):
        return Value(self.shape, self.term)

    def detach(self):
        detached = self.clone()
        detached.data = detached
        return detached

    def sum(self, dim):
        assert dim == (0,) and self.ndim == 2
        return Value(self.shape[1:], f"(db {self.term})")

    def reshape(self, *shape):
        assert self.ndim == 2 and shape in ((-1, self.shape[1]), (self.shape,))
        return self

    def copy_(self, other):
        assert self.shape == other.shape
        self.term = other.term
        return self

    def add_(self, other):
        assert self.shape == other.shape
        self.term = f"(t.adds.fusedAdd {self.term} {other.term})"
        return self

    def __add__(self, other):
        if self.ndim == 2 and other.shape == self.shape[1:]:
            result = Value(self.shape, f"(plusBias {self.term} {other.term})")
            result.external_bias = other
            return result
        assert self.shape == other.shape
        return Value(self.shape, f"({self.term} + {other.term})")


def option(tensor):
    return "none" if tensor is None else f"(some {tensor.term})"


def gemm(
    a,
    ta,
    b,
    tb,
    out,
    q,
    dtype,
    bias,
    bdtype,
    gelu,
    gelu_in,
    grad,
    workspace,
    size,
    accumulate,
    *,
    alpha,
    beta,
    C,
    comm_overlap,
    comm_type,
    extra_output,
    bulk_overlap,
):
    assert q is None and not gelu and gelu_in is None and dtype == bdtype == B
    assert comm_overlap is comm_type is extra_output is None and not bulk_overlap
    assert alpha == 1 and beta == int(bool(accumulate))
    db = None
    if ta and not tb:
        assert not grad and not accumulate and C is None and out is None
        shape = (b.shape[0], a.shape[0])
        term = f"(t.tn {a.term} {b.term} {option(bias)})"
    elif not ta and not tb:
        assert grad and bias is None and accumulate == (C is not None)
        shape = (b.shape[0], a.shape[1])
        term = f"(t.nn {a.term} {b.term} {option(C)})"
    else:
        assert not ta and tb and grad and C is None
        shape = (b.shape[1], a.shape[1])
        term = f"(t.nt {a.term} {b.term})"
        if accumulate:
            term = f"(t.adds.fusedAdd {out.term} {term})"
        if bias is not None:
            db = Value((b.shape[1],), f"(t.reduce {b.term})")
    if out is None:
        out = Value(shape, term)
    else:
        assert out.shape == shape
        out.term = term
    return out, db, None, None


def setup():
    env = public_linear.setup()
    env["Float8TensorStorage"].detach = lambda x: x
    env["torch"].zeros_like = lambda x: Value(x.shape, "0")
    env["tex"].generic_gemm = gemm

    def quantize(x, q, out=None, noop=None):
        assert noop is None
        result = env["Float8TensorStorage"](x, q) if out is None else out
        assert result.shape == x.shape
        result.term = f"(q.{q.role} {x.term})"
        return result

    def dequantize(x, dtype):
        assert dtype == x.dtype
        return Value(x.shape, x.term)

    env["Float8TensorStorage"].dequantize = dequantize
    env["tex"].quantize = quantize
    env["tex"].bgrad_quantize = lambda g, q: (
        Value(g.shape[1:], f"(t.reduce {g.term})"),
        quantize(g, q),
    )
    return env


def run(env, flags):
    c = NS(
        parallel=None,
        sequence=False,
        group=1,
        overlap="",
        fsdp_group=None,
        fsdp2=False,
        fp8_output=False,
        fp8_grad=False,
        **flags,
    )
    x = Value((M, K), "a.x")
    w = Value((N, K), "a.w")
    b = Value((N,), "a.b") if c.bias else None
    x.requires_grad = c.dx
    w.requires_grad = c.dw
    w.overwrite_main_grad = c.overwrite
    w.main_grad = Value(w.shape, "old")
    if b is not None:
        b.requires_grad = c.trainB

    def quantizer(role):
        if not c.fp8:
            return None
        q = env["Float8CurrentScalingQuantizer"]()
        q.role = role
        return q

    workspace = None
    if c.fp8 and c.known and c.present:
        workspace = env["Float8TensorStorage"](w, quantizer("weight"))
        workspace.term = "a.cached"
    layer = public_linear.module(env, c, w, b, quantizer, workspace)
    y, returned_b, returned_x, ctx = public_linear.forward(env, c, layer, x, True)
    g = Value((M, N), "a.g")
    r = Value(x.shape, "a.r") if returned_x is not None else None
    dw, dx, db, _ = env["_Linear"].backward(ctx, g, None, r)
    if c.delay:
        layer.backward_dw()
        assert layer.wgrad_store.context.empty()
    if returned_b is not None:
        assert returned_b is b and db is None and b.grad is None
        db = Value((N,), "a.h")

    def delivered(param, returned):
        if param is None or not param.requires_grad:
            assert param is None or param.grad is None
            return "none"
        assert returned is None or param.grad is None
        return option(param.grad if returned is None else returned)

    assert w.requires_grad or dw is None
    assert b is not None or db is None
    return (
        y.term,
        option(dx),
        delivered(w, dw),
        w.main_grad.term,
        delivered(b, db),
        option(layer._fp8_workspaces.get("weight")),
        option(returned_x),
        option(returned_b),
    )


def emit():
    if not __debug__:
        raise RuntimeError("The extractor requires Python assertions")
    env = setup()
    keys = (
        "dx dw bias returnB trainB fuse overwrite extra fp8 override dequant known first present "
        "save delay compiling"
    ).split()
    terms, count = explore(keys, lambda flags: run(env, flags))
    print("Linear values", count, "paths for", 2 ** len(keys), "assignments")
    fields = ("y", "dx", "dw", "main", "bias", "cache", "returnedX", "returnedB")
    body = "\n".join(f"  {k} := {render(v)}" for k, v in zip(fields, terms, strict=True))
    Path("ExtractedValues.lean").write_text(
        "import Values\n\nnamespace LinearValues\nopen TELinear Joint\n\n"
        "def extracted {m n k : ℕ} (c : Flags) (a : Inputs m n k) (old : Mat n k)\n"
        "    (t : Tex n k) (q : Quantizers m n k) : Result m n k where\n"
        + body
        + "\n\nend LinearValues\n"
    )


if __name__ == "__main__":
    emit()

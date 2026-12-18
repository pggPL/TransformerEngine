# Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# See LICENSE for license information.

"""Execute declared QKV/KV admission and the eager packed-gradient reconstruction."""

import builtins
from math import prod
from pathlib import Path
from types import SimpleNamespace as NS

from abstract import Unsupported, load
from correctness import Dim, Tensor, split
from extract import BASE
from symbolic import explore, render


def imports(name, *args, **kwargs):
    if name == "__future__":
        return builtins.__import__(name)
    assert name.rsplit(".", 1)[-1] in ("float8_tensor", "float8_tensor_storage")
    return NS(Float8Tensor=Unsupported, Float8TensorStorage=Unsupported)


def cat(parts, dim):
    sizes = [p.shape[dim] for p in parts]
    assert all(s == 1 for s in sizes)
    shape = list(parts[0].shape)
    shape[dim] = sum(sizes)
    return NS(shape=tuple(shape), method=f"(.copy {[p.index for p in parts]})")


class Grad:
    device = "gpu"
    dtype = "bf16"

    def __init__(self, **args):
        self.__dict__.update(args)

    def stride(self):
        return self.strides

    def untyped_storage(self):
        return self.storage

    def data_ptr(self):
        return id(self)

    def storage_offset(self):
        return self.offset

    def to(self, *, device, dtype):
        assert device == self.device and dtype == self.dtype
        return self

    def set_(self, storage, offset, shape, strides):
        assert offset == storage.offset and storage.index == 0
        self.shape = tuple(shape)
        self.reused = storage
        self.strides = tuple(strides)


def setup():
    torch = NS(
        compiler=NS(is_compiling=lambda: False),
        Tensor=Grad,
        cat=cat,
        split=split_adapter,
        autograd=NS(Function=object),
    )
    env = dict(
        __builtins__=dict(vars(builtins), __import__=imports),
        torch=torch,
        np=NS(prod=prod),
        QuantizedTensorStorage=Unsupported,
    )
    load(env, BASE + "dot_product_attention.py", ["_unpack_packed_qkv"])
    layer = load(env, "utils.py", ["SplitAlongDim"])["SplitAlongDim"]

    def apply(x, axis, sizes):
        ctx = NS()
        env["ctx"] = ctx
        return layer.forward(ctx, x, axis, sizes)

    layer.apply = staticmethod(apply)
    return env


def split_adapter(tensor, sizes, dim):
    return split(tensor, dim, sizes)


def admission(env, flags):
    c = NS(**flags)
    fmt = "thd" if c.thd else "bshd"
    dim = -2 if c.inner else -3
    shape = (5, 4, 8) if c.thd else (2, 5, 4, 8)

    def packed(count):
        xs = list(shape)
        xs.insert(len(shape) + dim + 1, 1 if c.wrongCount else count)
        if c.wrongRank:
            xs.insert(0, 1)
        p = Tensor(xs, "bf16", "gpu", "packed")
        if c.wrongStep:
            p.strides = (*p.strides[:-1], 2)
        return p

    q, k, v = (Tensor(shape, "bf16", "gpu", "x." + role) for role in "qkv")
    try:
        *out, layout = env["_unpack_packed_qkv"](
            packed(3) if c.qkv else None,
            packed(2) if c.kv else None,
            q if c.query else None,
            k if c.key else None,
            v if c.value else None,
            fmt,
            -1 if c.wrongAxis else dim,
            object() if c.inference else None,
        )
    except ValueError:
        return (False,)
    assert [(t.term, t.shape) for t in out] == [(t.term, t.shape) for t in (q, k, v)]
    stem = fmt[:-2] + ("h" if c.inner else "")
    end = "d" if c.inner else "hd"
    declared = stem + "3" + end if c.qkv else fmt + "_" + stem + "2" + end if c.kv else None
    assert layout == declared
    return (True,)


def reconstruct(env, flags):
    c = NS(**flags)
    count = 3 if c.qkv else 2
    dim = -2 if c.inner else -3
    lead = (5,) if c.thd else (2, 5)
    h, d, s = map(Dim, ("h", "d", "s"))
    shape = (*lead, h, d)
    axis = len(shape) + dim + 1
    packed = Tensor((*shape[:axis], count, *shape[axis:]), "bf16", "gpu", "packed")
    q = Tensor(shape, "bf16", "gpu", "x.q")
    args = (packed, None, None) if c.qkv else (None, packed, q)
    *out, _ = env["_unpack_packed_qkv"](*args, None, None, "thd" if c.thd else "bshd", dim, None)
    assert [t.term for t in out] == ["x.q", "x.k", "x.v"]
    assert all(t.shape == shape for t in out)
    strides = (*[Dim("outer") for _ in lead], Dim("head") if c.inner else s, s if c.inner else 1)
    pitch = shape[axis] * strides[axis]
    grad_stride = (*strides[:axis], pitch, *strides[axis:])
    width = d if c.inner else h * d
    grads = []
    for i in range(count):
        g = Grad(
            index=i,
            strides=grad_stride,
            shape=(*shape[:axis], 1, *shape[axis:]),
            offset=i * width,
        )
        g.storage = g if i == 0 or c.differentStorage else grads[0]
        if i and c.differentStride:
            g.strides = (Dim("other"), *grad_stride[1:])
        if c.shifted:
            g.offset = Dim("shift")
        grads.append(g)
    dx, dd, ds = env["SplitAlongDim"].backward(env["ctx"], *grads)
    assert dd is ds is None and dx.shape == packed.shape
    if isinstance(dx, Grad):
        assert dx.reused is grads[0] and dx.strides == grad_stride
        return (f"(.view {dx.strides[axis]})",)
    return (dx.method,)


def emit():
    if not __debug__:
        raise RuntimeError("The extractor requires Python assertions")
    env = setup()
    (accepted,), n = explore(
        "query key value qkv kv inference wrongAxis wrongRank wrongCount wrongStep thd inner".split(),
        lambda flags: admission(env, flags),
    )
    (joined,), m = explore(
        "qkv inner thd differentStorage differentStride shifted".split(),
        lambda flags: reconstruct(env, flags),
    )
    print("packed inputs", n, "joins", m)
    Path("ExtractedDPAPacked.lean").write_text(
        "import DPAPackedSpec\n\nnamespace PackedDPA\ndef accepts (c : Inputs) : Bool := "
        + render(accepted, lambda b: str(b).lower())
        + "\ndef join (c : Buffers) (h d s : Nat) : Join := "
        + render(joined)
        + "\nend PackedDPA\n"
    )


if __name__ == "__main__":
    emit()

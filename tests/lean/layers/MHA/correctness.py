# Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# See LICENSE for license information.

"""Trace compiled MHA and both dense SplitAlongDim backward implementations."""

import builtins
import itertools
import subprocess
import sys
from functools import cache
from math import prod
from pathlib import Path
from types import SimpleNamespace as NS

import extract as mha
from abstract import Unsupported, load
from symbolic import explore, render


def imports(name, *args, **kwargs):
    if name == "__future__":
        return builtins.__import__(name)
    assert name.rsplit(".", 1)[-1] in ("float8_tensor", "float8_tensor_storage")
    return NS(Float8Tensor=Unsupported, Float8TensorStorage=Unsupported)


def strides(shape):
    return tuple(prod(shape[i + 1 :]) for i in range(len(shape)))


class Grad:
    device = "gpu"
    dtype = "bf16"

    def __init__(self, shape=None, full=None, offset=0, tag=None):
        self.shape = shape
        self.full = full
        self.offset = offset
        self.tag = tag

    def untyped_storage(self):
        return self.full if self.full is not None else self

    def data_ptr(self):
        return id(self)

    def stride(self):
        return strides(self.untyped_storage().shape)

    def storage_offset(self):
        return self.offset

    def to(self, *, device, dtype):
        assert self.device == device and self.dtype == dtype
        return self

    def set_(self, storage, offset, shape, stride):
        assert (offset, tuple(shape), stride) == (0, storage.shape, storage.stride())
        self.shape, self.tag, self.full = tuple(shape), storage.tag, storage


def cat(parts, dim):
    shape = list(parts[0].shape)
    shape[dim] = sum(part.shape[dim] for part in parts)
    return Grad(tuple(shape), tag=tuple(part.tag for part in parts))


torch = NS(
    autograd=NS(Function=object),
    Tensor=Grad,
    split=lambda x, sizes, dim: x.split(dim, sizes),
    cat=cat,
)
env = dict(__builtins__=dict(vars(builtins), __import__=imports), torch=torch, np=NS(prod=prod))
split = load(env, "utils.py", ["SplitAlongDim"])["SplitAlongDim"]
joins = {}


@cache
def check_split(shape, dim, sizes, reuse):
    ctx = NS(split_dim=dim, split_size_or_sections=sizes)
    if isinstance(sizes, int):
        sizes = (sizes,) * (shape[dim] // sizes)
    axis = dim % len(shape)
    full = Grad(shape, tag=tuple("qkv"[-len(sizes) :]))
    parts = []
    offset = 0
    for size, name in zip(sizes, full.tag, strict=True):
        sub = (*shape[:axis], size, *shape[axis + 1 :])
        parts.append(Grad(sub, full, offset, name) if reuse else Grad(sub, tag=name))
        offset += size * full.stride()[axis]
    result, ds, dd = split.backward(ctx, *parts)
    assert ds is dd is None
    assert (result.shape, result.stride()) == (shape, strides(shape))
    assert (result.full is full) == reuse
    key = (len(sizes), reuse)
    assert joins.setdefault(key, result.tag) == result.tag


def apply(x, dim, sizes):
    ctx = NS()
    parts = split.forward(ctx, x, dim, sizes)
    for reuse in (False, True):
        s = ctx.split_size_or_sections
        check_split(x.shape, ctx.split_dim, tuple(s) if isinstance(s, list) else s, reuse)
    for i, part in enumerate(parts):
        part.source = (x.shape, dim, i)
    return parts


def select(x, dim, i):
    axis = dim % len(x.shape)
    assert axis >= len(x.leading)
    block = prod(x.shape[axis + 1 :])
    lanes = [v for j, v in enumerate(x.lanes) if j // block % x.shape[axis] == i]
    tail = x.tail[: axis - len(x.leading)] + x.shape[axis + 1 :]
    result = mha.View(x.leading, tail, lanes)
    result.source = (x.shape, dim, i)
    return result


def squeeze(x, dim):
    y = original(x, dim)
    if hasattr(x, "source"):
        y.source = x.source
    return y


def layout(x):
    shape, dim, i = x.source
    axis = dim % len(shape)
    step = strides(shape)
    return x.shape, step[:axis] + step[axis + 1 :], i * step[axis]


def unpack(qkv, kv, *args):
    out = unpack_impl(qkv, kv, *args)
    if qkv is not None or kv is not None:
        key = (kv is not None, (kv or qkv).shape, args[-2])
        meta = tuple(map(layout, out[1 if kv is not None else 0 : 3]))
        if compiling:
            assert layouts[key] == meta
        else:
            layouts[key] = meta
    return out


original = mha.View.squeeze
mha.View.squeeze = squeeze
mha.View.select = select
mha.env["SplitAlongDim"].apply = apply
unpack_impl = mha.env["_unpack_packed_qkv"]
mha.env["_unpack_packed_qkv"] = unpack
mha.env["torch"].compiler.is_compiling = lambda: compiling
layouts = {}
terms = None
for compiling in (False, True):
    for profile in itertools.product(
        ("sbhd", "bshd", "thd"), (1, 2, mha.HEADS), (None, False, True), (False, True)
    ):
        if not compiling:
            for cross in (False, True):
                mha.trace(dict.fromkeys(mha.FLAGS, False) | {"cross": cross}, *profile)
            continue
        row, _ = explore(mha.FLAGS, lambda flags: mha.trace(flags, *profile))
        assert terms is None or terms == row, profile
        terms = row

assert layouts and set(joins) == set(itertools.product((2, 3), (False, True)))
q, k, v, out = map(render, terms)
cases = []
for (size, reuse), names in sorted(joins.items()):
    args = ", ".join(("q", *names) if size == 2 else names)
    cases.append(f"  | {str(size==2).lower()}, {str(reuse).lower()} => ({args})")
Path("ExtractedMHACorrectness.lean").write_text(
    f"""import MHA

namespace MHA

def packGrad {{T : Type}} (cross reuse : Bool) (q k v : T) : T × T × T :=
  match cross, reuse with
{chr(10).join(cases)}

variable {{T : Type}} (m : Modules T) (c : Config) (a : Inputs T)

def compiledOperands : T × T × T :=
  ({q}, {k}, {v})

def compiledOutput (ctx : T) : Output T :=
  {out}

def compiled : Output T :=
  let (q, k, v) := compiledOperands m c a
  compiledOutput m c a (m.attend q k v)

end MHA
"""
)

subprocess.run([sys.executable, Path(__file__).with_name("correctness_parallel.py")], check=True)

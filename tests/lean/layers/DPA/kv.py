# Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# See LICENSE for license information.

"""Trace attention registrations and interpret ATen output allocations independently."""

import ast
import re
from pathlib import Path
from types import SimpleNamespace as NS

from abstract import ROOT, load

DPA = "attention/dot_product_attention/"
COPY = "te_kv_cache::copy_to_kv_cache"
PACK, UNPACK = "convert_bshd_to_thd", "convert_thd_to_bshd"
FWD, BWD = "fa_prepare_fwd", "fa_prepare_bwd"


class Dim(str):
    def __rmul__(self, value):
        return Dim(f"({value} * {self})")

    def __sub__(self, value):
        return Dim(f"({self} - {value})")

    def __mod__(self, value):
        assert self == "(3 * d.width)" and value == 3
        return 0

    def __floordiv__(self, value):
        return Dim(f"({self} / {value})")


def seq(xs):
    return "[" + ", ".join(map(str, xs)) + "]"


class Tensor:
    def __init__(self, shape, dtype="(.data d.dtype)", device="d.input", contiguous=True):
        self.shape = tuple(shape)
        self.dtype = dtype
        self.device = device
        self.dense = contiguous
        self.strides = None
        self.offset = 0

    def size(self, axis=None):
        return self.shape if axis is None else self.shape[axis]

    def is_contiguous(self):
        return self.dense

    def contiguous(self):
        return self if self.dense else self.new_empty(self.shape)

    def new_empty(self, shape):
        return Tensor(shape, self.dtype, self.device)

    def __str__(self):
        layout = f"dense {seq(self.shape)}"
        if self.strides:
            layout = f"⟨{seq(self.shape)}, contiguousStrides {seq(self.strides)}⟩"
        return f"⟨{layout}, {self.dtype}, {self.device}, {self.offset}⟩"


def split(x, size, dim):
    assert x.dense and dim in (0, -1)
    if dim == 0:
        assert x.shape[0] == 3 and size == 1
        shape = (size, *x.shape[1:])
        jump = f"{seq(x.shape[1:])}.prod"
    else:
        assert x.shape[-1] == "(3 * d.width)"
        shape = (*x.shape[:-1], size)
        jump = size
    views = []
    for i in range(3):
        part = Tensor(shape, x.dtype, x.device, contiguous=dim == 0)
        if dim != 0:
            part.strides = x.shape
        part.offset = f"{i} * {jump}"
        views.append(part)
    return views


def squeeze(x, dim):
    assert dim == 0 and x.shape[0] == 1 and x.dense
    out = Tensor(x.shape[1:], x.dtype, x.device)
    out.offset = x.offset
    return out


class Native:
    def __init__(self):
        self.cpp = (ROOT / "csrc/extensions/attention.cpp").read_text()
        self.writes = []

    def body(self, name):
        pattern = r"^(?:at::Tensor|void) " + name + r"\(([^)]*)\) \{(.*?)^\}"
        (result,) = re.findall(pattern, self.cpp, re.M | re.S)
        args, body = result
        return [arg.split()[-1] for arg in args.split(",")], body

    def copy_to_kv_cache(self, *args):
        names, body = self.body("copy_to_kv_cache")
        actual = dict(zip(names, args, strict=True))
        assert actual["qkv_format"] in (1, 2, 3)
        (call,) = re.findall(r"nvte_copy_to_kv_cache\((.*?)at::cuda::", body, re.S)
        operands = re.findall(r"te_(\w+)\.data\(\)", call)
        assert operands == names[:7] and actual == self.expected
        self.writes = [actual[name] for name in operands[2:4]]

    def __getattr__(self, name):
        assert name in (PACK, UNPACK, FWD, BWD)
        names, body = self.body(name)
        (dims,) = re.findall(r"std::vector<int64_t> shape = \{([^}]+)\};", body)
        ((out, dtype_src),) = re.findall(
            r"at::Tensor (\w+) = at::(?:empty|zeros)\(shape, at::CUDA\((\w+)\.scalar_type\(\)\)\);",
            body,
        )
        assert f"return {out};" in body

        def invoke(*args):
            env = dict(zip(names, args, strict=True))
            if name in (PACK, UNPACK):
                assert env["tensor"].dense and env["cu_seqlens"] is self.cu
            if name == FWD:
                assert args[0] is self.query
            if name == BWD:
                assert args == self.grads and all(t.dense for t in args)
            for var, tensor, axis in re.findall(r"int (\w+) = (\w+)\.size\((\d+)\);", body):
                env[var] = env[tensor].size(int(axis))

            def dim(text):
                if text in env:
                    return env[text]
                if text.isdecimal():
                    return int(text)
                if text.startswith("3 * "):
                    return 3 * dim(text[4:])
                tensor, axis = re.fullmatch(r"(\w+)\.size\((\d+)\)", text).groups()
                return env[tensor].size(int(axis))

            return Tensor(
                [dim(v.strip()) for v in dims.split(",")], env[dtype_src].dtype, "d.current"
            )

        return invoke


class Op:
    def __init__(self, real, mutated):
        self.real, self.mutated = real, mutated
        self.fake = self.setup = self.backward = None

    def register_fake(self, fake):
        self.fake = fake
        return fake

    def register_autograd(self, backward, setup_context):
        self.backward, self.setup = backward, setup_context

    def __call__(self, *args):
        self.inputs = args
        return (self.fake if self.use_fake else self.real)(*args)


def registrations():
    ops = {}

    def custom_op(name, *, mutates_args, device_types=None):
        assert device_types in (None, "cuda") and name not in ops

        def register(fn):
            ops[name] = Op(fn, mutates_args)
            return ops[name]

        return register

    torch = NS(
        library=NS(custom_op=custom_op),
        empty=Tensor,
        squeeze=squeeze,
        split=split,
        autograd=NS(Function=object),
    )
    native = Native()
    env = dict(torch=torch, tex=native, QKVFormat=dict(bshd=1, sbhd=2, thd=3))
    file = ROOT / "attention/custom_ops.py"
    tree = ast.parse(file.read_text())
    tree.body = [n for n in tree.body if isinstance(n, (ast.Assign, ast.FunctionDef))]
    torch.Tensor = Tensor
    exec(compile(tree, str(file), "exec"), env)
    load(env, "utils.py", ["ensure_divisibility", "divide", "split_tensor_along_dim"])
    load(env, DPA + "backends.py", ["_PrepareQKVForFA"])
    file = ROOT / DPA / "utils.py"
    names = ("_convert_thd_to_bshd", "_convert_bshd_to_thd")
    nodes = ast.parse(file.read_text()).body
    helper = [
        n
        for n in nodes
        if isinstance(n, ast.FunctionDef)
        and n.name.startswith(names)
        or isinstance(n, ast.Expr)
        and isinstance(n.value, ast.Call)
        and ast.unparse(n.value.func).startswith(names)
    ]
    exec(compile(ast.Module(helper, []), str(file), "exec"), env)
    load(env, DPA + "utils.py", ["ConvertTHDtoBSHD", "ConvertBSHDtoTHD"])
    torch.ops = NS(
        te_attention=NS(
            **{
                key.split("::")[1]: op
                for key, op in ops.items()
                if key.startswith("te_attention::")
            }
        )
    )
    assert set(ops) == {COPY} | {"te_kv_cache::" + key for key in (PACK, UNPACK)} | {
        "te_attention::" + key for key in (PACK, UNPACK, FWD, BWD)
    }
    for key, op in ops.items():
        assert op.fake and (not op.mutated or key == COPY)
        assert bool(op.setup and op.backward) == (
            key in ("te_attention::" + PACK, "te_attention::" + UNPACK)
        )
    return env, ops


def optional(t):
    return "none" if t is None else f"(some {t})"


def conversion(op, apply, x, cu, last, strided):
    y = apply(x, cu, last)
    ctx = NS()
    ctx.save_for_backward = lambda *xs: setattr(ctx, "saved_tensors", xs)
    op.setup(ctx, op.inputs, y)
    assert ctx.saved_tensors == (cu,)
    sizes = [
        getattr(ctx, key) for key in ("num_tokens", "batch_size", "max_seqlen") if hasattr(ctx, key)
    ]
    gradients = op.backward(ctx, Tensor(y.shape, contiguous=not strided))
    return f"⟨{y}, {seq(ctx.saved_tensors)}, {seq(sizes)}, {seq(map(optional, gradients))}⟩"


def trace(env, ops, fake, strided):
    for op in ops.values():
        op.use_fake = fake
    native = env["tex"]
    b, s, t, heads, width = map(Dim, ("d.b", "d.s", "d.t", "d.heads", "d.width"))
    cu = native.cu = Tensor([Dim("(d.b + 1)")], ".i32")
    packed, padded = (t, heads, width), (b, s, heads, width)
    record = {}
    copy = ops[COPY]
    writes = [] if fake else None
    for fmt in env["QKV_FORMAT_VALUE"].values():
        for nonpaged in (True, False):
            args = (*range(7), fmt, b, "ctx", s, "pages", nonpaged)
            native.expected = dict(zip(native.body("copy_to_kv_cache")[0], args, strict=True))
            native.writes = []
            result = optional(copy(*args))
            assert record.setdefault("copy", result) == result
            if writes is None:
                writes = native.writes
            assert native.writes == writes
    record["pack"] = env[PACK](Tensor(padded), cu, t)
    record["unpack"] = env[UNPACK](Tensor(packed), cu, b, s)
    record["toPadded"] = conversion(
        ops["te_attention::" + UNPACK],
        env["ConvertTHDtoBSHD"].apply,
        Tensor(packed, contiguous=not strided),
        cu,
        s,
        strided,
    )
    record["toPacked"] = conversion(
        ops["te_attention::" + PACK],
        env["ConvertBSHDtoTHD"].apply,
        Tensor(padded, contiguous=not strided),
        cu,
        t,
        strided,
    )
    native.query = Tensor((s, b, heads, width), contiguous=False)
    native.grads = tuple(Tensor(padded) for _ in range(3))
    record["fwd"] = env[FWD](native.query)
    record["bwd"] = env[BWD](*native.grads)
    layer = env["_PrepareQKVForFA"]
    ctx = NS()
    key, value = (Tensor(native.query.shape, contiguous=False) for _ in range(2))
    record["split"] = seq(layer.forward(ctx, native.query, key, value))
    record["gradViews"] = seq(layer.backward(ctx, *native.grads))
    assert not vars(ctx)
    return {k: str(v) for k, v in record.items()}, native.writes


def main():
    env, ops = registrations()
    lines = ["import AttentionKVSpec", "namespace AttentionKV", "open LinearMeta"]
    for fake, tag in [(False, "real"), (True, "fake")]:
        result, writes = trace(env, ops, fake, False)
        assert trace(env, ops, fake, True) == (result, writes)
        if not fake:
            names = list(ops[COPY].real.__annotations__)[:-1]
            declared = [names.index(k) for k in ops[COPY].mutated]
            lines.append(f"def declared : List Nat := {seq(declared)}")
            lines.append(f"def written : List Nat := {seq(writes)}")
        lines.append(f"def {tag} (d : Dims) : Report where")
        lines.extend(f"  {field} := {value}" for field, value in result.items())
    lines.append("end AttentionKV")
    Path("ExtractedAttentionKV.lean").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()

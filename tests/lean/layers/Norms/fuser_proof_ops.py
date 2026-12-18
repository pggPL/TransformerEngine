# Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# See LICENSE for license information.

"""Execute the ops custom-op registration with a recording torch.library dispatcher."""

import ast
import copy
import dataclasses
import math
import types
import typing
from enum import Enum
from types import SimpleNamespace as NS

from abstract import B, F, ROOT, discard, load
from layers.Norms.fuser import Value, context, setup
from symbolic import check_concrete, explore, render


class Dim(str):
    def __mul__(self, other):
        return self if other == 1 else Dim(f"{self} * {other}")

    __rmul__ = __mul__


class Device(str):
    active = "cpu"

    @property
    def type(self):
        return str(self)

    def __enter__(self):
        self.previous, Device.active = Device.active, self

    def __exit__(self, *exc):
        Device.active = self.previous


def strides(shape):
    return tuple(math.prod(shape[i + 1 :]) for i in range(len(shape)))


class Plain(Value):
    def __init__(self, shape, dtype, device="cuda", token=None):
        super().__init__(shape, dtype, token or object())
        self.device = Device(device)
        self.requires_grad = False
        self.cleared = False
        self.stride = strides(shape)

    def numel(self):
        return math.prod(self.shape)

    def to(self, dtype):
        return self if self.dtype == dtype else Plain(self.shape, dtype, self.device)

    def view(self, shape):
        if shape[0] == -1:
            shape = (Dim("d.s * d.k"), shape[-1])
        assert self.numel() == math.prod(shape)
        return Plain(shape, self.dtype, self.device, self.term)

    def clear(self):
        self.cleared = True

    def float(self):
        return self.to(F)

    def pow(self, p):
        assert p == 2 and self.dtype == F
        return Plain(self.shape, F)

    def sum(self, *, dim, keepdim):
        assert dim == -1 and keepdim and self.dtype == F
        return Plain((*self.shape[:-1], 1), F)

    def __add__(self, eps):
        assert isinstance(eps, float)
        return Plain(self.shape, self.dtype)

    def __mul__(self, other):
        assert self.shape[:-1] == other.shape[:-1] and self.dtype == other.dtype == F
        assert self.shape == other.shape or 1 in (self.shape[-1], other.shape[-1])
        return Plain(other.shape if self.shape[-1] == 1 else self.shape, F)

    __sub__ = __truediv__ = __mul__


class Weight(Plain):
    def __init__(self, tensor):
        super().__init__(tensor.shape, tensor.dtype)
        self.requires_grad = True


class Storage:
    @staticmethod
    def __tensor_unflatten__(inner, meta, outer, stride):
        assert tuple(inner) == ("data", "scale")
        assert inner["data"].shape == outer and stride == strides(outer)
        return Packed(outer, meta["dtype"], inner["data"], inner["scale"]).requires_grad_(
            meta["requires_grad"]
        )


class Packed(Plain, Storage):
    _quantizer = object()

    def __init__(self, shape, dtype, data=None, scale=None):
        super().__init__(shape, dtype)
        self.data = data or Plain(shape, "u8")
        self.scale = scale or Plain((1,), F)
        self.term = self.data.term

    def __tensor_flatten__(self):
        return ("data", "scale"), {"dtype": self.dtype, "requires_grad": self.requires_grad}

    def dequantize(self, dtype=None):
        return Plain(self.shape, dtype or self.dtype, self.device)


def flatten(tree):
    if not isinstance(tree, (list, tuple)):
        return [tree], None
    leaves, structure = [], []
    for child in tree:
        values, spec = flatten(child)
        leaves.extend(values)
        structure.append(spec)
    return leaves, (type(tree), structure)


def unflatten(values, spec):
    it = iter(values)

    def rebuild(node):
        if node is None:
            return next(it)
        cls, items = node
        return cls(rebuild(k) for k in items)

    result = rebuild(spec)
    assert not list(it)
    return result


class Registered:
    def __init__(self, env, name, impl, *, mutates_args, schema, tags):
        assert not mutates_args and schema.endswith(" -> Tensor[]") and not tags
        self.env = env
        self.name = name.split("::")[-1]
        self.impl = impl
        self.default = self._opoverload = self
        setattr(env["namespace"], self.name, self)

    def register_fake(self, fake):
        self.fake = fake

    def register_torch_dispatch(self, cls, rule):
        assert cls is Packed
        self.rule = rule

    def __call__(self, *args):
        if any(isinstance(x, Packed) for x in args):
            return self.rule(None, None, None, args, {})
        result = (self.fake if self.env["fake"] else self.impl)(*args)
        if self.name.endswith("_base"):
            assert all(t.device.type == "cuda" for t in result)
            self.env["payloads"].append(result)
        return result


def tracked_registration(env):
    register = env["register_custom_op"]

    def install(*, op_name, arg_type, impl, fake_impl):
        events = []

        def watch(fn, fake):
            def invoke(decoded):
                result = fn(decoded)
                events.append((fake, decoded, result))
                return result

            return invoke

        op = register(
            op_name=op_name,
            arg_type=arg_type,
            impl=watch(impl, False),
            fake_impl=watch(fake_impl, True),
        )
        assert op is not None

        def checked(args):
            events.clear()
            result = op(args)
            assert [fake for fake, _, _ in events] == [True, env["fake"]]
            for fake, decoded, output in events:
                assert type(decoded) is type(args) is arg_type
                for field in dataclasses.fields(args):
                    a, b = getattr(args, field.name), getattr(decoded, field.name)
                    if not isinstance(a, Plain):
                        assert a == b
                        continue
                    assert (a.shape, a.dtype, a.device, a.requires_grad) == (
                        b.shape,
                        b.dtype,
                        b.device,
                        b.requires_grad,
                    )
                    if fake:
                        assert isinstance(b, env["TensorSpec"]) and b.is_quantized == isinstance(
                            a, Packed
                        )
                    elif isinstance(a, Packed):
                        assert b.data is a.data and b.scale is a.scale
                    else:
                        assert a is b
                if not fake:
                    values, structure = flatten(result)
                    original, source = flatten(output)
                    assert structure == source
                    for a, b in zip(values, original, strict=True):
                        if isinstance(a, Storage):
                            assert a == b
                        else:
                            assert a is b
            return result

        return checked

    return install


def registered(name, file):
    env = setup()
    torch = env["torch"]
    torch.dtype = str
    torch.device = Device
    torch.Size = tuple
    torch.float32 = F
    torch.complex32 = "complex32"
    torch.nn.Parameter = Weight
    torch.empty = lambda shape, dtype, device=None: Plain(
        (shape,) if isinstance(shape, int) else shape, dtype, device or Device.active
    )
    torch.fx = NS(node=NS(has_side_effect=discard))
    torch.library = NS(custom_op=lambda *args, **kw: Registered(env, *args, **kw))
    namespace = NS()
    torch.ops = NS(transformer_engine_compile=namespace)
    env.update(
        namespace=namespace,
        warn_compile_eager_fallback=discard,
        _types=types,
        _copy=copy,
        Enum=Enum,
        field=env["dataclasses"].field,
        Quantizer=type("Quantizer", (), {}),
        QuantizedTensorStorage=Storage,
        _OPAQUE_VALUE_BUNDLE_TYPE_NAME="bundle",
        _PROCESS_GROUP_TYPE=None,
        _is_opaque_constant_type=None,
        _quantized_tensor_passthrough_ops=set(),
        tree_flatten=flatten,
        tree_unflatten=unflatten,
        make_contiguous_strides_for=strides,
        get_type_hints=lambda cls: typing.get_type_hints(cls, globalns=env),
        _all_quantized_tensor_subclasses=lambda: [Packed],
        **{k: getattr(typing, k) for k in ("Any", "Optional", "Union", "get_origin", "get_args")},
    )
    load(env, "utils.py", ["clear_tensor_data"])
    load(env, "dynamo/tensor_spec.py", ["TensorSpec", "to_tensor_spec"])
    source = "dynamo/custom_op.py"
    nodes = ast.parse((ROOT / source).read_text()).body
    constants = [n for n in nodes if isinstance(n, ast.Assign)]
    exec(compile(ast.Module(constants, []), source, "exec"), env)
    names = [
        n.name
        for n in nodes
        if isinstance(n, (ast.ClassDef, ast.FunctionDef))
        and n.name != "_all_quantized_tensor_subclasses"
    ]
    load(env, source, names)
    env["register_custom_op"] = tracked_registration(env)
    load(env, f"ops/basic/{file}.py", [name, name + "FwdArgs", name + "BwdArgs"])
    env["basic"] = env[name]
    if name != "L2Normalization":
        env[f"_{name}Op"] = env[name]
        load(env, f"module/{name.lower()}.py", [name])
    assert all(env[name].compile_ops)
    return env


def slot(tensor, x, grad):
    if tensor is None:
        return ".absent"
    assert tensor.device.type == "cuda" and tensor.stride == strides(tensor.shape)
    if tensor.term is x.term:
        assert tensor.shape == x.shape and tensor.dtype == x.dtype
        return "(.alias .inp)"
    assert tensor.term is not grad.term and tensor.dtype in (F, B)
    shape = ", ".join(map(str, tensor.shape))
    return f"(.plain (dense [{shape}]) .{tensor.dtype} d.device)"


def observe(env, op, path, bits, shape, input_dtype, requests=None):
    train = bool(bits["train"])
    compiled = path != "eager"
    custom_fwd = compiled and path != "fallback" and not path.endswith("Bwd")
    custom_bwd = compiled and path != "fallback" and not path.endswith("Fwd")
    op.compile_ops = (
        op.compile_ops[0] if custom_fwd else None,
        op.compile_ops[1] if custom_bwd else None,
    )
    env.update(fake=path.startswith("fake"), payloads=[])
    enabled, inp = (train, True) if requests is None else requests
    function, ctx = context(env, enabled, compiled, bool(bits.get("amp", False)))
    x = (Packed if bits["inputQ"] else Plain)(shape, input_dtype).requires_grad_(inp)
    y = op.forward(x)
    if requests is not None:
        assert train == (enabled and ctx.basic_op_ctxs[0].requires_grad)
        if enabled:
            assert ctx.use_custom_ops == (train and custom_bwd)
        if not compiled:
            assert y.requires_grad == train
    g = (Packed if bits["gradQ"] else Plain)(shape, y.dtype)
    saved = getattr(ctx, "saved_tensors", ())
    assert len(env["payloads"]) == int(custom_fwd)
    if custom_fwd:
        payload = env["payloads"][0]
        assert payload[0] is y and len(payload) == 1 + len(saved)
        for t, original in zip(payload[1:], saved, strict=True):
            if t.dtype == "complex32":
                assert t.numel() == 0 and original is x
            else:
                assert t is original
    dx = None
    params = {}
    ctx_dtype = None
    if train:
        assert ctx.use_custom_ops == custom_bwd
        ctx_dtype = getattr(ctx.basic_op_ctxs[0], "dtype", None)
        dx, *tail = function.backward(ctx, g)
        assert tail[:4] == [None] * 4 and ctx.tensor_objects is None
        params = dict(zip(op.params, tail[4:], strict=True))
        assert len(env["payloads"]) == int(custom_fwd) + int(custom_bwd)
        if custom_bwd:
            assert all(a is b for a, b in zip(env["payloads"][-1], [dx, *tail[4:]], strict=True))
    assert not any(t.cleared for t in [x, y, g, *op.parameters()])
    outputs = [y, *saved, dx, *params.values()]
    fresh = [t.term for t in outputs if t is not None and t.term is not x.term]
    assert len(fresh) == len(set(fresh)) and all(t.term not in fresh for t in op.parameters())
    saved_x, mean, inv = None, None, None
    if train:
        saved_x, *means, inv = saved
        if means:
            (mean,) = means
    tensors = (y, saved_x, mean, inv, dx, params.get("weight"), params.get("bias"))
    clears = sum(t.cleared for t in saved)
    return (
        *[slot(t, x, g) for t in tensors],
        "none" if ctx_dtype is None else f"(some .{ctx_dtype})",
        str(clears),
    )


def admission(ops):
    guards = "compiling badKw quantized strided badShape".split()

    def pack(env, op, bits, short):
        context(env, True, bool(bits["compiling"]))
        shape = (5,) if short else (2, 5, 6)
        if not bits["badShape"]:
            shape = (2, 5, 7)
        x = (Packed if bits["quantized"] else Plain)(shape, F)
        x.is_contiguous = lambda: not bits["strided"]
        try:
            args = op.pack_forward_args(
                [NS(requires_grad=True)],
                x,
                basic_op_kwargs=[{"kw": 1} if bits["badKw"] else {}],
                next_op_input_quantizer=None,
            )
        except ValueError:
            return ".valueError"
        except RuntimeError:
            return ".runtimeError"
        assert args.input_ is x and args.requires_grad
        return ".ok"

    def run(bits):
        outcomes = {pack(env, op, bits, short) for env, op in ops for short in (False, True)}
        assert len(outcomes) == 1
        return (outcomes.pop(),)

    terms, _ = explore(guards, run)
    check_concrete(guards, run, terms, None)
    term = render(terms[0]).replace("c.", "")
    binders = " ".join(k if k in term else "_" + k for k in guards)
    return f"""
inductive Admission where
  | ok | valueError | runtimeError

def admitted ({binders} : Bool) : Admission :=
  {term}
"""


def reports(namespace, keys, run, ops):
    keys = keys.split()
    header = f"""-- Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
--
-- See LICENSE for license information.

import Fuser
import Metadata
namespace {namespace}
open LinearMeta

structure Flags where
"""
    header += "".join(f"  {k} : Bool\n" for k in keys)
    header += """
structure Observed where
  out : Slot
  savedX : Slot
  mean : Slot
  inv : Slot
  dx : Slot
  dw : Slot
  db : Slot
  ctxDType : Option DType
  cleared : Nat
"""
    for path in ("eager", "real", "fake", "realFwd", "fakeFwd", "realBwd", "fakeBwd", "fallback"):

        def replay(bits, side=path):
            return run(bits, side)

        terms, _ = explore(keys, replay)
        check_concrete(keys, replay, terms, None)
        args = ",\n   ".join(map(render, terms))
        header += f"\ndef {path} (c : Flags) (d : Dims) : Observed :=\n  ⟨{args}⟩\n"
    return (
        header
        + admission(ops)
        + f"""
def execute (compiling fwd bwd fakeSide : Bool) (c : Flags) (d : Dims) : Observed :=
  if compiling then
    TEFuser.run fwd
      (TEFuser.run bwd (fallback c d) (if fakeSide then fakeBwd c d else realBwd c d))
      (TEFuser.run bwd (if fakeSide then fakeFwd c d else realFwd c d)
        (if fakeSide then fake c d else real c d))
  else eager c d

end {namespace}
"""
    )

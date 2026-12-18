# Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# See LICENSE for license information.

"""Check split leaf writes and the internal main_grad lookup in Linear and LayerNormLinear."""

from pathlib import Path
from types import SimpleNamespace as NS

from abstract import B, load
from layers.NormLinear import check_admission as public
from layers.NormLinear import correctness as layer
from layers.Linear.memory_support import environment
from symbolic import explore, render
from values import Value
import constructor

FLAGS = "norm fp8 split copied left right fuse delay first prior".split()


class Leaf(Value):
    def __init__(self, rows, start, train, prior):
        super().__init__((rows, 16), "a.w")
        self.requires_grad = train
        self.main_grad = Value(self.shape, "old")
        self.start = start
        if prior:
            self.grad = Slice(self.shape, "beforeR" if start else "beforeL")

    def size(self, dim=None):
        return self.shape if dim is None else self.shape[dim]

    def stride(self):
        return (16, 1)

    def element_size(self):
        return 2

    def data_ptr(self):
        return self.start * 32

    def untyped_storage(self):
        return NS(nbytes=lambda: self.size(0) * 32 if self.copied else 16 * 32)

    def as_strided(self, shape, strides):
        assert self.start == 0 and strides == self.stride() and shape == [16, 16]
        self.alias = True
        return Value(tuple(shape), "a.w")


class Slice(Value):
    def add_(self, other):
        assert self.shape == other.shape
        self.term = f"({self.term} + {other.term})"
        return self


def slices(grad, groups, dim):
    assert grad.shape == (16, 16) and sum(groups) == 16 and dim == 0
    parts = []
    pos = 0
    for rows in groups:
        parts.append(range_of(grad, (slice(pos, pos + rows), slice(None))))
        pos += rows
    return tuple(parts)


def range_of(grad, key):
    rows, cols = key
    assert cols == slice(None) and rows.step is None and grad.shape == (16, 16)
    return Slice((rows.stop - rows.start, 16), f"(cut {rows.start} {rows.stop} {grad.term})")


def setup(norm):
    if norm:
        env, scope = public.setup()
    else:
        env = environment(False)
        scope = constructor.constructor(env)
        scope["mp"] = False
        scope["Linear"] = type("Both", (scope["Linear"], env["Linear"]), {})
    torch = env["torch"]
    torch.autograd = NS(Function=object)
    env["is_in_onnx_export_mode"] = lambda: False
    load(env, "module/_common.py", ["noop_cat", "_NoopCatFunc"])
    return env, scope


def run(layers, normalized, flags):
    norm = bool(flags["norm"])
    env, scope = layers[norm]
    settings = dict(flags, dx=True, dw=flags["left"] or (flags["split"] and flags["right"]))
    c, template, x = layer.configure(env, settings)
    if norm:
        model = public.construct(
            scope, public.request(dict(flags, unaligned=True, delay=bool(c.delay)))
        )
    else:
        model = scope["Linear"](
            16,
            16,
            bias=False,
            device="cuda",
            params_dtype=B,
            parameters_split=dict(left=7, right=9) if c.split else None,
            delay_wgrad_compute=bool(c.delay),
            fuse_wgrad_accumulation=c.fuse,
        )
    for name in (
        "fp8 fp8_calibration activation_dtype fsdp_group is_fsdp2 quantizers"
        " _fp8_workspaces is_debug_iter prepare_forward end_forward"
        " _warn_missing_output_quantizer_role _enable_weight_preswizzle"
        " _trigger_wgrad_accumulation_and_reduce_hooks"
    ).split():
        setattr(model, name, getattr(template, name))
    if norm:
        model.layer_norm_weight = template.layer_norm_weight
        model.layer_norm_bias = template.layer_norm_bias
    parts = []
    offset = 0
    assert model.weight_names == (["left_weight", "right_weight"] if c.split else ["weight"])
    for name, rows in zip(model.weight_names, model.parameter_split_sizes, strict=True):
        part = Leaf(rows, offset, c.right if parts else c.left, c.prior)
        part.copied = c.copied
        parts.append(part)
        offset += rows
        setattr(model, name, part)
    assert offset == 16
    setattr(model, model.bias_names[0], Value((0,), "absent"))
    cat = env["_NoopCatFunc"]
    context = NS()
    torch = env["torch"]

    def copy(tensors, dim):
        assert dim == 0 and all(t is p for t, p in zip(tensors, parts, strict=True))
        return Value((16, 16), "a.w")

    def concatenate(dim, *tensors):
        assert all(t is p for t, p in zip(tensors, parts, strict=True))
        result = cat.forward(context, dim, *tensors)
        result.requires_grad = any(p.requires_grad for p in tensors)
        context.output = result
        return result

    torch.cat = copy
    cat.apply = concatenate
    ctx = NS()
    ctx.save_for_backward = lambda *xs: setattr(ctx, "saved_tensors", xs)
    eager = env["_LayerNormLinear" if norm else "_Linear"]

    def apply(*args):
        weight = args[3 if norm else 0]
        assert weight is (context.output if c.split else parts[0])
        torch.is_grad_enabled = lambda: False
        return eager.forward(ctx, *args)

    eager.apply = apply
    model.forward(x, bool(c.first))
    g = Value((layer.M, 16), "a.g")
    alias = layer.boolean(not c.split or getattr(parts[0], "alias", False))
    if norm:
        normalized.add(c.nf)
    try:
        if norm:
            _, _, _, dw, _, _ = eager.backward(ctx, g, None, None, None)
        else:
            dw, _, _, _ = eager.backward(ctx, g, None, None)
    except AttributeError as exc:
        if exc.name != "main_grad" or exc.obj is not context.output:
            raise
        return (alias, "true", "none", "none", "old", "false")
    queued = c.delay and not model.wgrad_store.context.empty()
    if c.delay:
        model.backward_dw()
        assert model.wgrad_store.context.empty()
    if dw is not None:
        if c.split:
            null, *grads = cat.backward(context, dw)
            assert null is None
        else:
            grads = [dw]
        for p, grad in zip(parts, grads, strict=True):
            if p.requires_grad:
                if p.grad is None:
                    p.grad = grad
                else:
                    p.grad.add_(grad)

    def found(part):
        if part.grad is None:
            return "none"
        return f"(some {part.grad.term})"

    return (
        alias,
        "false",
        found(parts[0]),
        found(parts[1]) if c.split else "none",
        parts[0].main_grad.term,
        layer.boolean(queued),
    )


def emit():
    if not __debug__:
        raise RuntimeError("The extractor requires Python assertions")
    Value.dim = lambda t: t.ndim
    Value.split = slices
    Value.__getitem__ = range_of
    layer.N = layer.K = 16
    layers = {n: setup(n) for n in (False, True)}
    lines = [
        "import NormLinearSplitSpec",
        "namespace NormLinearSplit",
        "open NormLinear NormLinearChecked Joint",
    ]
    normalized = set()
    terms, count = explore(FLAGS, lambda c: run(layers, normalized, c))
    print("Linear and LayerNormLinear split", count, "paths")
    (norm_value,) = normalized
    body = ",\n   ".join(map(render, terms))
    lines.append(
        "def actual {m : ℕ} (u : Norm m 16) (t : Tex 16 16) (q : Quant m 16 16) "
        "(c : Request) (a : Inputs m 16 16) (old beforeL beforeR : Matrix16) : Outcome :=\n"
        f"  let nf := {norm_value}\n"
        f"  ⟨{body}⟩"
    )
    lines.append("end NormLinearSplit")
    Path("ExtractedNormLinearSplit.lean").write_text("\n\n".join(lines) + "\n")


if __name__ == "__main__":
    emit()

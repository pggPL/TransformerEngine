# Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# See LICENSE for license information.

"""Extract public normalization admission, setup and demand for gradients."""

from itertools import product
from pathlib import Path
from types import SimpleNamespace as NS

from abstract import B, F, discard, load
from layers.Norms.correctness import setup
from layers.Norms.fuser import context
from layers.Norms.fuser_proof_ops import Device, Dim, Packed, Plain
from symbolic import check_concrete, explore, render


class Allocation(Device):
    def __new__(cls, name, index=None):
        value = super().__new__(cls, name)
        value.index = index
        return value


class Parameter(Plain):
    def __init__(self, tensor):
        super().__init__(tensor.shape, tensor.dtype, tensor.device)
        self.requires_grad = True


def public(name, file):
    env = setup(name, file)
    env["warnings"] = NS(warn=discard)
    torch = env["torch"]
    torch.device = Allocation
    torch.get_default_device = lambda: Allocation("cpu")
    torch.cuda = NS(current_device=lambda: 0)
    torch.get_default_dtype = lambda: F
    torch.empty_like = lambda t, device: Plain(t.shape, t.dtype, device)
    torch.nn.Parameter = Parameter
    torch.nn.init.ones_ = lambda w: setattr(w, "initial", 1)
    torch.nn.init.zeros_ = lambda w: setattr(w, "initial", 0)
    load(env, "utils.py", ["canonicalize_device", "canonicalize_dtype", "devices_match"])
    env["wrapper"] = env[name]
    return env


def construction(env, bits):
    c = NS(**bits)
    cls = env["wrapper"] if c.wrapper else env["basic"]
    kwargs = {}
    if c.shape:
        kwargs["normalized_shape"] = (5, 7)
    if c.hidden:
        kwargs["hidden_size"] = 7
    if c.dtype:
        kwargs["dtype"] = "fp16"
    if c.paramsDtype:
        kwargs["params_dtype"] = B
    if c.sequence:
        kwargs["sequence_parallel"] = True
    try:
        op = cls(**kwargs)
    except (RuntimeError, TypeError):
        return "false"
    assert op.weight.shape == ((5, 7) if c.shape else (7,))
    assert op.eps == 1e-5 and op.zero_centered_gamma is False
    expected = "fp16" if c.dtype else B if c.paramsDtype else F
    for p in op.parameters():
        assert p.dtype == expected and p.requires_grad
        assert getattr(p, "sequence_parallel", None) == (True if c.sequence else None)
    return "true"


def invoke(env, cls, bits):
    c = NS(**bits)
    context(env, False, bool(c.compile))
    env.update(payloads=[], fake=False)
    op = cls(7, device="meta" if c.metaDevice else "cuda")
    if c.reset:
        op.reset_parameters()
        op.params = {key: getattr(op, key) for key in op.params}
    x = (Packed if c.quantized else Plain)((2, 3, 9 if c.mismatch else 7), F)
    x.is_contiguous = lambda: not c.strided
    x.contiguous = lambda: Plain(x.shape, x.dtype)
    try:
        y = op.forward(x, *([x] if c.extra else []), **({"kw": 1} if c.keyword else {}))
    except (RuntimeError, ValueError):
        return "false"
    assert y.shape == x.shape and y.dtype == F
    return "true"


def gradients(env, bits, side, wrapper):
    c = NS(**bits)
    compiled = side != "eager"
    env.update(fake=side == "fake", payloads=[])
    fn, ctx = context(env, bool(c.enabled), compiled)
    cls = env["wrapper"] if wrapper else env["basic"]
    shape = (Dim("d.s"), Dim("d.k"), Dim("d.n"))
    op = cls(shape[-1:])
    op.weight.requires_grad_(bool(c.weight))
    if c.layer:
        op.bias.requires_grad_(bool(c.bias))
    x = Plain(shape, F).requires_grad_(bool(c.inp))
    y = op.forward(x)
    active = bool(c.enabled) and ctx.basic_op_ctxs[0].requires_grad
    saved = len(getattr(ctx, "saved_tensors", ()))
    if c.enabled:
        assert ctx.use_custom_ops == (active and compiled)
        if not compiled:
            assert y.requires_grad == active
    dx = dw = db = None
    if active:
        dx, *tail = fn.backward(ctx, Plain(shape, F))
        assert tail[:4] == [None] * 4
        params = dict(zip(op.params, tail[4:], strict=True))
        dw, db = params["weight"], params.get("bias")
    return (str(active).lower(), str(saved), *[str(t is not None).lower() for t in (dx, dw, db)])


def model(envs):
    for env in envs:
        for cls, zero, seq, dtype, margin in product(
            (env["basic"], env["wrapper"]),
            (False, True),
            (None, False, True),
            ("fp16", B, F),
            (3, {"backward": 5}),
        ):
            if cls is env["basic"] and seq is not None:
                continue
            kwargs = {} if seq is None else {"sequence_parallel": seq}
            op = cls(
                [3, 5], zero_centered_gamma=zero, eps=0.25, sm_margin=margin, dtype=dtype, **kwargs
            )
            assert op.eps == 0.25 and op.zero_centered_gamma == zero
            assert op._sm_margins == (
                {"forward": 0, "backward": 5, "inference": 0}
                if isinstance(margin, dict)
                else dict.fromkeys(("forward", "backward", "inference"), 3)
            )
            for name, p in op.named_parameters():
                assert p.shape == (3, 5) and p.dtype == dtype
                assert getattr(p, "sequence_parallel", None) == seq
                assert p.initial == int(name == "weight" and not zero)


def lower(record, name, fields, probe, result):
    keys = fields.split()

    def trace(bits):
        outcomes = set(probe(bits))
        assert len(outcomes) == 1, outcomes
        row = outcomes.pop()
        return row if isinstance(row, tuple) else (row,)

    terms, _ = explore(keys, trace)
    check_concrete(keys, trace, terms, None)
    expression = ", ".join(map(render, terms))
    fields = "".join(f"  {k} : Bool\n" for k in keys)
    return f"""
structure {record} where
{fields}
def {name} (c : {record}) : {result} :=
  {expression if len(terms)==1 else "⟨"+expression+"⟩"}
"""


if __name__ == "__main__":
    envs = public("RMSNorm", "rmsnorm"), public("LayerNorm", "layer_norm")
    model(envs)
    code = """-- Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
--
-- See LICENSE for license information.

namespace NormPublic

structure Tape where
  active : Bool
  saved : Nat
  dx : Bool
  dw : Bool
  db : Bool
"""
    code += lower(
        "Constructor",
        "constructed",
        "wrapper shape hidden dtype paramsDtype sequence",
        lambda bits: (construction(env, bits) for env in envs),
        "Bool",
    )
    code += lower(
        "Invocation",
        "accepted",
        "metaDevice reset extra keyword compile quantized strided mismatch",
        lambda bits: (
            invoke(env, cls, bits) for env in envs for cls in (env["wrapper"], env["basic"])
        ),
        "Bool",
    )
    code += lower(
        "Requests",
        "tape",
        "layer enabled inp weight bias",
        lambda bits: (
            gradients(envs[int(bool(bits["layer"]))], bits, side, wrapper)
            for side, wrapper in product(("eager", "real", "fake"), (True, False))
        ),
        "Tape",
    )
    Path("ExtractedNormsAdmission.lean").write_text(code + "\nend NormPublic\n")

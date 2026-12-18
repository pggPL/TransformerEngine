# Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# See LICENSE for license information.

"""Inspect manual FSDP output aliases and the first saved activation consumed in backward."""

from itertools import product
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import patch

from abstract import load
from layers.NormLinear.check_manual import install_scatter

import check_quantized as q


class Reached(Exception):
    pass


class Wrapped:
    def __init__(self, module):
        self.module = module


def observe(env, c):
    torch = env["torch"]
    torch.is_grad_enabled = lambda: True
    torch.compiler.is_compiling = lambda: False
    act = "swiglu" if c.gate else "relu"
    m = env["LayerNormMLP"](
        16,
        16,
        activation=act,
        bias=False,
        normalization="RMSNorm" if c.rms else "LayerNorm",
        return_layernorm_output=c.aux,
        checkpoint=c.checkpoint,
        params_dtype=q.B,
    )
    m.fc1_weight.requires_grad = c.dw1
    m.fc2_weight.requires_grad = c.dw2
    m.layer_norm_weight.requires_grad = c.dw1 or c.dw2
    if not c.rms:
        m.layer_norm_bias.requires_grad = c.dw1 or c.dw2
    if c.sharded:
        m.fast_setattr = lambda name, value: setattr(m, name, value)
        state = NS(process_group=2 if c.two else 1)
        env["_get_fsdp_states_with_modules"] = lambda root: ([state], [Wrapped(m)])
        env["prepare_te_modules_for_fsdp"](Wrapped(object()))

    def generic(a, ta, b, tb, *args, **kw):
        assert not tb and a.ndim == b.ndim == 2
        assert a.shape[int(ta)] == b.shape[1]
        return q.Value((b.shape[0], a.shape[0] if ta else a.shape[1])), None, None, None

    def stop(name, t):
        raise Reached(name, list(t.shape))

    gemm = env["general_gemm"]

    def capture(a, b, **kw):
        if kw.get("layout") == "NT":
            assert b.shape == (16, 16)
            stop("wgrad", a)
        return gemm(a, b, **kw)

    def activation_grad(g, x, quant):
        assert g.shape == (16, 16) and quant is None
        stop("activation", x)

    ctx = NS()
    ctx.save_for_backward = lambda *ts: setattr(ctx, "saved_tensors", ts)
    autograd = env["_LayerNormMLP"]

    def apply(*args):
        torch.is_grad_enabled = lambda: False
        return autograd.forward(ctx, *args)

    forward = env["_ACT_FUNCS"][act][0]
    with patch.object(autograd, "apply", apply, create=True), patch.object(
        env["tex"], "generic_gemm", generic
    ), patch.dict(env, general_gemm=capture), patch.dict(
        env["_ACT_FUNCS"], {act: (forward, activation_grad, None)}
    ):
        x = q.Value((16, 16), "x")
        out = m.forward(x)
        y, z = out if c.aux else (out, None)
        assert tuple(y.shape) == (16, 16)
        shape = "none" if z is None else "(some " + str(list(z.shape)) + ")"
        try:
            autograd.backward(
                ctx, q.Value(y.shape), None if z is None else q.Value(z.shape), None, None
            )
        except Reached as e:
            name, dims = e.args
            return shape, f".{name}", str(dims)
        raise AssertionError("Missing activation consumer")


KEYS = "sharded two checkpoint dw1 dw2 aux rms gate".split()


def emit():
    env = q.setup()
    install_scatter(env)
    env.update(FSDP=Wrapped, _is_te_module=lambda module: isinstance(module, env["LayerNormMLP"]))
    load(env, "distributed.py", ["prepare_te_modules_for_fsdp"])
    with patch.multiple(q, M=16, H=16, K=16):
        rows = {
            bits: observe(env, NS(**dict(zip(KEYS, bits))))
            for bits in product((False, True), repeat=len(KEYS))
        }
    fields = [q.column(rows, i, ["c." + k for k in KEYS]) for i in range(3)]
    code = "import NormScatter\nnamespace NormMLP.Manual\n\n"
    code += "structure Profile where\n" + "".join("  " + k + " : Bool\n" for k in KEYS)
    code += "\ninductive Site where\n  | activation | wgrad\n\n"
    code += "def trace (c : Profile) : Option (List Nat) × Site × List Nat :=\n  ("
    print(f"LayerNormMLP manual FSDP: {len(rows)} profiles")
    return code + ",\n   ".join(fields) + ")\n\nend NormMLP.Manual\n"


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("The extractor requires assertions")
    Path("ExtractedNormMLPManual.lean").write_text(emit())

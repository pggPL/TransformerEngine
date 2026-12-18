# Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# See LICENSE for license information.

"""GDN affine summaries from the native and replay paths."""

from contextlib import nullcontext
from itertools import product
from pathlib import Path
from types import SimpleNamespace as NS

from abstract import load
from layers.Delta import extract as src
from layers.Delta.check_admission import checkout

HEADER = """-- Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
--
-- See LICENSE for license information.

import DeltaContext
import Mathlib.Data.Matrix.Basic

namespace Delta.Summary

abbrev State (v k : Nat) := Matrix (Fin v) (Fin k) ℝ
abbrev MapPair (v k : Nat) := State v k × State k k

structure Ops (v k : Nat) where
  direct : MapPair v k
  zero : MapPair v k
  reverse : MapPair v k
  finish : State v k → State v k
  finishZero : State v k → State v k
  basis : State k k → State k k
  vjp : State v k → State v k

inductive Support where | native | missing | unsupported
"""

STATUS = ("native", "missing", "unsupported")
N, H, V, K, T = 3, 5, 128, 64, 40
S = (N, H, V, K)
R = (N, H, K, K)


class Tensor:
    device = "cuda"

    def __init__(self, term, shape):
        self.term, self.shape = term, shape
        self.aligned = False

    def contiguous(self):
        return self

    def data_ptr(self):
        return 16 if self.aligned else 4

    def clone(self):
        t = Tensor(self.term, self.shape)
        t.aligned = True
        return t

    def detach(self):
        assert self.aligned
        return Tensor(self.term + ".detach", self.shape)

    def expand(self, *shape):
        assert self.shape == (K, K) and shape == R
        return Tensor(self.term, shape)

    def transpose(self, i, j):
        assert (i, j) == (-1, -2) and self.shape == R
        return Tensor(f"({self.term}).transpose", R)


def eye(n, *, device, dtype):
    assert (n, device, dtype) == (K, "cuda", "f")
    return Tensor("1", (K, K))


def zeros(shape, *, device, dtype, requires_grad):
    assert shape == S and (device, dtype, requires_grad) == ("cuda", "f", True)
    return Tensor("0", shape)


def zeros_like(x):
    assert x.aligned
    return Tensor("zero." + x.term, x.shape)


def grad(out, initial, dy):
    assert out.initial is initial and dy.term == "dy" and dy.aligned
    return (Tensor(f"ops.vjp {initial.term}", S),)


class cudnnGraphNotSupportedError(Exception):
    pass


def fail(status):
    if status == "missing":
        raise ImportError
    if status == "unsupported":
        raise cudnnGraphNotSupportedError
    if status == "unexpected":
        raise ArithmeticError
    assert status == "native"


def pair(name):
    return Tensor(f"ops.{name}.1", S), Tensor(f"ops.{name}.2", R)


def trace(env, back, fw, bw, norm):
    def extension(name):
        def forward(k, v, g, b, cu, **kw):
            fail(fw)
            assert name == "gated_delta_net_summary" and kw == options and cu is offsets
            assert [x.term for x in (k, g, b)] == ["k", "g", "b"]
            assert all(x.aligned for x in (k, v, g, b))
            assert v.term in ("v", "zero.dy")
            return pair("direct" if v.term == "v" else "zero")

        def reverse(q, k, g, b, dy, cu, **kw):
            fail(bw)
            assert name == "gated_delta_net_summary_bwd" and cu is offsets
            assert kw == dict(options, scale=0.75, output_transition=True)
            assert [x.term for x in (q, k, g, b, dy)] == ["q", "k", "g", "b", "dy"]
            assert all(x.aligned for x in (q, k, g, b, dy))
            return pair("reverse")

        return reverse if name.endswith("_bwd") else forward

    def local(q, k, v, g, b, cu, *, initial_state, output_final_state, scale, **kw):
        assert cu is offsets and kw == options and scale == 0.75
        if output_final_state:
            assert [x.term for x in (q, k, g, b)] == ["k", "k", "g", "b"]
            if v.term == "zero.k":
                assert v.shape == (T, H, K)
                return None, Tensor(f"ops.basis {initial_state.term}", R)
            assert v.term in ("v", "zero.dy") and v.shape == (T, H, V)
            assert initial_state is None
            return None, Tensor("ops.finish 0" if v.term == "v" else "ops.finishZero 0", S)
        assert [x.term for x in (q, k, g, b)] == [name + ".detach" for name in ("q", "k", "g", "b")]
        assert v.term == "zero.dy" and v.shape == (T, H, V)
        return NS(initial=initial_state), None

    adapter = env[src.PUBLIC["gdn"]](H, (K, V), scale=0.75).gdn_attention
    adapter._summary_op = extension
    adapter._op = local
    options = dict(use_qk_l2norm_in_kernel=norm)
    offsets = NS(numel=lambda: N + 1)
    args = (
        Tensor("q", (T, H, K)),
        Tensor("k", (T, H, K)),
        Tensor("v", (T, H, V)),
        dict(g=Tensor("g", (T, H)), beta=Tensor("b", (T, H))),
    )
    if back:
        a, t = adapter._cp_backward_summary(*args, Tensor("dy", (T, H, V)), offsets, **options)
    else:
        a, t = adapter._cp_forward_summary(*args, offsets, **options)
    assert a.shape == S and t.shape == R
    return f"({a.term}, {t.term})"


def main():
    env = checkout()
    load(env, src.SRC / "gdn.py", ["_ensure_aligned"])
    torch = env["torch"]
    torch.cuda.is_available = lambda: True
    torch.eye, torch.zeros, torch.zeros_like = eye, zeros, zeros_like
    torch.enable_grad = nullcontext
    torch.autograd = NS(grad=grad)
    lines = [HEADER]
    for back in src.BOOL:
        fn, inputs = ("backward", "Support → Support") if back else ("forward", "Support")
        lines.append(f"def {fn} {{v k : Nat}} (ops : Ops v k) : {inputs} → MapPair v k")
        for fw, bw in product(STATUS, STATUS if back else ("native",)):
            (value,) = {trace(env, back, fw, bw, norm) for norm in src.BOOL}
            pattern = f".{fw}, .{bw}" if back else f".{fw}"
            lines.append(f"  | {pattern} => {value}")
        try:
            trace(env, back, "unexpected", "unexpected", True)
        except ArithmeticError:
            continue
        raise AssertionError("Unexpected errors must propagate")
    Path("ExtractedDeltaSummary.lean").write_text("\n".join([*lines, "end Delta.Summary", ""]))


if __name__ == "__main__":
    main()

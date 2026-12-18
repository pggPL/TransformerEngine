# Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# See LICENSE for license information.

"""Record allocations and last references in CPython eager activation wrappers."""

from itertools import product
from pathlib import Path
from weakref import finalize

import extract as e


class Ledger:
    def __init__(self):
        self.steps = []

    def allocate(self, obj, size, temp):
        self.steps.append([size, temp, []])
        finalize(obj, self.release, size)

    def release(self, size):
        if self.steps:
            self.steps[-1][-1].append(size)

    def finish(self):
        def step(size, temp, drops):
            return f"⟨{size}, {temp}, {' + '.join(sorted(drops)) or '0'}⟩"

        result = "[" + ", ".join(step(*args) for args in self.steps) + "]"
        self.steps = []
        return result


class Tensor(e.Tensor):
    def __init__(self, value, requires_grad=True, *, size="s.x", temp="0"):
        super().__init__(value, requires_grad)
        if size:
            ledger.allocate(self, size, temp)

    def sum(self, dim):
        assert dim == -1
        return Tensor("dr", size="s.row", temp="s.reduce")

    def dequantize(self, dtype):
        assert dtype == self.dtype
        return Tensor("restored", temp="s.decode")


class Cache(e.Cache):
    def __call__(self, x):
        assert self.internal
        return Tensor("cached", size="s.cache", temp="s.encode")


class Kernels:
    def __getattr__(self, kernel):
        def invoke(*args):
            if not self.backward:
                return Tensor("y", size="s.y", temp="s.fwd")
            add_row = self.scaled and args[-1]
            dx = Tensor("dx", temp="0" if add_row else "s.bwd")
            if not self.scaled:
                return dx
            if add_row:
                return dx, Tensor("dr", size="s.row", temp="s.bwd")
            return dx, None

        return invoke


def run(env, cls, cache, blocks, train):
    regular = issubclass(cls, env["_ActivationOperation"])
    kwargs = dict(cache_quantized_input=cache) if regular else {}
    if issubclass(cls, (env["SwiGLU"], env["_ScaledGLU"])):
        kwargs["glu_interleave_size"] = 2 if blocks else None
    if cls is env["ScaledTanhSReLU"]:
        kwargs["tanh_clamp_scale"] = 3.0
    op = cls(**kwargs)
    x = Tensor("x", size=None)
    dy = Tensor("dy", size=None)
    extra = Tensor("r", train, size=None)
    ctx = e.Context()
    opts = dict(
        prev_op_grad_output_quantizer=None, next_op_input_quantizer=None, basic_op_kwargs=[{}]
    )
    k = env["tex"]
    k.backward = False
    k.scaled = not regular
    if regular:
        args = op.pack_forward_args([ctx], x, **opts)
        y, _, aux = op.forward_compute(args)
        op.forward_setup_context([ctx], args, aux)
        del aux, args
        (saved,) = ctx.saved_tensors
        assert (saved.value == "cached") if cache else (saved is x)
        del saved
        mode = ("cache" if cache else "plain") + (
            "Blocks" if kwargs.get("glu_interleave_size") else ""
        )
    else:
        y, _ = op.fuser_forward([ctx], x, basic_op_extra_inputs=[(extra,)], **opts)
        first, second = ctx.saved_tensors
        assert first is x and second is extra
        if cls is env["SiLUGate"]:
            mode = "gate"
        else:
            mode = "tanh" if cls is env["ScaledTanhSReLU"] else "scaled"
            if train:
                mode += "Grad"

    assert y is not x and y is not extra
    forward = ledger.finish()
    k.backward = True
    if regular:
        dx, _, _ = op.backward_compute(op.pack_backward_args([ctx], dy))
    else:
        dx, _, [(dr,)] = op.fuser_backward([ctx], dy, basic_op_grad_extra_outputs=[()])
        assert (dr is not None) == (train or cls is env["SiLUGate"])
    assert dx is not dy and dx is not x
    del ctx
    backward = ledger.finish()
    return mode, forward, backward


def main():
    global ledger
    e.Tensor = Tensor
    env, ops = e.classes()
    env.update(
        tex=Kernels(),
        Float8CurrentScalingQuantizer=Cache,
        is_quantized_tensor=lambda t: t.value == "cached",
    )
    modes = {}
    for cls in ops:
        for first, blocks in product((False, True), repeat=2):
            ledger = Ledger()
            regular = issubclass(cls, env["_ActivationOperation"])
            mode, fwd, bwd = run(env, cls, regular and first, blocks, not regular and first)
            assert modes.setdefault(mode, (fwd, bwd)) == (fwd, bwd), cls.__name__
    rows = "\n".join(f"  | .{k} => ({f}, {b})" for k, (f, b) in modes.items())
    Path("ExtractedActivationsMemory.lean").write_text(
        f"""import LayerMemory

namespace ActivationMemory
open LayerMemory

structure Bytes where
  x : Nat
  y : Nat
  row : Nat
  cache : Nat
  fwd : Nat
  bwd : Nat
  encode : Nat
  decode : Nat
  reduce : Nat

inductive Mode where
  | {" | ".join(modes)}

def steps (s : Bytes) : Mode → List Step × List Step
{rows}

end ActivationMemory
"""
    )


if __name__ == "__main__":
    main()

# Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# See LICENSE for license information.

"""Account for distinct tensor storages around calls to normalization kernels."""

from itertools import product
from pathlib import Path

from abstract import B, F
from layers.Norms.extract import load_norm
from layers.Norms.fuser import Parameter, Value, context
from symbolic import check_concrete, explore, render


class Storage:
    """A view inherits its source token. Only fresh tokens contribute new bytes."""

    def __init__(self, env):
        self.live = {}
        self.alloc = []
        self.prep = None
        self.serial = 0

        class Dense(Value):
            def to(tensor, dtype):
                return self.fresh(tensor.shape, dtype, "a")

        class Quantized(Dense):
            def dequantize(tensor, dtype=None):
                return tensor.to(dtype or tensor.dtype)

        class Weight(Parameter):
            def to(tensor, dtype):
                return self.fresh(tensor.shape, dtype, "p")

        env["torch"].nn.Parameter = Weight
        env["QuantizedTensorStorage"] = Quantized
        self.inputs = Dense, Quantized

    def fresh(self, shape, dtype, size):
        self.serial += 1
        self.live[self.serial] = size
        self.alloc.append(size)
        return self.inputs[0](shape, dtype, self.serial)

    def launch(self):
        assert self.prep is None
        self.prep, self.alloc = self.alloc, []

    def finish(self, *outputs):
        assert self.prep is not None
        keep = {t.term for t in outputs if t is not None}
        freed = [self.live.pop(token) for token in list(self.live) if token not in keep]
        steps = tuple(" + ".join(items) or "0" for items in (self.prep, self.alloc, freed))
        self.prep, self.alloc = None, []
        return steps

    def run(self, env, op, shape, dtype, bits, compiled, amp=False):
        train = bool(bits["train"])
        function, ctx = context(env, train, compiled, amp)
        x = self.inputs[bool(bits["inputQ"])](shape, dtype, "x")
        y = op.forward(x)
        assert y.shape == shape
        forward = self.finish(y, *getattr(ctx, "saved_tensors", ()))
        if not train:
            return forward + ("0", "0", "0")
        g = self.inputs[bool(bits["gradQ"])](shape, y.dtype, "g")
        dx, *rest = function.backward(ctx, g)
        assert rest[:4] == [None] * 4 and dx.shape == shape
        return forward + self.finish(y, dx, *rest[4:])


def plans(flags, run, params):
    terms, _ = explore(flags, run)
    check_concrete(flags, run, terms, None)
    a, b, c, d, e, f = map(render, terms)
    return f"""
def forward (c : Mode) ({params} scratch : Nat) : List Step :=
  [⟨{a}, 0, 0⟩, ⟨{b}, scratch, {c}⟩]

def backward (c : Mode) ({params} scratch : Nat) : List Step :=
  if c.train then [⟨{d}, 0, 0⟩, ⟨{e}, scratch, {f}⟩] else []
"""


def profile(env, name, cls, bits, compiled, inner):
    amp = bool(bits["amp"])
    dtype = B if amp else F
    storage = Storage(env)
    layer = name == "LayerNorm"

    def fwd(x, w, *args):
        *bias, _, out, q, target, _, _ = args
        assert target == dtype and out is q is None and len(bias) == int(layer)
        assert x.shape == (2, 15) and all(t.shape == (15,) for t in (w, *bias))
        storage.launch()
        y = storage.fresh(x.shape, dtype, "a")
        mean = storage.fresh((2,), F, "r") if layer else None
        return y, mean, storage.fresh((2,), F, "r")

    def bwd(g, x, *args):
        *stats, w, _, _ = args
        assert x.shape == g.shape == (2, 15) and len(stats) == 1 + layer
        storage.launch()
        return storage.fresh(x.shape, dtype, "a"), *(
            storage.fresh(w.shape, dtype, "p") for _ in stats
        )

    env[name.lower() + "_fwd"] = fwd
    env[name.lower() + "_bwd"] = bwd
    op = cls(inner, dtype=F)
    return storage.run(env, op, (2, *inner), F, bits, compiled, amp)


HEADER = """-- Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
--
-- See LICENSE for license information.

import LayerMemory
namespace NormStorage
open LayerMemory

structure Mode where
  layer : Bool
  train : Bool
  amp : Bool
  inputQ : Bool
  gradQ : Bool
"""


def main():
    envs = {
        "LayerNorm": load_norm("LayerNorm", "layer_norm"),
        "RMSNorm": load_norm("RMSNorm", "rmsnorm"),
    }

    def run(bits):
        name = "LayerNorm" if bits["layer"] else "RMSNorm"
        env = envs[name]
        profiles = product((env[name], env[f"_{name}Op"]), (False, True), ((15,), (3, 5)))
        rows = {profile(env, name, cls, bits, compiled, inner) for cls, compiled, inner in profiles}
        assert len(rows) == 1
        return rows.pop()

    defs = plans("layer train amp inputQ gradQ".split(), run, "a p r")
    Path("ExtractedNormsMemory.lean").write_text(HEADER + defs + "\nend NormStorage\n")


if __name__ == "__main__":
    main()

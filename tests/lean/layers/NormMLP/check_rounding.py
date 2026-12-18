# Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# See LICENSE for license information.

"""Observe fused NT GEMM coefficients for each FC and both submission modes."""

from itertools import product
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import patch

from abstract import load
import correctness as checked


def trace(env, delay, first, force1, force2, bias, norm, act, replay):
    layer = checked.layer
    cls = env["Layer"]
    call = cls.forward
    captures = []
    seen = {}

    def start(module, x):
        module.fuse_wgrad_accumulation = True
        module.wgrad_store = env["WeightGradStore"](delay, False)
        module._fp8_workspaces = {}
        module._trigger_wgrad_accumulation_and_reduce_hooks = lambda: None
        module.fc1_bias.grad = module.fc2_bias.grad = None
        for weight, flag in ((module.fc1_weight, force1), (module.fc2_weight, force2)):
            weight.main_grad = layer.Value(weight.shape, "old")
            weight.overwrite_main_grad = flag
        captures.append(module)
        return call(module, x, first)

    def generic(*args, **kw):
        args = list(args)
        old = args[4]
        if old is None:
            return layer.gemm(*args, **kw)
        assert args[3] and not args[1] and kw["alpha"] == 1 and kw["C"] is None
        args_accumulate = args[14]
        assert kw["beta"] == int(args_accumulate)
        args[4], args[14], kw["beta"] = None, False, 0
        delta, *rest = layer.gemm(*args, **kw)
        one = old is captures[0].fc1_weight.main_grad
        assert one or old is captures[0].fc2_weight.main_grad
        assert old.shape == delta.shape and one not in seen
        term = "(t.nt a.x a.g)"
        seen[one] = f"(t.adds.fusedAdd old {term})" if args_accumulate else term
        return old, *rest

    with patch.object(cls, "forward", start), patch.object(
        env["tex"], "generic_gemm", generic
    ), patch.object(layer.Value, "is_contiguous", lambda x: True, create=True):
        layer.run(env, norm, bias, True, True, True, act, False, False, replay)
        assert len(seen) == (0 if delay else 2)
        captures[0].backward_dw()
    return seen


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("The extractor requires assertions")
    env = checked.layer.setup()
    cls = env["Layer"]
    cls.need_backward_dw = env["need_backward_dw"]
    cls.backward_dw = load(env, checked.layer.FILE, ["backward_dw"], "LayerNormMLP")["backward_dw"]
    env["torch"].distributed = NS(is_initialized=lambda: False)
    rows = {}
    count = 0
    for flags in product(checked.BITS, repeat=4):
        for rest in product(checked.layer.BIAS, checked.BITS, ("relu", "swiglu"), checked.BITS):
            seen = trace(env, *flags, *rest)
            for one, value in seen.items():
                key = (one, *flags)
                assert rows.setdefault(key, (value,)) == (value,)
            count += 1
    code = """import NormRounding
namespace NormMLP.Rounded
open Joint TELinear

structure Operands (m n k : ℕ) where
  x : Mat m k
  g : Mat m n

def step {m n k : ℕ} (t : Tex n k) (fc1 _delay first force1 force2 : Bool)
    (old : Mat n k) (a : Operands m n k) : Mat n k :=
  """
    code += checked.column(rows, 0, "fc1 _delay first force1 force2".split())
    print(f"LayerNormMLP: {count} fused microbatch traces")
    Path("ExtractedNormMLPRounding.lean").write_text(code + "\nend NormMLP.Rounded\n")

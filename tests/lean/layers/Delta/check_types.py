# Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# See LICENSE for license information.

"""Extract operand dtype and device tests across the Delta variants."""

from pathlib import Path

from layers.Delta import extract as src
from layers.Delta.check_admission import Decisions, Dim, Tensor, checkout

HEADER = """-- Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
--
-- See LICENSE for license information.

import DeltaAdmission

namespace Delta.Types

open Correctness Public
open scoped Classical

structure Fields where
  dtype : Lane → LinearMeta.DType
  device : Lane → Nat
  cuda : Lane → Bool
"""


class TypeRef:
    def __init__(self, name, decide=None):
        self.name = name
        self.decide = decide

    def __hash__(self):
        # Let membership tests visit symbolic equality even inside sets.
        return 0

    def __eq__(self, other):
        assert isinstance(other, TypeRef)
        decide = self.decide or other.decide
        if decide is None:
            return self.name == other.name
        return decide(f"{self.name} = {other.name}")


def validate(d, adapter, v, layout, stage):
    def tensor(name, *dims):
        t = Tensor(*dims, dtype=TypeRef(f"x.dtype .{name}", d))
        t.device = Dim(d, f"x.device .{name}")
        if name in ("query_layer", "key_layer", "value_layer"):
            t.is_cuda = d(f"x.cuda .{name}")
        return t

    seq = {"bshd": (2, 3), "sbhd": (3, 2), "thd": (6,)}[layout]
    packed = (*seq, adapter.num_householder) if v == "gdp" else seq
    q = tensor("query_layer", *seq, 8, 64)
    try:
        if stage == "core":
            k = tensor("key_layer", *packed, 8, 64)
            val = tensor("value_layer", *packed, 8, 64)
            g = tensor("g", *seq, 8, *((64,) if v in ("gdn2", "kda") else ()))
            beta = tensor("beta", *packed, 8, *((64,) if v == "gdn2" else ()))
            gates = dict(g=g, beta=beta)
            if v == "gdn2":
                gates.update(w=tensor("w", *seq, 8, 64))
            adapter._validate_inputs(q, k, val, gates, None, layout)
        elif stage == "initial":
            initial = tensor("initial_state", 2, 8, 64, 64) if d("state") else None
            adapter._validate_initial_state(initial, batch_size=2, device=q.device)
        elif v in ("gdp", "kda"):
            a = tensor("a_log", 8) if d("g.amplitude") else None
            dt = tensor("dt_bias", 8, *((64,) if v == "kda" else ())) if d("g.bias") else None
            adapter._validate_safe_gate_params(q, a, dt)
    except TypeError as exc:
        if "dtype" not in str(exc):
            raise
        raise ValueError from exc


def main():
    env = checkout(
        float32=TypeRef("LinearMeta.DType.fp32"),
        float16=TypeRef("LinearMeta.DType.fp16"),
        bfloat16=TypeRef("LinearMeta.DType.bf16"),
    )
    env["torch"].cuda.is_available = lambda: True
    lines = [HEADER]
    for stage, args in [
        ("core", ""),
        ("initial", " (state : Bool)"),
        ("safeTypes", " (g : Gates)"),
    ]:
        lines.append(f"def {stage} (x : Fields){args} : Variant → Prop")
        for v, name in src.PUBLIC.items():
            adapter = getattr(env[name](8, 64), v + "_attention")
            (actual,) = {
                Decisions().render(lambda d: validate(d, adapter, v, l, stage)) for l in src.LAYOUTS
            }
            lines.append(f"  | .{v} => {actual}")
    Path("ExtractedDeltaTypes.lean").write_text("\n".join([*lines, "end Delta.Types", ""]))


if __name__ == "__main__":
    main()

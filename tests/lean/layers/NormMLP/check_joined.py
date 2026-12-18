# Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# See LICENSE for license information.

"""Feed public LayerNormMLP plans into the eager update and TensorSpec traces."""

from itertools import product
from pathlib import Path
from types import SimpleNamespace as NS

import check_admission as api
import correctness as checked
from abstract import load


KEYS = "gated bias returnB w1 w2 fuse delay first force1 force2 warm".split()


def plan(env, eager, c, metadata):
    cls = env["LayerNormMLP"]
    m = cls(
        64,
        128,
        tp_group=1,
        activation="swiglu" if c.gated else "relu",
        bias=c.bias,
        return_bias=c.returnB,
        return_layernorm_output=True,
        delay_wgrad_compute=c.delay,
        fuse_wgrad_accumulation=c.fuse,
    )
    for w, train, force in ((m.fc1_weight, c.w1, c.force1), (m.fc2_weight, c.w2, c.force2)):
        w.requires_grad = train
        w.overwrite_main_grad = force
        w.grad = object() if c.warm else None
    x = api.layer.Value((16, 64), "x")
    compiled, a, out, y, z = api.public(env, m, x, c.first)
    assert a.inp is x and a.ln_weight is m.layer_norm_weight and a.ln_bias is m.layer_norm_bias
    assert a.fc1_weight is m.fc1_weight and a.fc2_weight is m.fc2_weight
    assert not (a.fp8 or a.debug or a.bias_gelu_fusion or a.gemm_gelu_fusion or a.sequence_parallel)
    assert a.activation_dtype == api.B and a.eps == 1e-5 and a.is_grad_enabled
    assert a.normalization == "LayerNorm" and not a.checkpoint and not a.zero_centered_gamma
    assert a.return_layernorm_output and not a.return_layernorm_output_gathered
    assert a.activation in ("swiglu", "relu")
    assert a.fc1_weight.shape[1] == a.fc2_weight.shape[0] == 64
    assert out[0] is y and out[-1] is z
    assert len(out) == 2 + int(c.returnB)
    if c.returnB:
        assert out[1] is (m.fc2_bias if c.bias else None)
    if a.fc1_bias is not None:
        assert a.fc1_bias is m.fc1_bias
    if a.fc2_bias is not None:
        assert a.fc2_bias is m.fc2_bias
    mode = "applied" if a.fc2_bias is not None else "returned" if a.fc1_bias is not None else "off"
    assert a.wgrad_store is (None if compiled else m.wgrad_store)
    delay = a.wgrad_store is not None and a.wgrad_store.delay_wgrad_compute()
    schedule = (
        a.fc1_weight_requires_grad,
        a.fc2_weight_requires_grad,
        a.fuse_wgrad_accumulation,
        delay,
        a.is_first_microbatch,
        a.fc1_weight.overwrite_main_grad,
        a.fc2_weight.overwrite_main_grad,
        a.fc1_weight.grad is not None,
    )
    assert (a.fc2_weight.grad is not None) == schedule[-1]
    direct = checked.layer.run(
        eager, False, mode, True, *schedule[:2], a.activation, False, False, False
    )
    writes = checked.trace_writes(eager, schedule, direct, a.activation, False, mode, False)
    if compiled:
        real, fake = checked.metadata(eager, False, mode, True, *schedule[:2], a.activation, False)
        assert not c.fuse and not c.delay
        key = (c.gated, c.bias, c.returnB, c.w1, c.w2)
        assert metadata.setdefault(key, real + fake) == real + fake
    return (
        f".{a.activation}",
        f".{mode}",
        *api.terms(schedule),
        *api.terms(
            (
                compiled,
                a.fc1_weight.shape[0],
                a.fc2_weight.shape[1],
                a.fc1_bias is not None,
                a.fc2_bias is not None,
            )
        ),
        *writes,
    )


def emit():
    env = api.setup()
    env["torch"].compiler.is_compiling = lambda: True
    env["torch"].is_grad_enabled = lambda: True
    eager = checked.layer.setup()
    checked.install(eager)
    cls = eager["Layer"]
    cls.need_backward_dw = eager["need_backward_dw"]
    cls.backward_dw = load(eager, checked.layer.FILE, ["backward_dw"], "LayerNormMLP")[
        "backward_dw"
    ]
    eager["torch"].distributed = NS(is_initialized=lambda: False)
    metadata = {}
    rows = {
        flags: plan(env, eager, NS(**dict(zip(KEYS, flags))), metadata)
        for flags in product(checked.BITS, repeat=len(KEYS))
    }
    names = ["c." + k for k in KEYS]
    fields = [checked.column(rows, i, names) for i in range(26)]
    act, mode, w1, w2 = fields[:4]
    compile_, n, h, b1, b2 = fields[10:15]
    code = "import NormMLPAdmission\nimport NormMLPCorrectness\nnamespace NormMLP.Joined\n\n"
    code += "structure Request where\n" + "".join("  " + k + " : Bool\n" for k in KEYS)
    code += """
structure Plan where
  cfg : Config
  schedule : Schedule
  compiled : Bool
  layout : Public.LayoutResult

def run (c : Request) : Plan :=
"""
    code += f"  ⟨⟨{act}, false, false, false, false, {mode}, true, {w1}, {w2}⟩,\n"
    code += "   ⟨" + ", ".join(fields[2:10]) + "⟩,\n"
    code += f"   {compile_}, ⟨{n}, {h}, false, true, {b1}, {b2}, false, true⟩⟩\n"
    code += "\ndef writes (c : Request) : Outcome :=\n  ⟨" + ",\n   ".join(fields[15:]) + "⟩\n"
    cols = [checked.column(metadata, i, names[:5]) for i in range(50)]
    code += (
        "\nopen NormMeta\n\ndef visible (c : Request) (d : Dimensions) : Option (List Slot × List"
        " Slot) :=\n"
    )
    code += (
        "  if (run c).compiled then some\n    (["
        + ",\n      ".join(cols[:25])
        + "],\n     ["
        + ",\n      ".join(cols[25:])
        + "])\n  else none\n"
    )
    print(
        f"LayerNormMLP joined: {len(rows)} public plans,"
        f" {sum(r[10]=='true' for r in rows.values())} compiled"
    )
    return code + "\nend NormMLP.Joined\n"


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("The extractor requires assertions")
    Path("ExtractedNormMLPJoined.lean").write_text(emit())

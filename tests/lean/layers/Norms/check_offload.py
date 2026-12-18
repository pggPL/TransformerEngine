# Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# See LICENSE for license information.

"""Check offload fallback and saved-tensor markers for norm and L2 training."""

from itertools import product
from pathlib import Path
from types import SimpleNamespace as NS

from abstract import F, load
from layers.Conversions.correctness import l2_environment
from layers.Norms.check_admission import lower
from layers.Norms.correctness import setup
from layers.Norms.fuser import context
from layers.Norms.fuser_proof_ops import Plain, Packed, Dim


def install(env):
    names = ["is_cpu_offload_enabled", "mark_activation_offload"]
    load(env, "cpu_offload.py", names)
    legacy = dict(torch=NS(Tensor=Plain, nn=env["torch"].nn), TEDebugState=NS(debug_enabled=False))
    env["v1_code_path"] = NS(**load(legacy, "cpu_offload_v1.py", names))
    return legacy


def trace(envs, bits):
    c = NS(**bits)
    for (name, (env, v1)), quantized in product(envs.items(), (False, True)):
        if c.layer != (name == "LayerNorm"):
            continue
        env.update(
            payloads=[],
            fake=False,
            NVTE_CPU_OFFLOAD_V1=bool(c.legacy),
            OFFLOAD_SYNCHRONIZER=object() if c.active else None,
        )
        v1["CPUOffloadEnabled"] = bool(c.active)
        v1["TEDebugState"].debug_enabled = bool(c.debug)
        fn, ctx = context(env, bool(c.train), bool(c.compile))
        shape = (Dim("d.s"), Dim("d.k"), Dim("d.n"))
        op = env[name]() if name == "L2Normalization" else env[name](shape[-1:], dtype=F)
        x = (Packed if quantized else Plain)(shape, F).requires_grad_(True)
        try:
            y = op.forward(x)
        except RuntimeError as err:
            assert str(err) == "CPU offload is not supported in debug mode."
            yield "true", str(bool(env["payloads"])).lower(), "false", "0", "0"
            continue
        assert y.shape == shape
        forward = bool(env["payloads"])
        backward = False
        saved = getattr(ctx, "saved_tensors", ())
        marked = sum(bool(getattr(t, "activation_offloading", False)) for t in saved)
        if c.train:
            dx, *tail = fn.backward(ctx, Plain(shape, F))
            assert dx.shape == shape and tail[:4] == [None] * 4
            backward = len(env["payloads"]) > int(forward)
            assert backward == ctx.use_custom_ops and (saved[0] is x) != quantized
        yield "false", str(forward).lower(), str(backward).lower(), str(len(saved)), str(marked)


if __name__ == "__main__":
    envs = {
        "LayerNorm": setup("LayerNorm", "layer_norm"),
        "RMSNorm": setup("RMSNorm", "rmsnorm"),
        "L2Normalization": l2_environment(),
    }
    subjects = {k: (e, install(e)) for k, e in envs.items()}
    code = """-- Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
--
-- See LICENSE for license information.

namespace NormOffload
structure Result where
  rejected : Bool
  customForward : Bool
  customBackward : Bool
  saved : Nat
  marked : Nat
"""
    code += lower(
        "Config",
        "run",
        "layer train compile active legacy debug",
        lambda bits: trace(subjects, bits),
        "Result",
    )
    Path("ExtractedNormsOffload.lean").write_text(code + "\nend NormOffload\n")

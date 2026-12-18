# Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# See LICENSE for license information.

"""Trace LayerNorm and RMSNorm on both sides of their actual custom-op registrations."""

import math
from pathlib import Path

from abstract import F
from layers.Norms.correctness_fp8 import outputs
from layers.Norms.fuser_proof_ops import Dim, Plain, observe, registered, reports


def setup(name, file):
    env = registered(name, file)

    def forward(x, w, *args):
        *bias, eps, out, q, dtype, margin, zero = args
        assert out is None and x.dtype == w.dtype == dtype and w.shape == x.shape[-1:]
        assert len(bias) == int(name == "LayerNorm")
        rows = (math.prod(x.shape[:-1]),)
        y = Plain(x.shape, dtype) if q is None else q.native_output(x)
        return y, Plain(rows, F) if bias else None, Plain(rows, F)

    def backward(g, x, *args):
        *stats, w, margin, zero = args
        assert g.shape == x.shape and w.shape == x.shape[-1:] and x.dtype == g.dtype == w.dtype
        assert all(t.shape == (x.shape[0],) and t.dtype == F for t in stats)
        return (Plain(x.shape, x.dtype), *(Plain(w.shape, w.dtype) for _ in stats))

    env[name.lower() + "_fwd"] = forward
    env[name.lower() + "_bwd"] = backward
    return env


def main():
    envs = {"LayerNorm": setup("LayerNorm", "layer_norm"), "RMSNorm": setup("RMSNorm", "rmsnorm")}

    def run(bits, path):
        name = "LayerNorm" if bits["layer"] else "RMSNorm"
        env = envs[name]
        inner = (Dim("d.n"), Dim("d.g")) if bits["multi"] else (Dim("d.n"),)
        shape = (Dim("d.s"), Dim("d.k"), *inner)
        results = {
            observe(env, cls(inner, dtype=F, zero_centered_gamma=z), path, bits, shape, F)
            for cls in (env["basic"], env[name])
            for z in (False, True)
        }
        assert len(results) == 1
        return results.pop()

    ops = [
        (env, cls((5, 7), dtype=F))
        for name, env in envs.items()
        for cls in (env["basic"], env[name])
    ]
    code = reports("NormChecks", "train layer amp inputQ gradQ multi", run, ops)
    Path("ExtractedNormsCorrectness.lean").write_text(code + outputs(envs))


if __name__ == "__main__":
    main()

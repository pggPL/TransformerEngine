# Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# See LICENSE for license information.

"""Observe values, state and metadata in the same LayerNormLinear training execution."""

from pathlib import Path

from layers.NormLinear import check_admission as public
from layers.NormLinear import check_quantized as train
from layers.NormLinear import correctness as layer
from layers.NormLinear.correctness_support import snapshot
from symbolic import explore, render

FLAGS = "rms returnNorm bias trainB dx dw fp8 fuse delay overwrite first later compile".split()


def extract():
    env, scope = public.setup()
    fwd = env["_layernorm_linear_forward_impl"]
    bwd = env["_layernorm_linear_backward_impl"]

    def capture(flags):
        slots, aliases = [], {}

        def forward(args):
            aliases.update({key: getattr(args, key) for key in layer.NAMES})
            y, z, ws, saved, attrs = fwd(args)
            slots.extend(snapshot((y, z, ws), aliases, {}))
            aliases.update(ln_out=z, new_weight_workspace=ws, out=y)
            slots.extend(snapshot(saved, aliases, {}, attrs["saved_tensor_aliases"]))
            return y, z, ws, saved, attrs

        def backward(args):
            slots.extend(snapshot([getattr(args, key) for key in layer.SAVED], aliases, {}))
            grads = bwd(args)
            slots.extend(snapshot(grads, aliases, {}))
            return grads

        env["_layernorm_linear_forward_impl"] = forward
        env["_layernorm_linear_backward_impl"] = backward
        values = train.train_step(env, scope, flags)
        assert len(slots) == 24
        return (*values, *slots)

    return explore(FLAGS, capture)


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("The extractor requires Python assertions")
    terms, count = extract()
    print("LayerNormLinear joint training", count, "paths", flush=True)
    nf, nb, *fields = map(render, terms[:-24])
    custom = fields.pop()
    body = "\n    ".join(f"{key} := {v}" for key, v in zip(train.NAMES[:-1], fields, strict=True))
    slots = ",\n   ".join(map(render, terms[-24:]))
    Path("ExtractedNormLinearJoint.lean").write_text(
        "import NormLinearJointSpec\n\n"
        "namespace NormLinearJoint\nopen NormLinearChecked NormLinear Joint NormMeta\n"
        f"def custom (c : Request) : Bool := {custom}\n\n"
        f"def actual (c : Request) (d : Dims) : List Slot :=\n  [{slots}]\n\n"
        "def step {m n k : ℕ} (u : Norm m k) (t : Tex n k) (q : Quant m n k) "
        "(c : Request) (a : Inputs m n k) (old : TELinear.Mat n k) : Trace m n k :=\n"
        f"  let nf := {nf}\n  let nb := {nb}\n  {{ returnedB := none\n    {body} }}\n"
        "end NormLinearJoint\n"
    )

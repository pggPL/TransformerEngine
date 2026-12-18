# Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# See LICENSE for license information.

"""Compare FSDP2 fake slots with real execution, including a failed dgrad GEMM."""

from pathlib import Path
from unittest.mock import patch

from layers.NormLinear import check_admission as public
from layers.NormLinear import correctness as layer
from symbolic import explore, render
from values import option

FLAGS = "x32 w32 rms fp8 nonTN dx dw trainB returnNorm override dequant".split()


def extract(side):
    env, scope = public.setup()
    prepare = layer.configure
    backward = env["_layernorm_linear_backward_impl"]
    gemm = env["general_gemm"]
    quantize = env["tex"].quantize

    def build(env, flags):
        c, model, x = public.fresh(env, scope, dict(flags, bias=True), prepare)
        model.is_fsdp2 = True
        return c, model, x

    def trace(flags):
        operands, events = [], []
        failed = False

        def product(a, b, **kwargs):
            if kwargs.get("layout") == "NN":
                operands.append(a)
                events.append(".dgrad")
            return gemm(a, b, **kwargs)

        def record(x, q, *args, **kwargs):
            y = quantize(x, q, *args, **kwargs)
            if q.role == "weight":
                events.append(".quantize")
            return y

        def run(args):
            nonlocal failed
            assert args.is_fsdp2
            try:
                return backward(args)
            except RuntimeError as err:
                if operands != [None] or "GEMM requested the columnwise representation" not in str(
                    err
                ):
                    raise
                failed = True
                return (None,) * 5

        def clear(x):
            assert isinstance(x, env["Float8TensorStorage"])
            events.append(".clear")

        env.update(
            general_gemm=product, clear_columnwise_cache=clear, _layernorm_linear_backward_impl=run
        )
        env["tex"].quantize = record
        slots = layer.metadata(env, side, flags)
        if side == "fake":
            assert not events and not failed
            return slots
        assert len(operands) == 1
        return (*slots, layer.boolean(failed), option(operands[0]), "[" + ", ".join(events) + "]")

    with patch.object(layer, "configure", build):
        terms, count = explore(FLAGS, trace)
    print("LayerNormLinear FSDP2", side, count, "paths", flush=True)
    words = list(map(render, terms))
    out = f"def {side} (c : Request) (d : Dims)"
    if side == "impl":
        failed, operand, order = words[24:]
        out += (
            f" : Observation :=\n  {{ outputs := [{', '.join(words[:19])}]\n"
            f"    gradients := if {failed} then none else some [{', '.join(words[19:24])}] }}\n\n"
            f"def order (c : Request) : List Event := {order}\n\n"
            "def operand {m n k : ℕ} (c : Request) (q : Quant m n k) (a : Inputs m n k) "
            f": Option (Mat n k) := {operand}"
        )
    else:
        out += (
            f" : Observation :=\n  {{ outputs := [{', '.join(words[:19])}]\n"
            f"    gradients := some [{', '.join(words[19:])}] }}"
        )
    return out


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("The extractor requires Python assertions")
    Path("ExtractedNormLinearSharding.lean").write_text(
        "import NormLinearShardingSpec\n\n"
        "namespace NormLinearFSDP\nopen NormLinearChecked NormLinear TELinear NormMeta\n"
        + extract("impl")
        + "\n\n"
        + extract("fake")
        + "\nend NormLinearFSDP\n"
    )

# Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# See LICENSE for license information.

"""Execute the Transformer MLP residual and track delivery of the second bias."""

from itertools import product
from pathlib import Path
from types import SimpleNamespace as NS

from check_children import api, tr


class Term:
    def __init__(self, value):
        self.value = value

    def numel(self):
        return 1

    def __add__(self, y):
        return Term(f"({self.value} + {y.value})")

    def contiguous(self):
        return self


def trace(env, norm, eager, parallel, post, bias, dw1, dw2, fuse):
    seen = []

    def attention(*args, **kw):
        def run(x, **options):
            y = Term("att")
            if not kw["return_bias"]:
                return y
            b = Term("ba") if kw["bias"] else None
            return (y, b, Term("norm")) if kw["return_layernorm_output"] else (y, b)

        return run

    def feed(*args, **kw):
        m = norm["LayerNormMLP"](*args, **kw)
        m.fc1_weight.requires_grad = dw1
        m.fc2_weight.requires_grad = dw2

        def run(x, **options):
            # Cut the graph at the MLP input, including its residual alias.
            x.value = "x"
            norm["torch"].is_grad_enabled = lambda: True
            _, a, out, y, z = api.public(norm, m, api.layer.Value((16, 64), "x"))
            mode = (
                "off"
                if a.fc1_bias is None
                else ("applied" if a.fc2_bias is not None else "returned")
            )
            aux = a.return_layernorm_output
            assert a.normalization == "LayerNorm" and not a.checkpoint and not a.zero_centered_gamma
            *_, db = api.layer.run(
                eager,
                False,
                mode,
                aux,
                a.fc1_weight_requires_grad,
                a.fc2_weight_requires_grad,
                a.activation,
                False,
                False,
                False,
            )
            seen.append((mode, aux, db != "none"))

            def convert(v):
                if v is y:
                    return Term("r.y")
                if v is z:
                    return Term("(r.returnedNorm.getD 0)")
                if v is None:
                    return None
                assert v is m.fc2_bias and bias
                return Term("(lift (r.returnedB.getD 0))")

            return tuple(map(convert, out)) if isinstance(out, tuple) else convert(out)

        return run

    env.update(
        MultiheadAttention=attention,
        LayerNormMLP=feed,
        os=NS(getenv=lambda key, default: str(int(fuse))),
        is_in_onnx_export_mode=lambda: False,
    )

    def dropout(x, p, training):
        assert p == 0.0 and training
        return x

    env["torch"].nn.functional.dropout = dropout
    layer = env["TransformerLayer"](
        64,
        128,
        4,
        activation="relu",
        params_dtype=api.B,
        bias=bias,
        parallel_attention_mlp=parallel,
        apply_residual_connection_post_layernorm=post and not parallel,
        hidden_dropout=0.0,
    )
    layer.training = True
    result = layer.forward(Term("x"))
    ((mode, aux, delivered),) = seen
    return ("." + mode, tr.boolean(aux), tr.boolean(delivered), result.value)


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("The extractor requires assertions")
    env, norm, eager = tr.setup(), api.setup(), api.layer.setup()
    keys = "parallel post bias dw1 dw2".split()
    rows = {}
    for flags in product((False, True), repeat=len(keys)):
        traces = {trace(env, norm, eager, *flags, f) for f in (False, True)}
        assert len(traces) == 1
        rows[flags] = traces.pop()
    mode, aux, delivered, expression = [
        api.column(rows, i, ["c." + k for k in keys]) for i in range(4)
    ]
    code = """import NormMLP
namespace TETransformer.Pullback
open Joint TELinear NormMLP

structure Request where
  parallel : Bool
  post : Bool
  bias : Bool
  dw1 : Bool
  dw2 : Bool

def lift {m k : ℕ} (b : Vec k) : Mat m k := fun _ j => b j
"""
    code += (
        "\ndef config (c : Request) : NormMLP.Config := ⟨.relu, false, false, false, false,"
        f" {mode}, {aux}, c.dw1, c.dw2⟩\n"
    )
    code += f"\ndef delivered (c : Request) : Bool := {delivered}\n"
    code += (
        "\ndef merged {m k n h : ℕ} (c : Request) (x att : Mat m k) (r : Result m k n h) : Mat m k"
        " :=\n  "
        + expression
        + "\n"
    )
    print(f"Transformer MLP residual: {2*len(rows)} training traces")
    Path("ExtractedTransformerPullback.lean").write_text(code + "\nend TETransformer.Pullback\n")

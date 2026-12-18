# Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# See LICENSE for license information.

"""Compare L2 eager/real/fake and follow Quantize's unregistered fallback."""

from contextlib import nullcontext
from itertools import product
from pathlib import Path
from types import SimpleNamespace as NS

from abstract import B, F, discard, load
from layers.Conversions.correctness_recipe import cache, recipes
from layers.Norms.fuser import context, setup
from layers.Norms.fuser_proof_ops import Dim, Packed, Plain, Storage, observe, registered, reports
from symbolic import check_concrete, explore, render


def l2_environment():
    env = registered("L2Normalization", "l2normalization")
    env.update(jit_fuser=lambda f: f, gpu_autocast_ctx=lambda enabled: nullcontext())
    env["torch"].rsqrt = lambda x: Plain(x.shape, x.dtype)
    names = [f"l2normalization{mode}_fused" for mode in ("", "_fwd", "_backward")]
    load(env, "jit.py", names + [name + "_" for name in names])
    return env


def l2():
    env = l2_environment()

    def run(bits, path):
        shape = (Dim("d.s"), Dim("d.k"), Dim("d.n"))
        dtype = B if bits["bf16"] else F
        return observe(env, env["L2Normalization"](), path, bits, shape, dtype)

    return reports("L2Checks", "train inputQ gradQ bf16", run, [(env, env["L2Normalization"]())])


def quant_role(mode):
    return {"forward": ".input", "backward": ".gradOutput"}[mode]


def make_state(_recipe, mode, num_quantizers, roles):
    assert roles is None and num_quantizers == 1

    def apply(t):
        result = Packed(t.shape, t.dtype)
        result.role = quant_role(mode)
        return result

    return NS(make_quantizers=lambda: [apply])


def value(t, old):
    assert t.shape == old.shape and t.stride == old.stride and t.dtype == old.dtype == B
    if t is old:
        return "(.alias .inp)"
    assert isinstance(t, Packed) and t.term is not old.term
    names, _ = t.__tensor_flatten__()
    buffers = []
    for name in names:
        value_ = getattr(t, name)
        shape = ", ".join(map(str, value_.shape))
        label = {"data": "data", "scale": "scale_inv"}[name]
        buffers.append(f"⟨.{label}, dense [{shape}], .{value_.dtype}, d.device⟩")
    return f"(.quantized [d.s, d.n] .bf16 d.device .current {t.role} [{', '.join(buffers)}])"


def quantize(env, bits, compiled, override):
    c = NS(**bits)
    recipe = NS(backward_override=override if c.hasOverride else None, delayed=lambda: False)
    env["FP8GlobalStateManager"] = NS(
        is_fp8_enabled=lambda: c.fp8,
        get_fp8_group=lambda: None,
        get_fp8_recipe=lambda: recipe,
        is_first_fp8_module=lambda: False,
        get_meta_tensor_key=lambda forward: forward,
        fp8_graph_capturing=lambda: False,
        add_fp8_tensors_to_global_buffer=discard,
    )
    function, ctx = context(env, c.train, compiled)
    op = env["Quantize"](forward=c.fwd, backward=c.bwd)
    assert op.compile_ops == (None, None)
    shape = Dim("d.s"), Dim("d.n")
    x = (Packed if c.inputQ else Plain)(shape, B).requires_grad_(True)
    y = value(op.forward(x), x)
    if not c.train:
        return y, ".absent"
    assert not ctx.use_custom_ops and not ctx.saved_tensors
    g = (Packed if c.gradQ else Plain)(shape, B)
    dx, *tail = function.backward(ctx, g)
    assert tail == [None] * 4 and ctx.tensor_objects is None
    return y, value(dx, g)


def quantized():
    env = setup()
    env.update(
        QuantizedTensorStorage=Storage,
        RecipeState=NS(create=make_state),
        warn_compile_eager_fallback=discard,
        _has_delayed_scaling_state=lambda _: False,
    )
    load(env, "ops/basic/quantize.py", ["Quantize"])

    def run(bits):
        profiles = product((False, True), ("high_precision", "dequantized"))
        rows = {quantize(env, bits, *pair) for pair in profiles}
        assert len(rows) == 1
        return rows.pop()

    keys = "train inputQ gradQ fp8 hasOverride fwd bwd".split()
    terms, _ = explore(keys, run)
    check_concrete(keys, run, terms, None)
    return f"""
namespace QuantizeChecks
open LinearMeta TEConversions

def observed (c : TEConversions.Flags) (d : Dims) : Slot × Slot :=
  ({render(terms[0])}, {render(terms[1])})

end QuantizeChecks
"""


if __name__ == "__main__":
    code = l2().replace("import Metadata", "import Metadata\nimport ExtractedConversions")
    Path("ExtractedConversionsCorrectness.lean").write_text(code + quantized() + cache(recipes()))

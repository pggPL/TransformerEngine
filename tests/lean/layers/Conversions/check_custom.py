# Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# See LICENSE for license information.

"""Check Quantize factory roles, admission and storage for a CustomRecipe."""

from pathlib import Path
from types import SimpleNamespace as NS

from abstract import B, F, load, discard
from layers.Conversions.check_recipes import factories
from layers.Conversions.correctness_recipe import recipes
from layers.Norms.fuser import context
from layers.Norms.fuser_proof_ops import Packed, Plain


FACTORIES = ("current", "delayed", "identity", "cast", "invalid")


class Held(Plain):
    def detach(self):
        return Plain(self.shape, self.dtype, self.device, self.term)


def identity(shape, dtype, *, hp_data, quantizer, requires_grad, device):
    assert not requires_grad and hp_data.shape == shape and hp_data.dtype == dtype
    assert device == hp_data.device
    result = Packed(shape, dtype)
    result.held = hp_data
    result._quantizer = quantizer
    return result


def setup():
    env = recipes()
    factories(env)
    env.update(warnings=NS(warn=discard), IdentityTensor=identity)
    load(env, "tensor/identity_tensor.py", ["IdentityQuantizer"])
    load(
        env,
        "quantization.py",
        [
            "QuantizerRequest",
            "DelayedScalingRequest",
            "CustomRecipeState",
            "_handle_delayed_scaling_requests",
        ],
    )
    return env


def classify(q, source, result):
    if result is source:
        return ".bypass"
    assert result._quantizer is q and result.shape == source.shape
    if hasattr(result, "held"):
        if result.dtype == F:
            assert result.held.term is not source.term
            return ".copy"
        assert result.held.term is source.term and source is not result.held
        return ".alias"
    if hasattr(q, "code"):
        assert q.code in (".delayed true", ".delayed false")
        return ".e5" if q.code.endswith("true") else ".e4"
    assert q.dtype == "e4m3" and not q.force_pow_2_scales
    return ".current"


def probe(env, name, forward, backward, compile_, override, train, xq, gq):
    roles = []

    def factory(role):
        roles.append(role)
        assert role.module_type == role.tensor_type == role.name == ""
        if name == "invalid":
            return None
        if name == "current":
            return env["Float8CurrentScalingQuantizer"]("e4m3", "cuda")
        if name == "delayed":
            return env["DelayedScalingRequest"](amax_history_len=16)
        return env["IdentityQuantizer"](dtype=F if name == "cast" else None)

    fn, ctx = context(env, train, compile_)
    recipe = env["CustomRecipe"](
        qfactory=factory, backward_override="dequantized" if override else None
    )
    env["check_recipe_support"](recipe)
    env["active"] = recipe
    op = env["Quantize"](forward=forward, backward=backward)
    x = (Packed if xq else Held)((128, 128), B).requires_grad_(True)
    try:
        y = op.forward(x)
    except ValueError as exc:
        assert "CustomRecipe qfactory returned None" in str(exc)
        return ".invalid"
    except RuntimeError as exc:
        assert "Delayed scaling is not supported" in str(exc)
        return ".unsupported"
    out = classify(op.get_input_quantizer(), x, y)
    grad = ".absent"
    if train:
        dy = (Packed if gq else Held)(x.shape, B)
        dx, *tail = fn.backward(ctx, dy)
        assert tail == [None] * 4
        grad = classify(op.get_grad_output_quantizer(), dy, dx)
    return f".ok {len(roles)} {out} {grad}"


def extract():
    env = setup()

    def visit(name, fields, values=()):
        if not fields:
            return probe(env, name, *values)
        no, yes = (visit(name, fields[1:], (*values, b)) for b in (False, True))
        return no if no == yes else f"(if {fields[0]} then {yes} else {no})"

    keys = "forward backward compiling override train xq gq".split()
    output = "\n".join(f"  | .{name} => {visit(name,keys)}" for name in FACTORIES)
    return f"""-- Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
--
-- See LICENSE for license information.

namespace QuantizeCustom
inductive Factory where
  | {" | ".join(FACTORIES)}
  deriving DecidableEq

inductive Storage where
  | absent | bypass | current | e4 | e5 | alias | copy
  deriving DecidableEq

inductive Result where
  | invalid | unsupported | ok (calls : Nat) (output gradient : Storage)
  deriving DecidableEq

def observed ({" ".join(keys)} : Bool) : Factory → Result
{output}
end QuantizeCustom
"""


if __name__ == "__main__":
    Path("ExtractedConversionsCustom.lean").write_text(extract())

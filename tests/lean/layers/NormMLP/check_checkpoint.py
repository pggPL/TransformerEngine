# Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# See LICENSE for license information.

"""Execute checkpoint replay with actual autocast and delayed-scaling save/restore logic."""

from collections import deque
from contextlib import nullcontext
from itertools import product
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import patch

import check_quantized as q
from abstract import load


class Cell:
    def __init__(self, value):
        self.value = value

    def clone(self):
        return Cell(self.value)

    def copy_(self, other):
        self.value = other.value


def setup():
    env = q.setup()
    recipes = q.api.recipe_classes()
    env.update(
        deque=deque,
        in_fp8_activation_recompute_phase=lambda: False,
        is_graph_capturing=lambda: False,
        check_recipe_support=lambda r: None,
    )
    load(
        env, "quantization.py", ["autocast", "_has_delayed_scaling_state", "get_default_fp8_recipe"]
    )
    methods = (
        "get_autocast_state set_autocast_state get_fp8_recipe is_fp8_enabled is_first_fp8_module"
        " autocast_enter autocast_exit get_unique_autocast_key"
        " copy_forward_fp8_meta_tensors_for_recompute get_old_fp8_meta_tensors_for_recompute"
        " restore_fp8_meta_tensors".split()
    )
    manager = type("Manager", (), load(env, "quantization.py", methods, "FP8GlobalStateManager"))
    manager.fp8_graph_capturing = staticmethod(lambda: False)
    load(env, "module/_common.py", ["check_fp8_reduce_and_update"])
    names = ("DelayedScaling", "Float8CurrentScaling", "MXFP8BlockScaling")
    env.update({k: recipes[k] for k in names})
    return env, recipes, manager


def run(env, recipes, manager, c, mode):
    env["operands"] = {}
    env["clear_columnwise_cache"] = lambda x: None
    constructor = env["LayerNormMLP"]
    with patch.dict(
        env, LayerNormMLP=lambda *args, **kw: constructor(*args, checkpoint=c.replay, **kw)
    ):
        m, x = q.configure(env, recipes, "current" if c.delayed else c.recipe, c)
    recipe = (
        recipes["DelayedScaling"]() if c.delayed else env["FP8GlobalStateManager"].get_fp8_recipe()
    )
    state = NS(
        fp8_enabled=False,
        fp8_calibration=False,
        fp8_recipe=None,
        fp8_distributed_group=None,
        fp8_graph_capturing=False,
        is_first_fp8_module=False,
        autocast_arguments={},
        autocast_depth=0,
        fp8_tensors_recompute_buffer=[],
        global_amax_buffer=c.delayed,
    )
    manager.quantization_state = state
    env["get_device_compute_capability"] = lambda: (12, 0) if mode == "defaultCurrent" else (8, 9)
    env["check_mxfp8_support"] = lambda: (mode == "defaultMX", "")
    scaling = NS(scale=Cell("start"), amax_history=Cell("start"))
    m.fp8_meta = dict(scaling_fwd=scaling, recipe=recipe)
    rng = NS(cpu="start", cuda="start")
    env["_get_cuda_rng_state"] = lambda: rng.cuda
    env["_set_cuda_rng_state"] = lambda s: setattr(rng, "cuda", s)
    torch = env["torch"]
    torch.compiler.is_compiling = lambda: False
    torch.get_rng_state = lambda: rng.cpu
    torch.set_rng_state = lambda s: setattr(rng, "cpu", s)
    calls = []

    def update(forward):
        if forward:
            scaling.scale.value = scaling.amax_history.value = "next"

    manager.reduce_and_update_fp8_tensors = staticmethod(update)
    ctx = NS()
    ctx.save_for_backward = lambda *ts: setattr(ctx, "saved_tensors", ts)
    auto = env["_LayerNormMLP"]

    def apply(*args):
        torch.is_grad_enabled = lambda: False
        result = auto.forward(ctx, *args)
        torch.is_grad_enabled = lambda: True
        return result

    auto.apply = apply
    original = env["_layernorm_mlp_forward_impl"]

    def forward(a):
        assert manager.get_fp8_recipe() is recipe
        assert rng.cpu == rng.cuda == "start"
        assert scaling.scale.value == scaling.amax_history.value == "start"
        if a.recompute_for_bwd:
            assert not a.cache_weight and a.fc1_weight_workspace is a.fc2_weight_workspace is None
        result = original(a)
        if c.delayed:
            scaling.amax_history.value = "written"
        calls.append((a.recompute_for_bwd, result[0] is not None, env["stats"]))
        return result

    with patch.dict(env, FP8GlobalStateManager=manager, _layernorm_mlp_forward_impl=forward):
        with env["autocast"](recipe=recipe):
            output = m.forward(x, c.first if c.known else None)
        y, z = output if c.aux else (output, None)
        assert not c.delayed or scaling.scale.value == scaling.amax_history.value == "next"
        rng.cpu = rng.cuda = "later"
        context = (
            env["autocast"](enabled=False, recipe=recipes["Float8CurrentScaling"]())
            if mode == "explicitCurrent"
            else nullcontext()
        )
        with context:
            old = manager.get_autocast_state()
            torch.is_grad_enabled = lambda: False
            g = q.Value(y.shape, "a.g")
            aux = None if z is None else q.Value(z.shape, "a.residual")
            *grads, other = auto.backward(ctx, g, aux, None, None)
            assert other is ctx.backward_objects is None
            assert manager.get_autocast_state() == old
        assert rng.cpu == rng.cuda == "later"
        assert not any(state.fp8_tensors_recompute_buffer)
    assert len(calls) == 1 + c.replay and calls[0][:2] == (False, True)
    if c.replay:
        assert calls[1] == (True, False, calls[0][2])
    return (
        (scaling.scale.value, scaling.amax_history.value),
        [calls[0][2], y.term, q.option(z), *map(q.option, grads)],
    )


RECIPES = ("delayed", *q.RECIPES)
MODES = ("defaultDelayed", "defaultCurrent", "defaultMX", "explicitCurrent")


def emit():
    env, recipes, manager = setup()
    code = "import NormMLPQuantized\nnamespace NormMLP.Checkpoint\nopen Quantized Joint TELinear\n"
    code += "\ninductive Training where\n  | " + " | ".join(RECIPES) + "\n  deriving DecidableEq\n"
    code += "\ninductive Ambient where\n  | " + " | ".join(MODES) + "\n  deriving DecidableEq\n"
    code += "\ninductive Version where\n  | start | next | written\n  deriving DecidableEq\n"
    code += "\ndef observed : Training → Ambient → Bool → Version × Version\n"
    values = {}
    n = 0
    for recipe, mode, replay in product(RECIPES, MODES, (False, True)):
        states = set()
        for flags in product((False, True), repeat=len(q.MODES) + 1):
            c = q.profile(
                delayed=recipe == "delayed",
                recipe=recipe,
                replay=replay,
                **dict(zip([*q.MODES, "sharded"], flags)),
            )
            state, result = run(env, recipes, manager, c, mode)
            states.add(state)
            key = flags[:-1]
            assert values.setdefault(key, result) == result
            n += 1
        assert len(states) == 1
        scale, history = states.pop()
        code += f"  | .{recipe}, .{mode}, {str(replay).lower()} => (.{scale}, .{history})\n"
    names = ["c." + k for k in q.MODES]
    stats, *fields = [q.column(values, i, names) for i in range(10)]
    code += (
        """
def traced {m k n h : ℕ} (p : Layers m k n h) (t₁ : Tex n k) (t₂ : Tex k h)
    (q : Quantizers m k n h) (c : Profile) (a : Inputs m k n h) : Values m k n h :=
  let s := """
        + stats
        + "\n  ⟨"
        + ",\n   ".join(fields)
        + "⟩\n"
    )
    print(f"LayerNormMLP replay: {n} training profiles, {len(values)} distinct parameter profiles")
    return code + "\nend NormMLP.Checkpoint\n"


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("The extractor requires assertions")
    Path("ExtractedNormMLPCheckpoint.lean").write_text(emit())

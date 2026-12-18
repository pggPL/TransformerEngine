# Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# See LICENSE for license information.

"""Extract MXFP8 dispatch allocation policy, storage bounds, reuse and teardown."""

import ast
import builtins
import math
from itertools import product
from pathlib import Path
from types import SimpleNamespace as NS

from abstract import ROOT, load
from symbolic import boolean


class Dim(str):
    def __mul__(self, x):
        return Dim(f"({self} * {x})")

    def __rmul__(self, x):
        assert x == 1
        return self

    def __add__(self, x):
        return Dim(f"({self} + {x})")

    def __sub__(self, x):
        return Dim(f"({self} - {x})")

    def __floordiv__(self, x):
        return Dim(f"({self} / {x})")


class Quantizer:
    pass


def local_import(name, globals_, locals_, names, level):
    if not level:
        return builtins.__import__(name, globals_, locals_, names, level)
    assert level == 1 and name == "tensor.mxfp8_tensor"
    return NS(MXFP8Quantizer=Quantizer)


block = next(
    ast.literal_eval(n.value)
    for n in ast.parse((ROOT / "constants.py").read_text()).body
    if isinstance(n, ast.Assign) and ast.unparse(n.targets[0]) == "MXFP8_BLOCK_SCALING_SIZE"
)
env = dict(
    __name__=__name__,
    __builtins__={**vars(builtins), "__import__": local_import},
    math=math,
    MXFP8_BLOCK_SCALING_SIZE=block,
    _EP_GROUP="group",
    _BOOTSTRAP_SETTINGS={"max_tokens_per_rank": Dim("rows"), "hidden_dim": Dim("hidden")},
)
load(env, "utils.py", ["ceil_div", "round_up_to_nearest_multiple"])
Quantizer.get_scale_shape = load(
    env, "tensor/mxfp8_tensor.py", ["get_scale_shape"], "MXFP8Quantizer"
)["get_scale_shape"]
load(env, "ep.py", ["_get_or_create_dispatch_window", "_dispatch_window_view", "ep_finalize"])
quant = Quantizer()


class Allocation:
    def __init__(self, shape, dtype, group, *, device):
        assert (dtype, group, device) == ("u8", "group", "gpu")
        (self.size,) = shape

    def __getitem__(self, key):
        return key


lines = ["import MoEWindowSpec", "", "namespace MoE.Window"]
flags = (False, True)
sizes = set()
lines.append(
    "\ndef action (present supported capture : Bool) : Action :=\n  match present,supported,capture"
    " with"
)
for present, supported, capture in product(flags, repeat=3):
    previous = object() if present else None
    resident = []
    env.update(
        _SYM_DISPATCH_BUFFERS=previous,
        tex=NS(ep_zero_copy_supported=lambda: supported),
        torch=NS(uint8="u8", cuda=NS(is_current_stream_capturing=lambda: capture)),
        symm_mem_alloc=Allocation,
        mark_not_offload=resident.append,
    )
    try:
        result = env["_get_or_create_dispatch_window"]("gpu", quant)
    except RuntimeError as err:
        assert "warmup" in str(err) and not resident
        decision = "reject"
    else:
        assert result is env["_SYM_DISPATCH_BUFFERS"]
        if result is None:
            decision = "direct"
        elif result is previous:
            decision = "reuse"
        else:
            decision = "allocate"
            data, scales = result
            (window,) = resident
            assert (
                data.start is data.step is scales.stop is scales.step is None
                and data.stop == scales.start
            )
            sizes.add((window.size, data.stop))
    lines.append(
        f"  | {str(present).lower()}, {str(supported).lower()}, {str(capture).lower()} =>"
        f" .{decision}"
    )
((size, split),) = sizes
lines.append(f"\ndef allocated (rows hidden : Nat) := {size}")
lines.append(f"\ndef data (rows hidden : Nat) := {split}")

functions = {
    n.name: n
    for n in ast.parse((ROOT / "ep.py").read_text()).body
    if isinstance(n, ast.FunctionDef)
}
storage = functions["_mxfp8_storage"]
(guard,) = [n for n in storage.body if isinstance(n, ast.If)]
assert isinstance(guard.body[0], ast.Raise)
assert "scale_shape = quantizer.get_scale_shape(shape, False)" in map(ast.unparse, storage.body)
shape = Dim("rows"), Dim("hidden")
test = boolean(
    guard.test,
    {
        "data.numel() < math.prod(shape)": f"decide (d < {math.prod(shape)})",
        "scales.numel() < math.prod(scale_shape)": (
            f"decide (s < {math.prod(quant.get_scale_shape(shape,False))})"
        ),
    },
)
lines.append(f"\ndef rejects (rows hidden d s : Nat) : Bool := {test}")

view = functions["_dispatch_window_view"]
assert "key = (shape, dtype)" in map(ast.unparse, view.body)
(guard,) = [n for n in view.body if isinstance(n, ast.If)]
test = boolean(
    guard.test,
    {
        "_SYM_DISPATCH_VIEW is None": "old.isNone",
        "_SYM_DISPATCH_VIEW[0] != key": "(old != some key)",
    },
)
lines.append(f"\ndef refresh (old : Option Key) (key : Key) : Bool := {test}")
for previous in (None, ((3, 512), 1), ((3, 512), 2), ((4, 512), 1)):
    old = object()
    env["_SYM_DISPATCH_VIEW"] = None if previous is None else (previous, old)
    env["_mxfp8_storage"] = lambda *args: object()
    result = env["_dispatch_window_view"]((3, 512), 1, quant)
    assert env["_SYM_DISPATCH_VIEW"] == (((3, 512), 1), result)
    assert (result is old) == (previous == ((3, 512), 1))


def finalize(fail):
    def finish():
        if fail:
            raise RuntimeError("finalize")

    env.update(
        _BOOTSTRAPPED=True,
        _SYM_DISPATCH_BUFFERS=object(),
        _SYM_DISPATCH_VIEW=object(),
        release_symm_mem_pool=lambda: None,
        tex=NS(ep_finalize=finish),
    )
    try:
        env["ep_finalize"]()
    except RuntimeError as err:
        assert fail and str(err) == "finalize"
    assert not env["_BOOTSTRAPPED"] and env["_BOOTSTRAP_SETTINGS"] is env["_EP_GROUP"] is None
    return str(
        env["_SYM_DISPATCH_BUFFERS"] is not None or env["_SYM_DISPATCH_VIEW"] is not None
    ).lower()


lines.append(
    f"\ndef retained (failure : Bool) : Bool := if failure then {finalize(True)} else"
    f" {finalize(False)}"
)
Path("ExtractedMoEWindow.lean").write_text("\n".join(lines + ["", "end MoE.Window", ""]))

# Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# See LICENSE for license information.

"""Extract constructor validation, MXFP8 dimensions and recipe-dependent grouped dispatch."""

import queue
from itertools import product
from pathlib import Path
from types import SimpleNamespace as NS

from abstract import discard, load
from layers.Delta.check_admission import Decisions, Dim
from layers.GroupedOps import extract as src

HEADER = """-- Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
--
-- See LICENSE for license information.

namespace GroupedOps.Public

inductive Recipe where | plain | custom | delayed | current | block | mx | nv

structure Sizes where
  groups : Nat
  input : Nat
  output : Nat
  axis : Int
  explicitAlign : Bool
  alignment : Nat
  validType : Bool

structure Input where
  groups : Nat
  features : Nat
  rank : Nat
  rows : Nat
  validType : Bool
  same : Bool
  cuda : Bool
  quantized : Bool
  compute : Bool
  overrideGrad : Bool
  dw : Bool

structure Platform where
  capability : Nat
  version : Nat
  half : Bool
  e4m3 : Bool
  disableRHT : Bool
  rowActivations : Bool
  rowWeights : Bool
  no4over6 : Bool

structure Routing where
  singleWeight : Bool
  singleBias : Bool
  fused : Bool
  buffer : Bool
  countOK : Bool
"""

RECIPES = ("plain", "custom", "delayed", "current", "block", "mx", "nv")


class Number(Dim):
    def __mul__(self, value):
        return Number(self.decide, f"({self.term} * {self.fmt(value)})")

    def __ge__(self, value):
        return self.decide(f"{self.fmt(value)} ≤ {self.term}")


class Capability:
    def __init__(self, decide):
        self.decide = decide

    def __le__(self, other):
        return self.decide(f"h.capability ≤ {other[0]*10+other[1]}")

    def __ge__(self, other):
        return self.decide(f"{other[0]*10+other[1]} ≤ h.capability")

    def __lt__(self, other):
        return not self >= other


class Module:
    def __init__(self):
        self._parameters = {}

    def register_parameter(self, name, t):
        self._parameters[name] = t
        setattr(self, name, t)

    def pre_fuser_forward(self, **kw):
        pass


class Tensor:
    def __init__(self, *shape, device, dtype):
        self.shape = shape
        self.device = device
        self.dtype = dtype

    def is_contiguous(self):
        return True


def setup():
    torch = NS(
        nn=NS(Parameter=lambda t: t),
        Tensor=Tensor,
        empty=Tensor,
        float32="f",
        float16="h",
        bfloat16="b",
        int64="long",
        device=lambda kind, i: NS(type=kind, index=i),
    )
    env = dict(
        torch=torch,
        queue=queue,
        BasicOperation=Module,
        canonicalize_device=lambda device: device,
        canonicalize_dtype=lambda dtype: dtype,
        warn_if_single_grouped_parameters=discard,
        get_default_init_method=discard,
        os=NS(environ={}),
        FP8GlobalStateManager=NS(with_fp8_parameters=lambda: False),
        functools=NS(lru_cache=lambda f: f),
        RecipeFormat=NS(E4M3="e4m3"),
        tex=NS(),
        maybe_autocast_dtype=lambda default_dtype: default_dtype,
        OUTPUT_BUFFER_KEY="out",
        MXFP8TensorStorage=type("MX", (), {}),
    )
    load(env, "module/_common.py", ["WeightGradStore"])
    load(
        env,
        src.SRC / "grouped_linear.py",
        [
            "GroupedLinear",
            "_default_split_alignment",
            "is_op_fuser_grouped_tensor_path_supported",
            "_is_op_fuser_grouped_tensor_path_supported",
        ],
    )
    env["_HIGH_PRECISION_DTYPES"] = (torch.float32, torch.float16, torch.bfloat16)
    load(env, src.SRC / "batched_linear.py", ["BatchedLinear"])
    return env


def constructor(env, batch, dtype, decide):
    dims = [Number(decide, "c." + name) for name in ("groups", "input", "output")]
    kw = dict(dtype=dtype if decide("c.validType") else "i", device=NS(type="meta"))
    if batch:
        obj = env["BatchedLinear"](*dims, input_batch_dim=Number(decide, "c.axis"), **kw)
        assert tuple(x.term for x in obj.weight.shape) == ("c.groups", "c.output", "c.input")
    else:
        align = Number(decide, "c.alignment") if decide("c.explicitAlign") else None
        obj = env["GroupedLinear"](*dims, split_alignment=align, **kw)
        assert obj.split_alignment is align
        assert tuple(x.term for x in obj.weight0.shape) == ("c.output", "c.input")


def projections(env):
    for delay, fuse, bias, sw, sb, scaled in product(src.BITS, repeat=6):
        obj = env["GroupedLinear"](
            3,
            128,
            256,
            delay_wgrad_compute=delay,
            accumulate_into_main_grad=fuse,
            bias=bias,
            single_grouped_weight=sw,
            single_grouped_bias=sb,
            scale_bias=scaled,
            device=NS(type="meta"),
            dtype="b",
        )
        assert (obj.single_grouped_weight, obj.single_grouped_bias, obj.need_backward_dw()) == (
            sw,
            sb,
            delay,
        )
        assert obj.num_extra_inputs == 1 + (bias and scaled)
        assert obj._accumulate_into_main_grad == fuse
        if sw:
            obj.register_parameter("weight", NS())
        for i in range(3):
            weight = obj.weight if sw else getattr(obj, f"weight{i}")
            assert getattr(weight, "skip_backward_post_hook", False) == delay
            assert not getattr(getattr(obj, f"bias{i}"), "skip_backward_post_hook", False)


def batch_input(env, axis, dtype, decide):
    dims = [Number(decide, "c." + name) for name in ("groups", "input", "output")]
    device = NS(type="cuda")
    obj = env["BatchedLinear"].__new__(env["BatchedLinear"])
    obj.batch_size, obj.in_features, obj.out_features = dims
    obj.input_batch_dim = axis
    obj.weight = Tensor(dims[0], dims[2], dims[1], device=device, dtype=dtype)
    obj.use_bias = False
    inp = Tensor(
        device=device if decide("x.cuda") else NS(type="cpu"),
        dtype=dtype if decide("x.validType") else "i",
    )
    env["is_quantized_tensor"] = lambda t: t is inp and decide("x.quantized")
    env["devices_match"] = lambda x, y: decide("x.same")
    inp.ndim = Number(decide, "x.rank")
    inp.size = lambda i: Number(decide, {axis: "x.groups", -1: "x.features"}[i])

    class Numel:
        def __floordiv__(self, den):
            assert den.term == "(c.groups * c.input)"
            return Number(decide, "x.rows")

    inp.numel = Numel
    rows = obj._validate_input(inp)
    obj._validate_parameters()
    assert rows.term == "x.rows"


def batch_recipe(env, decide):
    obj = env["BatchedLinear"].__new__(env["BatchedLinear"])
    obj.batch_size = Number(decide, "c.groups")
    obj.in_features = Number(decide, "c.input")
    obj.out_features = Number(decide, "c.output")
    obj.get_quantizer = lambda *a: NS(set_usage=discard)
    recipe = NS(backward_override="high" if decide("x.overrideGrad") else None)
    env["FP8GlobalStateManager"] = NS(
        is_fp8_enabled=lambda: decide("x.compute"), get_fp8_recipe=lambda: recipe
    )
    env["is_quantized_tensor"] = lambda t: False
    obj.pre_fuser_forward(requires_grad=True)
    if decide("x.compute") and decide("mx"):
        obj._validate_mxfp8_dimensions(
            Number(decide, "x.rows"), with_columnwise_input=decide("x.dw")
        )


def route(env, decide):
    obj = env["GroupedLinear"].__new__(env["GroupedLinear"])
    obj.num_groups = 3
    obj._accumulate_into_main_grad = decide("p.fused")
    obj.weight = obj.weight0 = NS(
        device="gpu",
        dtype="b",
        requires_grad=True,
        main_grad=object() if decide("p.buffer") else None,
    )
    obj._scale_bias = False
    obj.single_grouped_weight = decide("p.singleWeight")
    obj.single_grouped_bias = decide("p.singleBias")
    obj.split_alignment = 128
    obj.get_quantizer = discard
    seen = []

    def visit(graph):
        seen.append(graph)
        return None, None

    obj._fuser_forward_grouped_tensor = lambda **kw: visit(True)
    obj._fuser_forward_split_quantize = lambda **kw: visit(False)
    obj.fuser_forward_save_ctx = discard
    split = NS(numel=lambda: 3 if decide("p.countOK") else 2, dtype="long", device="gpu")
    env["FP8GlobalStateManager"] = NS(is_fp8_enabled=lambda: False)
    env["is_op_fuser_grouped_tensor_path_supported"] = lambda *a, **kw: decide("graph")
    obj.fuser_forward(
        [NS(requires_grad=True)],
        NS(),
        basic_op_extra_inputs=[(split,)],
        basic_op_kwargs=[{}],
        prev_op_grad_output_quantizer=None,
        next_op_input_quantizer=None,
    )
    assert seen == [decide("graph")]


def supported(env, recipe, dtype, decide):
    kind = type(
        "Recipe",
        (),
        {
            n: staticmethod(lambda t=k: recipe == t)
            for k, n in zip(
                RECIPES[1:],
                (
                    "custom",
                    "delayed",
                    "float8_current_scaling",
                    "float8_block_scaling",
                    "mxfp8",
                    "nvfp4",
                ),
                strict=True,
            )
        },
    )
    obj = kind() if recipe != "plain" else None
    if recipe == "nv":
        obj.fp8_format = "e4m3" if decide("h.e4m3") else "other"
        obj.row_scaled_activation = decide("h.rowActivations")
        obj.row_scaled_weight = decide("h.rowWeights")
        obj.disable_rht = decide("h.disableRHT")
        obj.nvfp4_4over6 = "none" if decide("h.no4over6") else "other"
    env["get_device_compute_capability"] = lambda dev: Capability(decide)
    env["tex"].get_cublasLt_version = lambda: Number(decide, "h.version")
    dev = NS(index=7)
    alignment = Number(decide, "c.alignment") if decide("c.explicitAlign") else None
    if not env["is_op_fuser_grouped_tensor_path_supported"](
        obj, dtype if decide("h.half") else "f", alignment, dev
    ):
        raise ValueError


def main():
    env = setup()
    projections(env)
    lines = [HEADER, "def construct (c : Sizes) : Bool → Prop"]
    for batch in src.BITS:
        (expr,) = {
            Decisions().render(lambda d: constructor(env, batch, t, d)) for t in ("b", "h", "f")
        }
        lines.append(f"  | {str(batch).lower()} => {expr}")
    (check,) = {
        Decisions().render(lambda d: batch_input(env, axis, t, d))
        for t, axis in product(("b", "h", "f"), (0, -2))
    }
    lines.extend(
        [
            "def validate (c : Sizes) (x : Input) : Prop :=",
            "  " + check,
            "def recipeOK (c : Sizes) (x : Input) (mx : Bool) : Prop :=",
            "  " + Decisions().render(lambda d: batch_recipe(env, d)),
            "def supports (c : Sizes) (h : Platform) : Recipe → Prop",
        ]
    )
    for recipe in RECIPES:
        (term,) = {Decisions().render(lambda d: supported(env, recipe, t, d)) for t in ("b", "h")}
        lines.append(f"  | .{recipe} => {term}")
    lines.extend(
        [
            "def dispatched (p : Routing) (graph : Bool) : Prop :=",
            "  " + Decisions().render(lambda d: route(env, d)),
            "end GroupedOps.Public",
        ]
    )
    Path("ExtractedGroupedOpsAdmission.lean").write_text("\n".join([*lines, ""]))


if __name__ == "__main__":
    main()

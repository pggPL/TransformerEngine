# Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# See LICENSE for license information.

"""Two discrete experts with independent gradient and overwrite flags."""

import queue
from itertools import product
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import patch

from abstract import load, discard
from layers.Grouped import extract as common
from layers.GroupedOps import extract as src
from layers.GroupedOps.check_admission import setup
from layers.GroupedOps.check_delayed import legacy

HEADER = """-- Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
--
-- See LICENSE for license information.

namespace GroupedOps.Mixed

structure Flags where
  graph : Bool
  delayed : Bool
  fuse : Bool
  first : Bool
  second : Bool
  replace0 : Bool
  replace1 : Bool

structure Write (W : Type) where
  returned : Option W
  explicit : Option W
  main : W
"""


class Fuser:
    num_extra_inputs = 1
    _num_basic_ops = 1
    recipe_type = backward_override = None
    forward_backward_fusion_functions = forward_fusion_functions = backward_fusion_functions = ()

    def __init__(self, ops):
        self._basic_ops = ops
        self._fused_ops_cache = {}

    @staticmethod
    def _apply_fusions(ops, *a, **kw):
        return ops

    @staticmethod
    def _map_to_basic_ops(ops, *a):
        return ops

    def __call__(self, x, *args, **kw):
        self.maybe_fuse_ops(x.requires_grad, None, x, [args])
        return x


def admission():
    env = setup()
    env["BasicOperation"].pre_first_fuser_forward = discard
    env.update(
        devices_match=lambda x, y: x == y,
        OperationFuser=Fuser,
        FusibleOperation=env["GroupedLinear"],
    )
    Fuser.maybe_fuse_ops = load(env, "ops/fuser.py", ["maybe_fuse_ops"], "OperationFuser")[
        "maybe_fuse_ops"
    ]
    seq = load(
        env,
        "ops/sequential.py",
        ["_make_module_groups", "forward", "_resolve_op_kwargs"],
        "Sequential",
    )
    container = type("Sequential", (), seq)

    def accept(warm, first, second):
        layer = env["GroupedLinear"](2, 1, 1, dtype="b", device=NS(type="meta"), bias=False)
        layer.reset_recipe_state = discard
        for w in (layer.weight0, layer.weight1):
            w.requires_grad = True
            w.data = w
        model = container()
        model._module_groups = None
        model._modules = {"0": layer}
        if warm:
            model.forward(NS(requires_grad=False), None)
        layer.weight0.requires_grad = first
        layer.weight1.requires_grad = second
        try:
            model.forward(NS(requires_grad=True), None)
        except RuntimeError as err:
            if "requires_grad" not in str(err):
                raise
            return "false"
        return "true"

    return accept


class Done(Exception):
    pass


class Capture:
    def __init__(self):
        self.store = load(dict(queue=queue), "module/_common.py", ["WeightGradStore"])[
            "WeightGradStore"
        ]

    def methods(self, env, file, names, owner=None):
        if owner != "GroupedLinear":
            return load(env, file, names, owner)
        methods = load(
            env,
            file,
            [
                *names,
                "need_backward_dw",
                "backward_dw",
                "_trigger_wgrad_accumulation_and_reduce_hooks",
            ],
            owner,
        )
        env["general_grouped_gemm"] = legacy
        fwd, bwd = methods["fuser_forward"], methods["fuser_backward"]

        def forward(layer, *a, **kw):
            layer.weight1.requires_grad = self.second
            layer.weight1.overwrite_main_grad = self.replace1
            return fwd(layer, *a, **kw)

        def backward(layer, *a, **kw):
            layer.wgrad_store = self.store(self.delayed)
            layer.wgrad_accumulation_and_reduce_hooks = []
            for w in layer._get_weight_tensors():
                w.grad = None
            _, [grads], _ = bwd(layer, *a, **kw)
            if self.delayed:
                for tensors, _ in layer.wgrad_store.context.queue:
                    x = tensors[0]
                    if isinstance(x, src.Group):
                        x.columnwise_data = x.scale_inv = x.columnwise_scale_inv = None
                layer.backward_dw()
            w = layer.weight1
            assert grads[1] is None or w.grad is None
            raise Done(src.option(grads[1]), src.option(w.grad), w.main_grad.term)

        methods.update(fuser_forward=forward, fuser_backward=backward)
        return methods

    def run(self, graph, delayed, fuse, first, second, replace0, replace1):
        self.second, self.replace1, self.delayed = second, replace1, delayed
        config = NS(graph=graph, bias=False, scaled=False, dw=first, overwrite=replace0, fuse=fuse)
        try:
            src.grouped(config, False, False)
        except Done as done:
            return tuple(
                t.replace("(k.nt p1.x p1.g)", "delta").replace("p1.main", "old") for t in done.args
            )
        raise AssertionError


def main():
    lines = [HEADER]
    accept = admission()
    checks = [accept(*bits) for bits in product(src.BITS, repeat=3)]
    gate = src.branch(checks, ["warm", "first", "second"]).replace("c.warm", "warm")
    lines.append(f"def accepted (c : Flags) (warm : Bool) := {gate}")
    flags = "graph delayed fuse first second replace0 replace1".split()
    cap = Capture()
    sizes = dict(SIZES=(1, 1), N=2, K=1, M=1)
    with patch.multiple(src, load=cap.methods, **sizes), patch.multiple(common, **sizes):
        values = [cap.run(*bits) for bits in product(src.BITS, repeat=len(flags))]
    lines.append("def actual {W : Type} [Add W] (c : Flags) (old delta : W) : Write W where")
    for key, col in zip(("returned", "explicit", "main"), zip(*values), strict=True):
        lines.append(f"  {key} := {src.branch(col,flags)}")
    Path("ExtractedGroupedOpsMixed.lean").write_text(
        "\n".join([*lines, "end GroupedOps.Mixed", ""])
    )


if __name__ == "__main__":
    main()

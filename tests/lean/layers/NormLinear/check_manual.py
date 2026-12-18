# Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# See LICENSE for license information.

"""Follow the TE manual FSDP tensor scatter and gather through the public returns."""

import math
from pathlib import Path
from types import SimpleNamespace as NS

from abstract import Tensor, load


class Buffer(Tensor):
    def copy_(self, src):
        assert self.shape == src.shape and self.dtype == src.dtype

    def view(self, shape):
        assert math.prod(shape) == math.prod(self.shape)
        return Buffer(shape, self.dtype)


def install_scatter(env):
    def gather(dst, src, group):
        assert dst.shape == (src.shape[0] * group,) and dst.dtype == src.dtype

    def set_data(tensor, data):
        tensor.shape = data.shape
        tensor.data = data

    def scatter(group, *tensors):
        for t in tensors:
            if isinstance(t, Tensor):
                t.data = Source(t.shape, t.dtype)
        return fs["_fsdp_scatter_tensors"](group, *tensors)

    class Source(Tensor):
        def view(self, dim):
            assert dim == -1
            return self

        def __getitem__(self, key):
            width = len(range(math.prod(self.shape))[key])
            return Buffer((width,), self.dtype)

    torch = NS(
        Tensor=Tensor,
        cuda=NS(current_device=lambda: 0),
        numel=lambda t: math.prod(t.shape),
        distributed=NS(all_gather_into_tensor=gather),
        empty=lambda size, dtype, **kw: Buffer((size,), dtype),
    )
    fs = dict(
        torch=torch,
        QuantizedTensor=env.get("QuantizedTensor", ()),
        get_distributed_world_size=lambda p: p,
        get_distributed_rank=lambda p: 0,
        safely_set_viewless_tensor_data=set_data,
    )
    load(
        fs,
        "distributed.py",
        [
            "_fsdp_targets",
            "_fsdp_scatter_tensors",
            "_fsdp_gather_tensors",
            "split_tensor_into_1d_equal_chunks",
            "gather_split_1d_tensor",
        ],
    )
    env.update(_fsdp_scatter_tensors=scatter, _fsdp_gather_tensors=fs["_fsdp_gather_tensors"])


class Mismatch(Exception):
    pass


def emit():
    if not __debug__:
        raise RuntimeError("The extractor requires Python assertions")
    from unittest.mock import patch
    from layers.NormLinear import check_admission as public
    from layers.NormLinear import correctness as layer
    from symbolic import explore, render
    from values import Value

    env, scope = public.setup()
    install_scatter(env)
    eager = env["_LayerNormLinear"]
    layer.M = layer.K = layer.N = 16
    torch = env["torch"]

    def run(flags):
        settings = dict(flags, dx=True)
        c, model, x = public.fresh(env, scope, settings, layer.configure)
        model.fsdp_group = (2 if c.pair else 1) if c.manual else None
        model.layer_norm_weight.requires_grad = c.dw
        if not c.rms:
            model.layer_norm_bias.requires_grad = c.dw
        ctx = NS()
        ctx.save_for_backward = lambda *xs: setattr(ctx, "saved_tensors", xs)

        def apply(*args):
            torch.is_grad_enabled = lambda: False
            return eager.forward(ctx, *args)

        eager.apply = apply
        output = model.forward(x)
        y, z = output if isinstance(output, tuple) else (output, None)
        assert y.shape == (16, 16)
        shape = "none" if z is None else f"(some {list(z.shape)})"
        gn = None if z is None else Value(z.shape, "a.gn")
        add = Value.__add__

        def residual(self, other):
            if other is gn and self.shape == (16, 16) and other.shape in ((256,), (128,)):
                raise Mismatch
            return add(self, other)

        with patch.object(Value, "__add__", residual):
            try:
                dx, _, _, dw, _, _ = eager.backward(ctx, Value(y.shape, "a.g"), gn, None, None)
            except RuntimeError as err:
                if str(err) != "FSDP buffer and shape presence must agree.":
                    raise
                return shape, ".presence"
            except Mismatch:
                return shape, ".residual"
        assert dx.shape == x.shape
        assert (dw is not None) == bool(c.dw)
        assert dw is None or dw.shape == (16, 16)
        return shape, ".ok"

    flags = "manual pair rms returnNorm dw".split()
    terms, count = explore(flags, run)
    print("LayerNormLinear manual FSDP", count, "paths")
    shape, result = map(render, terms)
    Path("ExtractedNormLinearManual.lean").write_text(
        "import NormLinearManualSpec\n\nnamespace NormLinearManual\n"
        "def actual (c : Request) : Option (List Nat) × Status :=\n"
        f"  ({shape},\n   {result})\nend NormLinearManual\n"
    )


if __name__ == "__main__":
    emit()

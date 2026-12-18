# Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# See LICENSE for license information.

"""Check downstream block quantizers across registered normalization outputs."""

from itertools import product
from pathlib import Path

import blocks
from abstract import B, F
from layers.Norms.correctness import setup
from layers.Norms.correctness_fp8 import setup as float8_setup
from layers.Norms.fuser import context
from layers.Norms.fuser_proof_ops import Plain, Storage, strides
from metadata import Dim


MODES = ("block1", "block2Input", "mx8", "mx4", "nv4", "nvRow", "nvSingle")


class Output(Storage):
    def __init__(self, shape, dtype, inner):
        self.shape = shape
        self.dtype = dtype
        self.inner = inner
        self.__dict__.update(inner)

    def __tensor_flatten__(self):
        return list(self.inner), {}

    @classmethod
    def __tensor_unflatten__(cls, inner, meta, outer, stride):
        assert stride == strides(outer)
        return cls(outer, meta["dtype"], inner)

    def __eq__(self, other):
        return self.inner.keys() == other.inner.keys() and all(
            self.inner[k] is other.inner[k] for k in self.inner
        )


def native(q, x):
    tensors = q.layout(x, q)
    inner = {}
    for name, _ in tensors._INNER_TENSORS:
        buf = getattr(tensors, name)
        if buf is not None:
            inner[name] = Plain(buf.shape, buf.dtype)
    return q.storage(x.shape, x.dtype, inner)


def environment(name, file):
    env = setup(name, file)
    float8_setup(env)
    blocks.install(env)
    env["QuantizedTensorStorage"] = Storage
    env["_is_opaque_constant_type"] = lambda cls: issubclass(cls, blocks.BlockQuantizer)
    env["torch"].uint8 = "u8"
    for _, (key, storage) in blocks.TYPES.items():
        cls = env[key]
        cls.layout = env[storage]
        cls.storage = type("Layout", (Output,), {"_INNER_TENSORS": cls.layout._INNER_TENSORS})
        cls.native_output = native
        cls.create_metadata = lambda self, shape, *, dtype, requires_grad: dict(
            dtype=dtype, cls=self.storage
        )
    return env


def observe(env, cls, recipe, column, train, path):
    context(env, train, path != "eager", True)
    env.update(payloads=[], fake=path == "fake")
    q = blocks.quantizer(env, recipe, "input")
    q.columnwise_usage = column
    shape = (Dim("d.s"), Dim("d.n"))
    x = Plain(shape, F)
    op = cls(shape[-1:], dtype=F)
    ctx = env["OperationContext"](requires_grad=train)
    y, [()] = op.fuser_forward(
        [ctx],
        x,
        basic_op_extra_inputs=[()],
        prev_op_grad_output_quantizer=None,
        next_op_input_quantizer=q,
        basic_op_kwargs=[{}],
        use_custom_ops=path != "eager",
    )
    assert q.columnwise_usage == column and y.shape == shape and y.dtype == B
    if isinstance(y, Plain):
        buffers = [y]
        term = ".plain (dense [d.s,d.n]) .bf16 d.device"
    else:
        buffers = list(y.inner.values())
        assert len({t.term for t in buffers}) == len(buffers)
        terms = []
        for key, t in y.inner.items():
            assert t.stride == strides(t.shape) and t.device.type == "cuda"
            terms.append(f"⟨.{key[1:]},dense [{', '.join(map(str,t.shape))}],.{t.dtype},d.device⟩")
        term = f".quantized [d.s,d.n] .bf16 d.device .{q.kind} .output [{', '.join(terms)}]"
    if path != "eager":
        [payload] = env["payloads"]
        expected = [*buffers, *(ctx.to_save or ())]
        assert all(t is b for t, b in zip(payload, expected, strict=True))
    return term


if __name__ == "__main__":
    envs = {
        k: environment(k, file) for k, file in (("LayerNorm", "layer_norm"), ("RMSNorm", "rmsnorm"))
    }
    code = (
        """-- Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
--
-- See LICENSE for license information.

import Metadata

namespace NormBlocks
open LinearMeta
inductive Recipe where
  | """
        + " | ".join(MODES)
        + "\n"
    )
    for side in ("eager", "real", "fake"):
        code += f"\ndef {side} (d : Dims) : Recipe → Bool → Slot\n"
        for recipe, column in product(MODES, (False, True)):
            outcomes = {
                observe(env, cls, recipe, column, train, side)
                for name, env in envs.items()
                for cls in (env["basic"], env[name])
                for train in (False, True)
            }
            assert len(outcomes) == 1
            code += f"  | .{recipe}, {str(column).lower()} => {outcomes.pop()}\n"
    Path("ExtractedNormsBlocks.lean").write_text(code + "\nend NormBlocks\n")

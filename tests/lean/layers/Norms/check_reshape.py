# Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# See LICENSE for license information.

"""Check multi-axis normalization against the downstream block storage view guards."""

import ast
from itertools import product
from pathlib import Path

import blocks
from abstract import B, F, load
from layers.Norms.check_blocks import MODES, environment, native
from layers.Norms.fuser import context
from layers.Norms.fuser_proof import method
from layers.Norms.fuser_proof_ops import Plain


class Buffer(Plain):
    def view(self, *shape):
        if len(shape) == 1 and isinstance(shape[0], (tuple, list)):
            shape = tuple(shape[0])
        return super().view(shape)


def storage(q, x):
    obj = native(q, x)
    obj._quantizer = q
    obj._is_2D_scaled = q.block_scaling_dim == 2
    obj._dtype = x.dtype
    obj._fp8_dtype = obj._fp4_dtype = obj._scale_dtype = None
    obj._with_gemm_swizzled_scales = False
    obj._row_scaled_nvfp4 = q.row_scaled_nvfp4
    obj._nvfp4_use_4over6 = False
    obj._nvfp4_e4m3_max = 0
    for key, _ in obj._INNER_TENSORS:
        setattr(obj, key, obj.inner.get(key))
    t = obj._rowwise_data
    obj._rowwise_data = Buffer(t.shape, t.dtype)
    return obj


def wrap(*args, **kw):
    if args:
        row, scale, col, ct, _, q, _ = args
        kw.update(
            rowwise_data=row,
            rowwise_scale_inv=scale,
            columnwise_data=col,
            columnwise_scale_inv=ct,
            quantizer=q,
        )
    q = kw["quantizer"]
    inner = {k: kw[k[1:]] for k, _ in q.layout._INNER_TENSORS if kw[k[1:]] is not None}
    shape = kw["rowwise_data"].shape
    if q.kind == "nvfp4":
        shape = (*shape[:-1], shape[-1] * 2)
    return q.storage(shape, kw["fake_dtype"], inner)


def setup(name, file):
    env = environment(name, file)
    for kind, (q, store) in blocks.TYPES.items():
        if kind == "mxfp4":
            continue
        cls = env[q]
        cls.native_output = storage
        cls.storage.size = lambda self: self.shape
        path = f"tensor/storage/{kind}_tensor_storage.py"
        cls.storage.view = load(env, path, ["view"], store)["view"]
        env[store] = wrap
    return env


def constraint(env, recipe):
    q = blocks.quantizer(env, recipe, "input")
    if env["get_fused_normalization_quantizer"](q) is None:
        return "true"
    owner = blocks.TYPES[q.kind][1]
    stmt = method(f"tensor/storage/{q.kind}_tensor_storage.py", owner, "view")
    guards = [
        n
        for n in ast.walk(stmt)
        if isinstance(n, ast.If)
        and isinstance(n.body[0], ast.Raise)
        and "cur_shape" in ast.unparse(n.test)
    ]
    if len(guards) > 1:
        [block] = [
            n
            for n in stmt.body
            if isinstance(n, ast.If) and ast.unparse(n.test) == "self._is_2D_scaled"
        ]
        [guard] = block.body if q.block_scaling_dim == 2 else block.orelse
        assert guard in guards
    else:
        [guard] = guards
    return {
        "shape[-1] != cur_shape[-1]": "(n == p * n)",
        "shape[-2:] != list(cur_shape)[-2:]": "([p,n] == [m,p * n])",
    }[ast.unparse(guard.test)]


def run(env, cls, recipe, singleton, train, side):
    context(env, train, side != "eager", True)
    env.update(payloads=[], fake=side == "fake")
    q = blocks.quantizer(env, recipe, "input")
    q.columnwise_usage = False
    shape = (128, 1 if singleton else 2, 128)
    op = cls(shape[-2:], dtype=F)
    ctx = env["OperationContext"](requires_grad=train)
    try:
        y, [()] = op.fuser_forward(
            [ctx],
            Plain(shape, F),
            basic_op_extra_inputs=[()],
            prev_op_grad_output_quantizer=None,
            next_op_input_quantizer=q,
            basic_op_kwargs=[{}],
            use_custom_ops=side != "eager",
        )
    except RuntimeError as err:
        assert "cannot reshape the inner" in str(err) or "does not support reshaping inner" in str(
            err
        )
        return ".invalidView"
    assert y.shape == shape and y.dtype == B
    if isinstance(y, Plain):
        return ".dense"
    assert y._rowwise_data.shape == (*shape[:-1], 64 if q.kind == "nvfp4" else 128)
    return ".packed"


if __name__ == "__main__":
    envs = {k: setup(k, file) for k, file in (("LayerNorm", "layer_norm"), ("RMSNorm", "rmsnorm"))}
    code = """-- Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
--
-- See LICENSE for license information.

import ExtractedNormsBlocks
namespace NormReshape
open NormBlocks
inductive Result where
  | dense | packed | invalidView
  deriving DecidableEq
"""
    code += "\ndef allowed (m p n : Nat) : Recipe → Bool\n"
    for recipe in MODES:
        [guard] = {constraint(env, recipe) for env in envs.values()}
        code += f"  | .{recipe} => {guard}\n"
    for side in ("eager", "real", "fake"):
        code += f"\ndef {side} : Recipe → Bool → Result\n"
        for recipe, singleton in product(MODES, (False, True)):
            outputs = {
                run(env, cls, recipe, singleton, train, side)
                for name, env in envs.items()
                for cls in (env["basic"], env[name])
                for train in (False, True)
            }
            [result] = outputs
            code += f"  | .{recipe}, {str(singleton).lower()} => {result}\n"
    Path("ExtractedNormsReshape.lean").write_text(code + "\nend NormReshape\n")

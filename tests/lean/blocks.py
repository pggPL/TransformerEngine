# Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# See LICENSE for license information.

"""Native allocation contracts and Python layouts for block quantizers."""

import ast
import copy
import math

from abstract import F, ROOT, Tensor, load

TYPES = {
    "float8_blockwise": ("Float8BlockQuantizer", "Float8BlockwiseQTensorStorage"),
    "mxfp8": ("MXFP8Quantizer", "MXFP8TensorStorage"),
    "mxfp4": ("MXFP4Quantizer", "MXFP4TensorStorage"),
    "nvfp4": ("NVFP4Quantizer", "NVFP4TensorStorage"),
}
BLOCK_FP8 = ("block1", "block2Weight", "block2Input", "block2Grad")
RECIPES = BLOCK_FP8 + (
    "mx8",
    "mx4",
    "nv4",
    "nvRow",
    "nvRowX",
    "nvRowW",
    "nvSingle",
    "nvInputSingle",
    "nvStochastic",
)


def ceil_div(value, n):
    return (value + n - 1) // n


def pad(value, n):
    return ceil_div(value, n) * n


class BlockStorage(Tensor):
    _with_gemm_swizzled_scales = False
    _fp8_dtype = "e4m3"

    def __init__(self, x=None, q=None, **buffers):
        if buffers:
            data = buffers["rowwise_data"] or buffers["columnwise_data"]
            super().__init__(data.shape, buffers["fake_dtype"])
            self._quantizer = buffers["quantizer"].copy()
            for name, _ in self._INNER_TENSORS:
                setattr(self, name, buffers[name[1:]])
            return
        super().__init__(x.shape, x.dtype)
        self._quantizer = q.copy()
        self._is_2D_scaled = q.block_scaling_dim == 2
        for attr, _ in self._INNER_TENSORS:
            setattr(self, attr, None)
        m, k = math.prod(x.shape[:-1]), x.shape[-1]
        for col, used in enumerate((q.rowwise_usage, q.columnwise_usage)):
            if not used:
                continue
            axis = "columnwise" if col else "rowwise"
            a, b = (k, m) if col else (m, k)
            data = x.shape
            if q.kind == "float8_blockwise":
                if col:
                    data = (k, *x.shape[:-1])
                scales = (ceil_div(b, 128), pad(a, 4))
                if self._is_2D_scaled:
                    scales = (ceil_div(a, 128), pad(ceil_div(b, 128), 4))
            elif q.kind == "nvfp4":
                data = (k, m // 2) if col else (*x.shape[:-1], k // 2)
                scales = (pad(a, 128), pad(ceil_div(b, 16), 4))
                if not q.disable_second_level_scale:
                    setattr(self, "_amax_" + axis, Tensor((a if q.row_scaled_nvfp4 else 1,), F))
            else:
                if q.kind == "mxfp4":
                    data = (*x.shape[:-1], k // 2)
                    blocks = b // 32
                else:
                    blocks = ceil_div(b, 32)
                scales = (pad(a, 128), pad(blocks, 4))
                if col:
                    scales = scales[::-1]
            dtype = F if q.kind == "float8_blockwise" else "u8"
            setattr(self, f"_{axis}_data", Tensor(data, "u8"))
            setattr(self, f"_{axis}_scale_inv", Tensor(scales, dtype))

    def dequantize(self, dtype):
        return self.to(dtype)


class BlockQuantizer:
    internal = True
    rowwise_usage = True
    columnwise_usage = True
    block_len = 128

    def __init__(self, recipe, role):
        self.role = role
        group = "Weight" if role == "weight" else "Grad" if role.startswith("grad") else "Input"
        self.block_scaling_dim = 2 if recipe == "block2" + group else 1
        self.row_scaled_nvfp4 = recipe in ("nvRow", "nvRowW" if role == "weight" else "nvRowX")
        self.disable_second_level_scale = recipe == "nvSingle" or (
            recipe == "nvInputSingle" and role == "input"
        )
        self.stochastic_rounding = recipe == "nvStochastic" or (recipe == "nv4" and group == "Grad")

    def copy(self):
        return copy.copy(self)

    def storage_metadata(self, dtype):
        return {"cls": self.storage}

    def quantize_impl(self, tensor):
        return self.storage(tensor, self)


def quantizer(env, recipe, role):
    if recipe not in RECIPES:
        assert recipe in ("current", "dequant", "high")
        q = env["Float8CurrentScalingQuantizer"]()
        q.role = role
        q.kind = "current"
        return q
    kind = {"mx8": "mxfp8", "mx4": "mxfp4"}.get(recipe)
    if kind is None:
        kind = "nvfp4" if recipe.startswith("nv") else "float8_blockwise"
    return env[TYPES[kind][0]](recipe, role)


def inner_tensors(path, storage):
    tree = ast.parse((ROOT / path).read_text())
    cls = next(
        node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == storage
    )
    names = tuple(
        (node.target.id, None)
        for node in cls.body
        if isinstance(node, ast.AnnAssign)
        and any(
            isinstance(c, ast.Call) and ast.unparse(c.func) == "InnerTensor"
            for c in ast.walk(node.annotation)
        )
    )
    assert names
    return names


def install(env):
    env.update(
        math=math,
        MXFP8_BLOCK_SCALING_SIZE=32,
        NVFP4_BLOCK_SCALING_SIZE=16,
        ceil_div=ceil_div,
        round_up_to_nearest_multiple=pad,
    )
    common = load(
        env,
        "quantized_tensor.py",
        ["quantize", "__call__", "alloc_tensors", "set_usage", "supports_only_rowwise_all_gather"],
        "Quantizer",
    )
    for kind, (q, storage) in TYPES.items():
        methods = ["inner_tensor_specs", "get_scale_shape", "is_requantization_safe"]
        if kind in ("nvfp4", "float8_blockwise"):
            methods.append("get_columnwise_shape")
        if kind == "nvfp4":
            methods.append("convert_shape_for_fp4")
        env[q] = type(
            q,
            (BlockQuantizer,),
            {**common, **load(env, f"tensor/{kind}_tensor.py", methods, q), "kind": kind},
        )
        path = f"tensor/storage/{kind}_tensor_storage.py"
        env[storage] = type(
            storage,
            (BlockStorage,),
            {
                **load(env, path, ["update_usage"], storage),
                "_INNER_TENSORS": inner_tensors(path, storage),
            },
        )
        env[q].storage = env[storage]
    env["QuantizedTensor"] = env["QuantizedTensorStorage"] = (
        env["Float8TensorStorage"],
        BlockStorage,
    )
    env["needs_quantized_gemm"] = lambda x: isinstance(x, env["QuantizedTensorStorage"])
    env["is_value_opaque_quantizer"] = lambda q: isinstance(
        q, (env["Float8CurrentScalingQuantizer"], BlockQuantizer)
    )

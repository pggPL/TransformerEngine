# Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# See LICENSE for license information.

"""Run selected PyTorch helpers on abstract tensors without importing torch or CUDA."""

import ast
import copy
import dataclasses
import math
import queue
import weakref
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace as NS

ROOT = Path(__file__).resolve().parents[2] / "transformer_engine/pytorch"
F, B = "fp32", "bf16"


def load(env, file, names, owner=None):
    path = ROOT / file
    src = path.read_text()
    body = ast.parse(src).body
    if owner:
        body = next(n.body for n in body if isinstance(n, ast.ClassDef) and n.name == owner)
    nodes = [n for n in body if isinstance(n, (ast.FunctionDef, ast.ClassDef)) and n.name in names]
    assert set(names) == {n.name for n in nodes}
    module = ast.Module(
        body=[ast.ImportFrom("__future__", [ast.alias("annotations")], 0), *nodes], type_ignores=[]
    )
    exec(compile(ast.fix_missing_locations(module), str(path), "exec"), env)
    return {n.name: env[n.name] for n in nodes}


@dataclasses.dataclass
class Tensor:
    shape: tuple
    dtype: str
    device: str = "gpu"

    @property
    def ndim(self):
        return len(self.shape)

    def contiguous(self):
        return self

    def size(self):
        return self.shape

    @property
    def _dtype(self):
        return self.dtype

    def clone(self):
        return Tensor(self.shape, self.dtype, self.device)

    def reshape(self, rows, width):
        assert rows == -1 and width == self.shape[-1]
        return Tensor((math.prod(self.shape[:-1]), width), self.dtype, self.device)

    def to(self, dtype):
        return Tensor(self.shape, dtype, self.device)


def discard(*args, **kwargs):
    pass


class Unsupported:
    pass


def make_env():
    env = dict(
        dataclass=dataclasses.dataclass,
        dataclass_replace=dataclasses.replace,
        _copy=copy,
        field=dataclasses.field,
        __name__=__name__,
        torch=NS(float32=F, bfloat16=B, uint8="u8", Size=tuple, enable_grad=nullcontext),
        get_distributed_world_size=lambda p: p,
        is_non_tn_fp8_gemm_supported=lambda: env["nonTN"],
        get_nvtx_range_context=lambda *_: nullcontext(),
        nvtx_range_push=discard,
        nvtx_range_pop=discard,
        is_cpu_offload_enabled=lambda: False,
        is_distributed_weight=lambda _: False,
        clear_tensor_data=discard,
        is_custom=lambda _: False,
        is_fp8_activation_recompute_enabled=lambda: False,
        _fsdp_gather_tensors=discard,
        _fsdp_scatter_tensors=lambda *a: [],
        tex=NS(bgrad_quantize=lambda g, q: (Tensor((g.shape[-1],), g.dtype), q(g))),
    )
    for name in (
        "DebugQuantizer Float8Quantizer Float8BlockQuantizer HybridQuantizer "
        "MXFP8TensorStorage Float8BlockwiseQTensorStorage IdentityQuantizer "
        "DebugQuantizedTensor"
    ).split():
        env[name] = Unsupported

    class Q:
        internal = True
        rowwise_usage = True
        columnwise_usage = False

        def copy(self):
            return copy.copy(self)

        def storage_metadata(self, dtype):
            return {"cls": Storage}

    class Storage(Tensor):
        _INNER_TENSORS = (("_data", None), ("_transpose", None), ("_scale_inv", None))
        _fp8_dtype = "e4m3"

        def __init__(self, x=None, q=None, **buffers):
            if buffers:
                self._data = buffers["data"]
                super().__init__(self._data.shape, buffers["fake_dtype"])
                self._quantizer = buffers["quantizer"].copy()
                self._scale_inv = buffers["fp8_scale_inv"]
                self._transpose = None
                self._transpose_invalid = True
                return
            super().__init__(x.shape, x.dtype)
            self._quantizer = q.copy()
            self._data = Tensor(self.shape, "u8") if q.rowwise_usage or env["nonTN"] else None
            self._transpose = None
            self._transpose_invalid = True
            if q.columnwise_usage and not env["nonTN"]:
                self._create_transpose()
            self._scale_inv = Tensor((1,), F)

        def _create_transpose(self):
            self._transpose = Tensor((self.shape[-1], *self.shape[:-1]), "u8")
            self._transpose_invalid = False

        def dequantize(self, dtype):
            return self.to(dtype)

    env.update(
        Float8CurrentScalingQuantizer=Q,
        Float8TensorStorage=Storage,
        QuantizedTensorStorage=Storage,
        QuantizedTensor=Storage,
        needs_quantized_gemm=lambda x: isinstance(x, Storage),
    )
    env["torch"].is_grad_enabled = lambda: False
    env["tex"].quantize = lambda x, q: Storage(x, q)
    env["_QuantizeFunc"] = NS(
        **load(env, "tensor/_quantization_helpers.py", ["forward"], "_QuantizeFunc")
    )
    for k, v in load(
        env, "quantized_tensor.py", ["quantize", "__call__", "set_usage"], "Quantizer"
    ).items():
        setattr(Q, k, v)
    for k, v in load(
        env,
        "tensor/float8_tensor.py",
        [
            "inner_tensor_specs",
            "quantize_impl",
            "supports_only_rowwise_all_gather",
            "is_requantization_safe",
        ],
        "Float8CurrentScalingQuantizer",
    ).items():
        setattr(Q, k, v)
    Storage.update_usage = load(
        env, "tensor/storage/float8_tensor_storage.py", ["update_usage"], "Float8TensorStorage"
    )["update_usage"]
    load(env, "dynamo/tensor_spec.py", ["TensorSpec", "to_tensor_spec"])
    load(env, "utils.py", ["cast_if_needed"])
    load(
        env,
        "module/_common.py",
        [
            "set_quantizer_usage_for_wgrad_all_gather",
            "can_reconstruct_wgrad_input_from_original",
            "set_quantizer_amax_reduction_group",
        ],
    )
    load(
        env,
        "module/base.py",
        ["quantize_weight", "_is_weight_workspace_valid", "dequantize_unusable_grad_output"],
    )
    env["TransformerEngineBaseModule"] = NS(
        **load(env, "module/base.py", ["grad_output_preprocess"], "TransformerEngineBaseModule")
    )
    load(
        env,
        "module/linear.py",
        [
            "_out_leading_from_inp",
            "_dgrad_uses_ub_buffer",
            "_cache_for_recompute",
            "_inp_leading_from_out",
            "_linear_setup_ctx",
            "_linear_backward_impl",
            "_linear_backward_fake",
            "LinearBwdArgs",
        ],
    )
    env.update(
        weakref=weakref,
        queue=queue,
        nonTN=True,
        is_in_onnx_export_mode=lambda: False,
        clear_columnwise_cache=discard,
    )
    load(env, "module/_common.py", ["WeightGradStore", "sum_bias_grad"])
    load(env, "module/base.py", ["need_backward_dw", "backward_dw"], "TransformerEngineBaseModule")
    load(env, "module/base.py", ["_accumulate_delayed_grad"])

    load(
        env,
        "cpp_extensions/gemm.py",
        [
            "general_gemm",
            "_unwrap_tensor",
            "_is_nvfp4_row_scaled_tensor",
            "_validate_native_gemm_output_quantizer",
            "validate_gemm_scale",
        ],
    )
    env.update(
        TE_DType={B: B, F: F},
        NVFP4TensorStorage=Unsupported,
        HybridQuantizedTensorStorage=Unsupported,
        _NATIVE_GEMM_INPUT_STORAGES=(env["Float8TensorStorage"],),
        get_cublas_workspace=lambda *_: NS(shape=(1,)),
    )
    return env

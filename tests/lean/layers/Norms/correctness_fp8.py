# Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# See LICENSE for license information.

"""Current-scaling outputs requested by a downstream fuser operation."""

from abstract import F, Unsupported, load
from layers.Norms.fuser import context
from layers.Norms.fuser_proof_ops import Dim, Plain, Storage, strides
from symbolic import check_concrete, explore, render


class Output(Storage):
    _INNER_TENSORS = (("_data", None), ("_transpose", None), ("_scale_inv", None))

    def __init__(self, data, data_transpose, fp8_scale_inv, fake_dtype, fp8_dtype, quantizer):
        self._data = data
        self._transpose = data_transpose
        self._transpose_invalid = data_transpose is None
        self._scale_inv = fp8_scale_inv
        self._dtype = fake_dtype
        self._fp8_dtype = fp8_dtype
        self._quantizer = quantizer

    def __tensor_flatten__(self):
        return [k for k, _ in self._INNER_TENSORS if getattr(self, k) is not None], {}

    @classmethod
    def __tensor_unflatten__(cls, inner, meta, outer, stride):
        assert outer == inner["_data"].shape and stride == strides(outer)
        return cls(
            inner["_data"], inner.get("_transpose"), inner["_scale_inv"], **meta["nontensor_kwargs"]
        )

    def __eq__(self, other):
        return self._dtype == other._dtype and all(
            getattr(self, k) is getattr(other, k) for k, _ in self._INNER_TENSORS
        )


def setup(env):
    class Current(env["Quantizer"]):
        internal = rowwise_usage = True
        dtype = "e4m3"

        def native_output(self, x):
            transpose = None
            if self.columnwise_usage and not env["nonTN"]:
                transpose = Plain((x.shape[-1], *x.shape[:-1]), "u8")
            return storage(
                Plain(x.shape, "u8"), transpose, Plain((1,), F), x.dtype, self.dtype, self
            )

    file = "tensor/storage/float8_tensor_storage.py"
    load(env, file, ["_columnwise_shape_for"])
    views = load(env, file, ["view", "_view_transpose"], "Float8TensorStorage")
    storage = type("Storage", (Output,), views)
    env.update(
        Float8TensorStorage=storage,
        Float8CurrentScalingQuantizer=Current,
        Float8Quantizer=Unsupported,
        Float8BlockQuantizer=Unsupported,
        MXFP8Quantizer=Unsupported,
        NVFP4Quantizer=Unsupported,
        _is_opaque_constant_type=lambda cls: cls is Current,
        is_non_tn_fp8_gemm_supported=lambda: env["nonTN"],
    )
    env["torch"].uint8 = "u8"
    load(env, "ops/_common.py", ["get_fused_normalization_quantizer"])
    for filename, owner, names in (
        ("quantized_tensor.py", "Quantizer", ["set_usage", "alloc_tensors", "create_metadata"]),
        (
            "tensor/float8_tensor.py",
            "Float8CurrentScalingQuantizer",
            ["storage_metadata", "inner_tensor_specs"],
        ),
    ):
        for k, v in load(env, filename, names, owner).items():
            setattr(Current, k, v)


def trace(env, cls, bits, side):
    train = bool(bits["train"])
    context(env, train, side != "eager", True)
    env.update(payloads=[], fake=side == "fake", nonTN=bool(bits["nonTN"]))
    q = env["Float8CurrentScalingQuantizer"]()
    col = q.columnwise_usage = bool(bits["column"])
    inner = (Dim("d.g"),)
    if bits["multi"]:
        inner = (1 if bits["singleton"] else Dim("d.n"), *inner)
    op = cls(inner, dtype=F)
    x = Plain((Dim("d.s"), Dim("d.k"), *inner), F)
    ctx = env["OperationContext"](requires_grad=train)
    y, [()] = op.fuser_forward(
        [ctx],
        x,
        basic_op_extra_inputs=[()],
        prev_op_grad_output_quantizer=None,
        next_op_input_quantizer=q,
        basic_op_kwargs=[{}],
        use_custom_ops=side != "eager",
    )
    assert q.columnwise_usage == col and q.rowwise_usage
    names, _ = y.__tensor_flatten__()
    buffers = [getattr(y, k) for k in names]
    assert len({t.term for t in buffers}) == len(names)
    if side != "eager":
        [payload] = env["payloads"]
        assert all(t is b for t, b in zip(payload[: len(names)], buffers, strict=True))
        aux = payload[len(names) :]
        assert len(aux) == len(ctx.to_save or ())
        assert all(a is b for a, b in zip(aux, ctx.to_save or (), strict=True))
    terms = []
    for key, t in zip(names, buffers, strict=True):
        assert t.stride == strides(t.shape) and t.device.type == "cuda"
        dims = ", ".join(map(str, t.shape))
        terms.append(f"⟨.{key[1:]}, dense [{dims}], .{t.dtype}, d.device⟩")
    shape = ", ".join(map(str, y._data.shape))
    return f"(.quantized [{shape}] .{y._dtype} d.device .current .output [{', '.join(terms)}])"


def outputs(envs):
    for env in envs.values():
        setup(env)
    keys = "multi singleton column nonTN train".split()
    code = """
namespace NormChecks
open LinearMeta
structure OutputConfig where
""" + "".join(
        f"  {k} : Bool\n" for k in keys
    )
    for side in ("eager", "real", "fake"):

        def run(bits, path=side):
            outcomes = {
                trace(env, cls, bits, path)
                for name, env in envs.items()
                for cls in (env["basic"], env[name])
            }
            assert len(outcomes) == 1
            return (outcomes.pop(),)

        (term,), _ = explore(keys, run)
        check_concrete(keys, run, (term,), None)
        code += f"\ndef {side}Output (c : OutputConfig) (d : Dims) : Slot :=\n  {render(term)}\n"
    return code + "\nend NormChecks\n"

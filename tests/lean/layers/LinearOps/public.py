# Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# See LICENSE for license information.

"""Execute public linear ops under the shared GEMM and fuser contracts."""

from types import SimpleNamespace as NS

from abstract import B, discard, load
from layers.Activations.ops_public import environment
from layers.LinearOps.extract import Value, empty, setup


def linear_environment():
    env = environment()
    core = setup()
    env["core"] = core
    for name in (
        "tex",
        "general_gemm",
        "set_quantizer_amax_reduction_group",
        "Float8TensorStorage",
        "Float8CurrentScalingQuantizer",
        "QuantizedTensorStorage",
    ):
        env[name] = core[name]
    torch = env["torch"]
    torch.empty = empty
    Value.dim = lambda self: len(self.shape)
    Value.requires_grad_ = lambda self, flag: setattr(self, "requires_grad", flag)
    load(
        env,
        "ops/_common.py",
        ["get_main_grad_from_param", "get_accumulate_flag_in_param", "mark_wgrads_accumulated"],
    )
    load(
        env,
        "ops/basic/basic_linear.py",
        [
            "BasicLinearFwdArgs",
            "BasicLinearBwdArgs",
            "BasicLinear",
            "_save_quantized_input",
            "_save_quantized_weight",
            "_wait_async",
        ],
    )
    load(env, "ops/basic/all_reduce.py", ["AllReduce"])
    load(env, "ops/basic/reduce_scatter.py", ["ReduceScatter"])
    load(env, "ops/linear.py", ["Linear"])
    load(env, "ops/fused/forward_linear_bias_activation.py", ["ForwardLinearBiasActivation"])
    load(env, "quantization.py", ["_has_delayed_scaling_state"])
    env["OperationFuser"].forward_fusion_functions = [
        env["ForwardLinearBiasActivation"].fuse_forward_ops
    ]
    state = env["FP8GlobalStateManager"]
    state.get_fp8_group = lambda: None
    state.get_meta_tensor_key = lambda forward: "forward" if forward else "backward"
    state.fp8_graph_capturing = lambda: False
    state.add_fp8_tensors_to_global_buffer = discard
    env["QuantizerRole"] = NS
    env["is_value_opaque_quantizer"] = lambda q: True

    def create(recipe, mode, num_quantizers, roles):
        def make():
            assert len(roles) == num_quantizers
            out = []
            for role in roles:
                assert role.module_type == "linear"
                q = core["Float8CurrentScalingQuantizer"]()
                q.role = "grad" if role.tensor_type == "grad_output" else role.tensor_type
                out.append(q)
            return out

        return NS(recipe=recipe, make_quantizers=make)

    env["RecipeState"] = NS(create=create)
    return env


def configure(env, precision, delayed=False):
    state = env["FP8GlobalStateManager"]
    state.is_fp8_enabled = lambda: precision != "plain"
    cfg = NS(power_2_scale=False, amax_epsilon=0)
    recipe = NS(
        delayed=lambda: delayed,
        mxfp8=lambda: False,
        custom=lambda: False,
        amax_history_len=16,
        float8_current_scaling=lambda: not delayed,
        fp8_quant_fwd_inp=cfg,
        fp8_quant_fwd_weight=cfg,
        fp8_quant_bwd_grad=cfg,
        backward_override={"high": "high_precision", "dequant": "dequantized"}.get(precision),
    )
    state.get_fp8_recipe = lambda: recipe


def construct(
    env, basic, bias, k, n, *, mode=None, group=1, sp=False, main=False, dtype=B, ub=None
):
    opts = dict(
        device="meta",
        dtype=dtype,
        tensor_parallel_group=group,
        tensor_parallel_mode=mode,
        sequence_parallel=sp,
        accumulate_into_main_grad=main,
    )
    if basic:
        return env["BasicLinear"](k, n, userbuffers_options=ub, **opts)
    return env["Linear"](k, n, bias=bias, **opts)


def prepare(layer, dx, dw, db, *, size, materialize=True):
    w = layer.weight
    b = getattr(layer, "bias", None)
    if materialize:
        w.device = NS(type="cuda", index=0)
    w.requires_grad = dw
    if b is not None:
        b.requires_grad = db
        if materialize:
            b.device = w.device
    x = Value((size, w.shape[-1]), "a.x")
    x.requires_grad = dx
    return x

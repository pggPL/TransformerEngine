# Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# See LICENSE for license information.

"""Call the public Linear entry point with symbolic module state."""

from types import SimpleNamespace as NS

from abstract import B, Tensor, discard, load
from extract import assignment, branch, fragment, init
from metadata import setup_common

BIAS = fragment(
    assignment(init, "self.apply_bias"),
    branch(init, "self.parallel_mode == 'row' and self.apply_bias"),
)


def setup():
    env = setup_common()
    torch = env["torch"]
    torch.Tensor = Tensor
    torch.compiler = NS(is_compiling=lambda: False)
    torch._dynamo = NS(disable=lambda f: f, graph_break=discard)
    env.update(
        no_torch_dynamo=lambda: lambda f: f,
        noop_cat=lambda xs: only(xs),
        prepare_for_saving=lambda *items: (items, None),
        restore_from_func_ctx=lambda ctx: ctx.saved_tensors,
        check_fp8_reduce_and_update=lambda: False,
        check_gemm_dims=discard,
        warn_compile_eager_fallback=discard,
        FP8FwdTensorIdx=NS(GEMM1_INPUT=0, GEMM1_WEIGHT=1, GEMM1_OUTPUT=2),
        FP8BwdTensorIdx=NS(GRAD_OUTPUT1=0, GRAD_INPUT1=1),
        get_ub_is_fp8=lambda *args: False,
    )
    env["FP8GlobalStateManager"].fp8_graph_capturing = lambda: False
    file = "module/linear.py"
    load(env, file, ["_linear_eager"])
    autograd = load(env, file, ["forward", "backward"], "_Linear")
    env["_Linear"] = NS(**autograd)
    env["args_type"] = env["LinearFwdArgs"]
    methods = load(
        env,
        file,
        [
            "forward",
            "_get_quantizers",
            "_get_weight_quantizers",
            "_get_weight_tensors",
            "_get_weight_and_bias_tensors",
            "_compile_eager_fallback_reason",
            "_forward_eager_fallback",
        ],
        "Linear",
    )
    env["Linear"] = type(
        "Linear",
        (),
        {**methods, "need_backward_dw": env["need_backward_dw"], "backward_dw": env["backward_dw"]},
    )
    return env


def only(items):
    (item,) = items
    return item


def module(env, c, weight, bias, quantizer, workspace):
    layer = env["Linear"]()
    layer.weight_names = ["weight"]
    layer.weight = weight
    layer.bias_names = ["bias"]
    layer.bias = bias
    layer.use_bias = bias is not None
    layer.return_bias = c.returnB
    layer.return_input = c.extra
    layer.parallel_mode = c.parallel
    layer.sequence_parallel = c.sequence
    layer.tp_size = layer.tp_group = c.group
    layer.symmetric_ar_type = None
    layer.fsdp_group = c.fsdp_group
    layer.is_fsdp2 = c.fsdp2
    layer.ub_name = "fc1" if c.overlap else None
    layer.ub_overlap_ag_fprop = c.overlap.startswith("agF")
    layer.ub_overlap_rs_fprop = c.overlap.startswith("rsF")
    layer.ub_overlap_ag_dgrad = c.overlap.endswith("agD")
    layer.ub_overlap_rs_dgrad = c.overlap.endswith("rsD")
    layer.ub_bulk_dgrad = "bulkD" in c.overlap
    layer.ub_bulk_wgrad = c.overlap.endswith("W")
    exec(BIAS, env, dict(self=layer, bias=layer.use_bias, return_bias=c.returnB))
    layer.wgrad_store = env["WeightGradStore"](bool(c.delay), layer.ub_bulk_wgrad)
    layer.fuse_wgrad_accumulation = c.fuse
    layer._trigger_wgrad_accumulation_and_reduce_hooks = discard
    layer.fp8 = c.fp8
    layer.activation_dtype = B
    layer.fp8_calibration = False
    layer.save_original_input = c.save
    layer._fp8_workspaces = {} if workspace is None else {"weight": workspace}
    layer.quantizers = dict(
        scaling_fwd=[quantizer("input"), quantizer("weight"), quantizer("output")],
        scaling_bwd=[quantizer("grad"), quantizer("dx")],
    )
    layer._warn_missing_output_quantizer_role = discard
    layer._enable_weight_preswizzle = lambda *args: False
    layer.is_debug_iter = lambda: False
    layer.prepare_forward = lambda x, **kw: x
    layer.end_forward = discard
    return layer


def forward(env, c, layer, x, active):
    torch = env["torch"]
    state = env["FP8GlobalStateManager"]
    state.is_fp8_enabled = lambda: c.fp8
    override = None
    if c.fp8 and c.override:
        override = "dequantized" if c.dequant else "high_precision"
    state.get_fp8_recipe = lambda: NS(backward_override=override, custom=lambda: False)
    ctx = NS()
    ctx.save_for_backward = lambda *items: setattr(ctx, "saved_tensors", items)

    def checked_args(**kwargs):
        args = env["args_type"](**kwargs)
        for key in (
            "parallel_mode",
            "sequence_parallel",
            "tp_group",
            "tp_size",
            "fsdp_group",
            "is_fsdp2",
            "ub_name",
            "ub_overlap_ag_fprop",
            "ub_overlap_rs_fprop",
            "ub_overlap_ag_dgrad",
            "ub_overlap_rs_dgrad",
            "ub_bulk_dgrad",
            "ub_bulk_wgrad",
            "return_input",
            "fuse_wgrad_accumulation",
            "save_original_input",
            "fp8",
            "fp8_calibration",
            "activation_dtype",
            "symmetric_ar_type",
        ):
            assert getattr(args, key) == getattr(layer, key), key
        assert args.weight is layer.weight and args.inp is x
        assert args.bias is (layer.bias if not (c.returnB or c.parallel == "row") else None)
        assert args.input_requires_grad == x.requires_grad
        assert args.weight_requires_grad == layer.weight.requires_grad
        assert args.bias_requires_grad == (
            args.bias.requires_grad if args.bias is not None else False
        )
        qx, qw, qy = layer.quantizers["scaling_fwd"]
        qg, qdx = layer.quantizers["scaling_bwd"]
        assert args.input_quantizer is qx and args.weight_quantizer is qw
        assert args.output_quantizer is (qy if c.fp8_output else None)
        assert args.grad_input_quantizer is (qdx if active and c.fp8_grad else None)
        assert args.grad_output_quantizer is (qg if active else None)
        assert args.grad_weight_quantizer is None and args.fp8_output == c.fp8_output
        assert not (args.custom or args.debug or args.cpu_offloading)
        assert args.skip_fp8_weight_update is None
        assert args.is_first_microbatch is (c.first if c.known else None)
        assert args.is_grad_enabled == active
        assert args.tensor_parallel == (c.group != 1)
        assert args.wgrad_store is (layer.wgrad_store if c.delay else None)
        assert args.backward_override == override
        assert args.cache_weight == (bool(c.known) and not c.fsdp2)
        assert args.cache_for_recompute == (
            args.cache_weight
            and not active
            and env["is_fp8_activation_recompute_enabled"]()
            and not env["in_fp8_activation_recompute_phase"]()
        )
        refresh = torch.compiler.is_compiling() and args.is_first_microbatch
        workspace = layer._fp8_workspaces.get("weight")
        assert args.weight_workspace is (workspace if args.cache_weight and not refresh else None)
        assert args.backward_input_needs_gather == (
            bool(layer.weight.requires_grad) and c.parallel == "column" and c.sequence
        )
        return args

    def apply(*args):
        torch.is_grad_enabled = lambda: False
        return env["_Linear"].forward(ctx, *args)

    def compiled(args):
        torch.is_grad_enabled = lambda: False
        y, ws, saved, attrs = env["_linear_forward_impl"](args)
        if active:
            ctx.backward_objects = env["LinearBwdArgs"]()
            ctx.saved_tensors = env["_linear_setup_ctx"](
                ctx.backward_objects, args, (y, ws), attrs, saved
            )
        return y, ws

    def fallback(*args):
        torch.compiler.is_compiling = lambda: False
        return env["Linear"]._forward_eager_fallback(layer, *args)

    env["LinearFwdArgs"] = checked_args
    layer._forward_eager_fallback = fallback
    env["_Linear"].apply = apply
    env["_linear_op"] = compiled
    torch.is_grad_enabled = lambda: active
    torch.compiler.is_compiling = lambda: c.compiling
    outputs = layer.forward(x, c.first if c.known else None, c.fp8_output, c.fp8_grad)
    torch.is_grad_enabled = lambda: False
    y, *rest = outputs if isinstance(outputs, tuple) else (outputs,)
    b = rest.pop(0) if c.returnB else None
    inp = rest.pop(0) if c.extra else None
    assert not rest
    return y, b, inp, ctx

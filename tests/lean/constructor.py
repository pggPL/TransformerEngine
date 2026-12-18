# Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# See LICENSE for license information.

"""Compare Linear.__init__ with the module state used by the value extractor."""

import ast
import copy
import itertools
from pathlib import Path
from types import SimpleNamespace as NS

import public_linear
from abstract import B, ROOT, discard
from extract import assignment, forward, init, linear


class Base:
    def __init__(self, name):
        self.params = {}

    def set_tensor_parallel_group(self, group):
        self.tp_group = group

    def register_parameter(self, name, param, **kwargs):
        self.params[name] = param

    def named_parameters(self):
        return self.params.items()

    set_nccl_overlap_warning_if_tp = discard
    reset_parameters = discard


def constructor(env):
    names = """
        self in_features out_features sequence_parallel fuse_wgrad_accumulation tp_group
        tp_size get_rng_state_tracker rng_tracker_name init_method bias return_bias
        params_dtype parallel_mode parameters_split device ub_overlap_ag ub_overlap_rs
        ub_overlap_rs_dgrad ub_bulk_dgrad ub_bulk_wgrad ub_name delay_wgrad_compute
        symmetric_ar_type save_original_input name return_input
    """
    for fn, args in [(init, names), (forward, "self inp is_first_microbatch fp8_output fp8_grad")]:
        assert [arg.arg for arg in fn.args.args] == args.split()
        assert not (fn.args.kwonlyargs or fn.args.vararg or fn.args.kwarg or fn.args.posonlyargs)

    constants = ast.parse((ROOT / "constants.py").read_text())
    modes = ast.literal_eval(assignment(constants, "GemmParallelModes").value)
    cls = copy.copy(linear)
    cls.body = [init]
    cls.bases = [ast.Name(id="Base", ctx=ast.Load())]
    module = ast.Module(
        body=[ast.ImportFrom("__future__", [ast.alias("annotations")], 0), cls], type_ignores=[]
    )
    scope = dict(
        Base=Base,
        WeightGradStore=env["WeightGradStore"],
        GemmParallelModes=modes,
        torch=NS(
            empty=lambda n, *a, **kw: range(n),
            nn=NS(Parameter=lambda _: NS()),
            Tensor=lambda: NS(to=discard),
        ),
        FP8GlobalStateManager=NS(with_fp8_parameters=lambda: False),
        FP8FwdTensorIdx=NS(GEMM1_WEIGHT=1),
        te_device_type=lambda: "cuda",
        get_distributed_world_size=lambda group: group,
        divide=lambda n, size: n // size,
        init_method_constant=discard,
        is_ub_initialized=lambda: True,
        check_ub_name_initialized=discard,
        using_cublasmp_backend=lambda: scope["mp"],
    )
    exec(compile(ast.fix_missing_locations(module), "linear.py", "exec"), scope)
    return scope


def cases():
    keys = set()
    for line in Path("configs.txt").read_text().splitlines():
        _, _, mode, overlap, backend, _, _, _, _, writes, biases, _, saves, _, extras = line.split()
        axes = [xs.split(",") for xs in (writes, biases, saves, extras)]
        for write, bias, save, extra in itertools.product(*axes):
            keys.add(
                (
                    mode,
                    overlap,
                    backend,
                    write.startswith("delayed"),
                    write not in ("direct", "delayed"),
                    bias != "absent",
                    bias.startswith("return"),
                    save == "true",
                    extra == "true",
                )
            )
    return sorted(keys)


def check():
    env = public_linear.setup()
    scope = constructor(env)
    points = cases()
    for mode, overlap, backend, delay, fuse, bias, returned, save, extra in points:
        scope["mp"] = backend in ("mp", "retained")
        size = 1 if mode == "single" else 2
        parallel = dict(single=None, colSP="column", rowSP="row").get(mode, mode)
        active = "" if overlap == "off" else overlap
        obj = scope["Linear"](
            256,
            256,
            tp_group=size,
            params_dtype=B,
            parallel_mode=parallel,
            sequence_parallel=mode.endswith("SP"),
            ub_name="fc1" if active else None,
            ub_overlap_ag="ag" in overlap,
            ub_overlap_rs="rsF" in overlap,
            ub_overlap_rs_dgrad="rsD" in overlap,
            ub_bulk_dgrad="bulkD" in overlap,
            ub_bulk_wgrad=overlap.endswith("W"),
            delay_wgrad_compute=delay,
            fuse_wgrad_accumulation=fuse,
            bias=bias,
            return_bias=returned,
            save_original_input=save,
            return_input=extra,
        )
        c = NS(
            group=size,
            parallel=parallel,
            sequence=mode.endswith("SP"),
            overlap=active,
            fsdp_group=None,
            fsdp2=False,
            fp8=False,
            delay=delay,
            fuse=fuse,
            returnB=returned,
            save=save,
            extra=extra,
        )
        model = public_linear.module(env, c, object(), object() if bias else None, discard, None)
        for key in (
            "weight_names",
            "bias_names",
            "use_bias",
            "return_bias",
            "apply_bias",
            "gemm_bias_unfused_add",
            "return_input",
            "save_original_input",
            "fuse_wgrad_accumulation",
            "parallel_mode",
            "sequence_parallel",
            "tp_group",
            "tp_size",
            "ub_name",
            "ub_overlap_ag_fprop",
            "ub_overlap_rs_fprop",
            "ub_overlap_rs_dgrad",
            "ub_overlap_ag_dgrad",
            "ub_bulk_dgrad",
            "ub_bulk_wgrad",
        ):
            assert getattr(obj, key) == getattr(model, key), (key, c)
        assert obj.wgrad_store.delay_wgrad_compute() == delay
        assert all(
            getattr(p, "skip_backward_post_hook", False) == delay for p in obj.params.values()
        )
    print(f"Checked {len(points)} distinct Linear constructor configurations")


if __name__ == "__main__":
    check()

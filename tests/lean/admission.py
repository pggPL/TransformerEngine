# Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# See LICENSE for license information.

"""Extract Python rejections separately from custom-op fallback decisions."""

import ast
import itertools
from collections import defaultdict
from pathlib import Path
from types import SimpleNamespace as NS

from abstract import ROOT, load
from blocks import BLOCK_FP8, RECIPES
from extract import assignment, bwd, forward, function, fwd, init, linear, one, tree
from symbolic import boolean


def source(file):
    return ast.parse((ROOT / file).read_text())


def method(module, owner, name):
    return function(
        name, one(n for n in module.body if isinstance(n, ast.ClassDef) and n.name == owner)
    )


def recipe_policy():
    # Keep TE defaults, substituting stdlib dataclasses for pydantic field parsing.
    module = source("../common/recipe/__init__.py")
    for node in module.body[:]:
        if isinstance(node, ast.ImportFrom) and node.module == "pydantic.dataclasses":
            node.module = "dataclasses"
        if isinstance(node, ast.Import) and node.names[0].name == "os":
            module.body.remove(node)
    env = dict(__name__=__name__, os=NS(getenv=lambda key, default: default))
    exec(compile(module, "recipe", "exec"), env)
    env.update(
        torch=NS(compiler=NS(is_compiling=lambda: compiling)),
        get_device_compute_capability=lambda: (9, 0),
        check_fp8_support=lambda: (True, ""),
        check_fp8_block_scaling_support=lambda: (True, ""),
        check_mxfp8_support=lambda: (True, ""),
        check_nvfp4_support=lambda: (True, ""),
    )
    load(env, "quantization.py", ["check_recipe_support"])
    constructors = {
        "delayed": ("DelayedScaling", {}),
        "current": ("Float8CurrentScaling", {}),
        "mx8": ("MXFP8BlockScaling", {}),
    }
    for recipe in BLOCK_FP8:
        constructors[recipe] = (
            "Float8BlockScaling",
            dict(
                x_block_scaling_dim=2 if recipe == "block2Input" else 1,
                w_block_scaling_dim=2 if recipe == "block2Weight" else 1,
                grad_block_scaling_dim=2 if recipe == "block2Grad" else 1,
            ),
        )
    for recipe in ("nv4", "nvRow", "nvRowX", "nvRowW", "nvStochastic"):
        row_weight = recipe in ("nvRow", "nvRowW")
        constructors[recipe] = (
            "NVFP4BlockScaling",
            dict(
                row_scaled_activation=recipe in ("nvRow", "nvRowX"),
                row_scaled_weight=row_weight,
                disable_2d_quantization=row_weight,
            ),
        )
    for recipe in ("mx4", "identity", "hybrid", "nvSingle", "nvInputSingle"):
        constructors[recipe] = ("CustomRecipe", dict(qfactory=lambda: None))
    assert set(constructors) == set(RECIPES) | {"identity", "hybrid", "current", "delayed"}
    groups = defaultdict(list)
    for recipe, (cls, options) in constructors.items():
        terms = []
        for compiling, override in itertools.product(
            (False, True), (None, "high_precision", "dequantized")
        ):
            try:
                obj = env[cls](backward_override=override, **options)
                env["check_recipe_support"](obj)
            except (AssertionError, ValueError, RuntimeError):
                continue
            precision = {
                None: "(p == .normal || p == .plain)",
                "high_precision": "p == .high",
                "dequantized": "p == .dequant",
            }[override]
            terms.append(f"({'compiling' if compiling else '!compiling'} && {precision})")
        groups[" || ".join(terms) or "false"].append(recipe)
    lines = [
        "def recipeOK (r : Recipe) (p : Precision) (compiling : Bool) : Bool :=",
        "  match r with",
        "  | .plain => true",
    ]
    for expression, recipes in groups.items():
        lines.append("  | " + " | ".join("." + r for r in recipes) + " => " + expression)
    return "\n".join(lines)


def rejection(fn, target, inputs):
    parents = {child: node for node in ast.walk(fn) for child in ast.iter_child_nodes(node)}
    path = []
    node = target
    if isinstance(node, ast.Assert):
        path.append("!" + boolean(node.test, inputs))
    while parents[node] is not fn:
        parent = parents[node]
        if isinstance(parent, ast.If):
            path.append(("" if node in parent.body else "!") + boolean(parent.test, inputs))
        elif not isinstance(parent, ast.With):
            raise ValueError(f"Unsupported guard at {fn.name}:{parent.lineno}")
        node = parent
    return " && ".join(reversed(path)) or "true"


def errors(fn):
    return [s for s in ast.walk(fn) if isinstance(s, (ast.Raise, ast.Assert))]


def guards():
    assert not errors(forward)
    store = method(source("module/_common.py"), "WeightGradStore", "__init__")
    call = assignment(init, "self.wgrad_store").value
    assert ast.unparse(call) == "WeightGradStore(delay_wgrad_compute, ub_bulk_wgrad)"
    queue = rejection(
        store,
        one(errors(store)),
        {
            "delay_wgrad_compute": "delay",
            "ub_bulk_wgrad is False": "(!bulk)",
            "ub_bulk_wgrad": "bulk",
        },
    )

    # Tensor shapes, quantizer availability and live references are preconditions.
    skip = {
        "inp.shape[-1] == in_features",
        "grad_output is not None",
        "origin_weight_python_object is not None",
    }

    def relevant(fn):
        for node in errors(fn):
            if isinstance(node, ast.Assert) and ast.unparse(node.test) in skip:
                continue
            if (
                isinstance(node, ast.Raise)
                and ast.unparse(node.exc) == "ValueError('Missing quantizer for input tensor')"
            ):
                continue
            yield node

    needs_input = boolean(
        assignment(fwd, "backward_needs_input").value,
        {
            "is_grad_enabled": "grad",
            "args.weight_requires_grad": "dw",
        },
    )
    save = rejection(
        fwd,
        one(relevant(fwd)),
        {
            "backward_override is None": "(!override)",
            "save_original_input": "save",
            "backward_needs_input": needs_input,
            "input_quantizer is not None": "quant",
            "isinstance(input_quantizer, Float8Quantizer)": "delayed",
            "FP8GlobalStateManager.get_fp8_recipe().custom()": "custom",
        },
    )
    delayed = rejection(
        bwd,
        one(relevant(bwd)),
        {
            "bwd_args.requires_wgrad": "dw",
            "bwd_args.wgrad_store is not None": "delay",
            "bwd_args.wgrad_store.delay_wgrad_compute()": "delay",
            "wgrad_gemm_kwargs['ub'] is not None": "bulk",
            "wgrad_gemm_kwargs['ub_type'] is not None": "bulk",
            "wgrad_gemm_kwargs['extra_output'] is not None": "(bulk && fp8Buffer)",
            "wgrad_gemm_kwargs['bulk_overlap']": "bulk",
        },
    )
    return [
        f"def storeRejects (delay bulk : Bool) := {queue}",
        f"def saveRejects (grad dw override save quant delayed custom : Bool) := {save}",
        f"def backwardRejects (dw delay bulk fp8Buffer : Bool) := {delayed}",
    ]


def fallback(fn):
    inputs = {
        "debug": "c.debug",
        "self.debug": "c.debug",
        "is_distributed_weight(weight_tensor)": "c.distributed",
        "is_distributed_weight(self.weight)": "c.distributed",
        "isinstance(inp, (QuantizedTensor, QuantizedTensorStorage))": "c.quantized",
        "isinstance(self.inp, (QuantizedTensor, QuantizedTensorStorage))": "c.quantized",
        "self.fsdp_group is not None": "c.manual",
        "inp.requires_grad": "c.dx",
        "self.input_requires_grad": "c.dx",
        "weight_tensor.requires_grad": "c.dw",
        "self.weight_requires_grad": "c.dw",
        "bias_tensor is not None": "c.hasBias",
        "bias_tensor.requires_grad": "c.db",
        "self.bias_requires_grad": "c.db",
        "fp8_output": "c.output",
        "self.fp8_output": "c.output",
        "is_grad_enabled": "c.grad",
        "self.is_grad_enabled": "c.grad",
        "is_cpu_offload_enabled()": "c.offload",
        "self.cpu_offloading": "c.offload",
        "self.wgrad_store is not None": "c.store",
        "self.wgrad_store.delay_wgrad_compute()": "c.delay",
        "self.fuse_wgrad_accumulation": "c.fuse",
        "self.fp8": "c.fp8",
        "FP8GlobalStateManager.is_fp8_enabled()": "c.fp8",
        "self.return_input": "c.extra",
        "fp8_grad": "c.fp8Grad",
        "self.grad_input_quantizer is not None": "c.quantDX",
        "skip_fp8_weight_update is not None": "c.skip",
        "self.skip_fp8_weight_update is not None": "c.skip",
    }
    (ret,) = function("_dgrad_uses_ub_buffer").body
    assert isinstance(ret, ast.Return)
    inputs["_dgrad_uses_ub_buffer(self.ub_overlap_rs_dgrad, self.ub_bulk_wgrad)"] = boolean(
        ret.value,
        {"overlap_rs": "c.rs", "bulk_wgrad": "c.bulk", "using_cublasmp_backend()": "c.mp"},
    )
    doc, *body, end = fn.body
    assert isinstance(doc, ast.Expr) and ast.unparse(end) == "return None"
    terms = []
    for stmt in body:
        if isinstance(stmt, ast.Assign):
            if (
                ast.unparse(stmt)
                == "weight_tensor, bias_tensor = self._get_weight_and_bias_tensors()"
            ):
                continue
            (target,) = stmt.targets
            inputs[target.id] = boolean(stmt.value, inputs)
            continue
        if isinstance(stmt, ast.For):
            assert not stmt.orelse and stmt.target.id == "quantizer"
            assert [ast.unparse(q) for q in stmt.iter.elts] == [
                "self." + role + "_quantizer"
                for role in (
                    "input",
                    "weight",
                    "output",
                    "grad_input",
                    "grad_weight",
                    "grad_output",
                )
            ]
            (stmt,) = stmt.body
            assert (
                ast.unparse(stmt.test)
                == "quantizer is not None and (not is_value_opaque_quantizer(quantizer))"
            )
            inputs[ast.unparse(stmt.test)] = "c.unregistered"
        assert isinstance(stmt, ast.If) and not stmt.orelse
        (reason,) = stmt.body
        assert isinstance(reason, ast.Return) and isinstance(ast.literal_eval(reason.value), str)
        terms.append(boolean(stmt.test, inputs))
    return " ||\n    ".join(terms)


def compile_guards():
    early = fallback(function("_compile_eager_fallback_reason", linear))
    late = fallback(method(tree, "LinearFwdArgs", "compile_unsupported_reason"))
    return [
        f"def early (c : CompileFlags) :=\n    {early}",
        f"def late (c : CompileFlags) :=\n    {late}",
    ]


if __name__ == "__main__":
    lines = [
        "import LinearConfig",
        "namespace ParallelLinear.Python",
        recipe_policy(),
        *guards(),
        *compile_guards(),
        "end ParallelLinear.Python",
    ]
    Path("ExtractedAdmission.lean").write_text("\n\n".join(lines) + "\n")

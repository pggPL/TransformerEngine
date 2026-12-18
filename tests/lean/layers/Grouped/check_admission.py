# Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# See LICENSE for license information.

"""Translate public guards and validate the parameter paths against actual calls."""

import ast
from itertools import product
from pathlib import Path
from types import SimpleNamespace as NS

import extract
from abstract import load

source = ast.parse(extract.FILE.read_text())
ATOMS = {
    "True": "true",
    "False": "false",
    "tex.get_cublasLt_build_version()": "c.build",
    "dtype not in (torch.bfloat16, torch.float16)": "(!c.half)",
    "device_capability": "c.cc",
    "cublaslt_version": "c.runtime",
    "recipe_type is None": "(c.recipe == .plain)",
    "recipe_type.custom()": "(c.recipe == .custom)",
    "recipe_type.float8_current_scaling()": "(c.recipe == .current)",
    "recipe_type.float8_block_scaling()": "(c.recipe == .block)",
    "recipe_type.mxfp8()": "(c.recipe == .mx)",
    "recipe_type.nvfp4()": "(c.recipe == .nv)",
    "row_scaled_activation": "c.rowAct",
    "row_scaled_weight": "c.rowWeight",
    "disable_rht": "c.disableRHT",
    "fp8_format == RecipeFormat.E4M3": "c.e4m3",
    "nvfp4_4over6 == 'none'": "c.no4over6",
    "backward_override is not None": "(c.override != .regular)",
    "backward_override is None": "(c.override == .regular)",
    "not isinstance(use_grouped_tensor, bool)": "false",
    "ub_overlap_rs": "c.ubRS",
    "ub_overlap_ag": "c.ubAG",
    "self.tp_size": "c.tp",
    "self.in_features": "c.k",
    "self.out_features": "c.n",
    "self.parallel_mode not in GemmParallelModes": "(c.mode == .other)",
    "self.parallel_mode == 'column'": "(c.mode == .column)",
    "self.parallel_mode == 'row'": "(c.mode == .row)",
    "sequence_parallel": "c.sp",
    "bias": "c.bias",
    "return_bias": "c.ret",
    "self.single_grouped_weight": "c.singleW",
    "self.single_grouped_bias": "c.singleB",
    "self.use_grouped_tensor": "c.prefer",
    "self.use_bias": "c.bias",
    "m_splits.size() != (num_gemms,)": "(c.splits.length != e + 1)",
    "isinstance(inp, QuantizedTensorStorage)": "c.quantizedInput",
    "debug": "c.debug",
    "self.fp8_calibration": "c.calibration",
    "cpu_offloading": "c.offload",
    "use_grouped_tensor_path": "(pythonRoute c)",
    "m_splits.device.type != te_device_type()": "(!c.cuda)",
    "weight_tensors[0].requires_grad": "(c.train 0)",
    "is_grad_enabled": "c.grad",
    "save_original_input": "c.save",
    "_recipe is not None": "(c.recipe != .plain)",
    "_recipe.delayed()": "(c.recipe == .delayed)",
}


def fn(name, owner=None):
    nodes = source.body
    if owner:
        nodes = next(n for n in nodes if isinstance(n, ast.ClassDef) and n.name == owner).body
    return next(n for n in nodes if isinstance(n, ast.FunctionDef) and n.name == name)


def expr(node):
    text = ast.unparse(node)
    if text in ATOMS:
        return ATOMS[text]
    if isinstance(node, ast.BoolOp):
        op = " && " if isinstance(node.op, ast.And) else " || "
        return "(" + op.join(map(expr, node.values)) + ")"
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.Not):
        return "(!" + expr(node.operand) + ")"
    if isinstance(node, ast.Compare):
        ops = {ast.Lt: "<", ast.Gt: ">", ast.LtE: "≤", ast.GtE: "≥"}
        values = [node.left, *node.comparators]
        pairs = [
            f"(decide ({expr(x)} {ops[type(op)]} {expr(y)}))"
            for x, op, y in zip(values, node.ops, values[1:])
        ]
        return "(" + " && ".join(pairs) + ")"
    if isinstance(node, ast.Tuple):
        major, minor = ast.literal_eval(node)
        assert 0 <= minor < 10
        return str(10 * major + minor)
    if text.isdecimal():
        return text
    raise ValueError(text)


def returns(nodes):
    head, *rest = nodes
    if isinstance(head, ast.If):
        assert not head.orelse
        return f"(if {expr(head.test)} then {returns(head.body)} else\n  {returns(rest)})"
    if isinstance(head, ast.Return):
        assert not rest
        return expr(head.value)
    assert isinstance(head, (ast.Expr, ast.Assign))
    if isinstance(head, ast.Assign):
        assert ast.unparse(head) in (
            "device_capability = get_device_compute_capability(torch.device('cuda', device_index))",
            "cublaslt_version = tex.get_cublasLt_version()",
        )
    return returns(rest)


def conditions(body, select):
    paths = []

    def walk(node, route):
        if select(node):
            paths.append(" && ".join(expr(t) for t in route))
        elif isinstance(node, ast.If):
            for child in node.body:
                walk(child, [*route, node.test])
            for child in node.orelse:
                walk(child, [*route, ast.UnaryOp(ast.Not(), node.test)])
        else:
            for child in ast.iter_child_nodes(node):
                walk(child, route)

    walk(body, [])
    return paths


def assigns(name):
    return lambda n: isinstance(n, ast.Assign) and ast.unparse(n.targets[0]) == name


def rhs(body, name):
    (assignment,) = [n for n in ast.walk(body) if assigns(name)(n)]
    return expr(assignment.value)


def emit(lines, name, value, typ="Bool"):
    lines.append(f"def {name} (c : Request e) : {typ} :=\n  {value}")


def guards():
    lines = ["import GroupedAdmissionSpec", "namespace GroupedAdmission"]
    native = returns(fn("_is_module_grouped_tensor_path_supported").body)
    lines += [f"def pythonNative (c : Device) : Bool :=\n  {native}", "variable {e : Nat}"]
    ctor, fwd = (fn(name, "GroupedLinear") for name in ("__init__", "forward"))
    for name in ("use_grouped_bias", "weight_requires_grad", "backward_needs_input"):
        value = rhs(fwd, name)
        emit(lines, name, value)
        ATOMS[name] = f"({name} c)"
    (route,) = conditions(
        fwd,
        lambda n: assigns("use_grouped_tensor_path")(n)
        and isinstance(n.value, ast.Call)
        and ast.unparse(n.value.func) == "is_module_grouped_tensor_path_supported",
    )
    emit(lines, "pythonRoute", f"{route} && pythonNative c.toDevice")
    emit(lines, "pythonSP", rhs(ctor, "self.sequence_parallel"))
    emit(lines, "applyBias", rhs(ctor, "self.apply_bias"))
    for name, key in [("in_features", "k"), ("out_features", "n")]:

        def shard(n):
            return assigns(f"self.{name}")(n) and isinstance(n.value, ast.Call)

        (path,) = conditions(ctor, shard)
        (call,) = [n.value for n in ast.walk(ctor) if shard(n)]
        assert ast.unparse(call.func) == "divide"
        size, tp = map(expr, call.args)
        emit(lines, "shard" + key, path)
        emit(lines, "local" + key, f"if shard{key} c then {size} / {tp} else {size}", "Nat")
        emit(lines, "divides" + key, f"!shard{key} c || ({size} % {tp} == 0)")
    for body, name in [
        (ctor, "construct"),
        (fwd, "enter"),
        (fn("_customize_quantizers_float8_current_scaling", "GroupedLinear"), "current"),
    ]:
        paths = conditions(body, lambda n: isinstance(n, ast.Raise))
        assert paths and all(paths)
        emit(lines, name, " &&\n  ".join(f"!({path})" for path in paths))
    check_buffers(lines)
    check_training(lines)
    lines += ["end GroupedAdmission"]
    Path("ExtractedGroupedAdmission.lean").write_text("\n\n".join(lines) + "\n")


def check_buffers(lines):
    env = extract.setup()
    flags = ["shape", "dtype", "device", "dense", "grad"]
    rows = []
    for shape, dtype, device, dense, grad in product((False, True), repeat=5):
        t = extract.Buffer((3, 5 if shape else 7))
        t.dtype = "bf16" if dtype else "fp32"
        t.device = "gpu" if device else "cpu"
        t.is_contiguous = lambda: dense
        t.requires_grad = grad
        try:
            out = env["_GroupedLinear"]._validate_or_alloc_output(t, 3, 5, "bf16", "gpu")
        except ValueError:
            rows.append("false")
        else:
            assert out is t
            rows.append("true")
    lines.append(f"def validBuffer (c : Preallocated) : Bool := {extract.branch(rows,flags)}")
    c = NS(
        prior=False,
        bias=False,
        ret=False,
        dw=True,
        delay=False,
        save=False,
        overwrite=False,
        fuse=False,
    )
    for c.grouped, c.dx, y, dx in product((False, True), repeat=4):
        outputs = dict(
            out=extract.Buffer((sum(extract.SIZES), extract.M)) if y else None,
            dgrad_out=extract.Buffer((sum(extract.SIZES), extract.K)) if dx else None,
        )
        assert extract.run(env, c, True, False, False, buffers=outputs) == extract.run(
            env, c, True, False, False
        )


def check_training(lines):
    env = extract.setup()
    load(env, "utils.py", ["ensure_divisibility", "divide"])
    env["GemmParallelModes"] = (None, "row", "column")
    extract.SIZES = (128, 128)
    extract.N = 2
    c = NS(prior=False, dx=True, save=False, overwrite=False, first=True)
    for mode, sp, tp, c.grouped in product(
        env["GemmParallelModes"], (False, True), (1, 2, 4), (False, True)
    ):
        c.bias = c.ret = c.fuse = c.delay = False
        c.dw = True
        local = extract.run(env, c, True, False, False)
        assert local == extract.run(env, c, True, False, False, mode=mode, sp=sp, tp=tp)
    vals, slots = [], []
    for c.grouped, c.delay, c.fuse, c.dw, other in product((False, True), repeat=5):
        row = extract.run(env, c, True, False, False, train=[c.dw, other])

        def writes(field):
            return "k.dw" in row[field].split(", ")[1]

        vals.append(str(writes("main") or writes("grad")).lower())
        slots.append(str(writes("dw")).lower())
    for name, results in [("explicitWrite", vals), ("autogradSlot", slots)]:
        term = extract.branch(results, ["grouped", "delay", "fuse", "dw", "other"])
        assert "c.other" not in term
        lines.append(f"def {name} (c : TEGrouped.Config) : Bool := {term}")
    extract.SIZES, extract.N = (16,), 1
    outcomes = []
    for preferred, c.grouped, c.bias, c.ret, c.delay, c.fuse, c.dw in product(
        (False, True), repeat=7
    ):
        env["is_module_grouped_tensor_path_supported"] = lambda *a, **kw: c.grouped
        try:
            extract.run(env, c, True, False, False, prefer=preferred or c.grouped)
        except RuntimeError as err:
            assert "fell back to the split-quantize" in str(err)
            outcomes.append("false")
        else:
            outcomes.append("true")
    term = extract.branch(outcomes, ["prefer", "grouped", "bias", "ret", "delay", "fuse", "dw"])
    lines.append(
        "def drain (prefer : Bool) (c : TEGrouped.Config) : Bool :="
        f" {term.replace('c.prefer','prefer')}"
    )


if __name__ == "__main__":
    guards()

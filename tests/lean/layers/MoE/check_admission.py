# Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# See LICENSE for license information.

"""Extract EP buffer matching and fuser admission. Probe alignment up to the native call."""

import ast
from pathlib import Path
from types import SimpleNamespace as NS

from abstract import ROOT, load
from symbolic import boolean


def method(file, name, owner=None):
    nodes = ast.parse((ROOT / file).read_text()).body
    if owner:
        nodes = next(n.body for n in nodes if isinstance(n, ast.ClassDef) and n.name == owner)
    return next(n for n in nodes if isinstance(n, ast.FunctionDef) and n.name == name)


def checks(name, fn, inputs):
    preds = []
    for node in fn.body:
        if isinstance(node, ast.If) and isinstance(node.body[0], ast.Raise):
            preds.append(boolean(node.test, inputs))
        if isinstance(node, ast.For):
            assert (
                ast.unparse(node.iter) == "(('topk_idx', topk_idx), ('topk_weights', topk_weights))"
            )
            (guard,) = node.body
            assert isinstance(guard.body[0], ast.Raise)
            for device in ["c.indexDevice", "c.weightDevice"]:
                preds.append(boolean(guard.test, {"tensor.device != device": "!" + device}))
    assert sum(isinstance(n, ast.Raise) for n in ast.walk(fn)) == len(preds) - int(name == "routes")
    lines.append(f"\ndef {name} (c : Request) : Bool :=\n  " + " ||\n  ".join(preds))


def match_fields():
    fn = method("ops/_common.py", "validate_ep_buffer")
    assert ast.unparse(fn.body[1].test) == "not isinstance(buffer, EpBuffer)"
    assert isinstance(fn.body[1].body[0], ast.Raise)
    (comparisons,) = (n for n in ast.walk(fn) if isinstance(n, ast.DictComp))
    (comp,) = comparisons.generators
    (recipes,) = (n for n in fn.body if isinstance(n, ast.For))
    fields = (
        ast.literal_eval(comp.iter)
        + ast.literal_eval(recipes.iter)
        + ("ep_group", "drop_on_overflow")
    )
    assert len(fields) == len(set(fields))
    lines.append(
        "\ndef matching (c : Request) : Prop :=\n  "
        + " ∧\n  ".join(f"c.agrees .{k}" for k in fields)
    )
    # Evaluate all mismatch masks. Recipe compatibility compares types.
    base = {k: None if k.endswith("recipe") else 0 for k in fields}
    cfg = NS(**base)
    env = dict(
        EpBuffer=NS,
        get_ep_group=lambda: buf.ep_group,
        get_ep_drop_on_overflow=lambda: buf.drop_on_overflow,
    )
    check = load(env, "ops/_common.py", ["validate_ep_buffer"])["validate_ep_buffer"]
    for mask in range(1 << len(fields)):
        buf = NS(**{key: 1 if mask & (1 << i) else base[key] for i, key in enumerate(fields)})
        try:
            returned = check("MoE", cfg, buf)
        except ValueError:
            assert mask != 0
        else:
            assert mask == 0 and returned is buf


def alignment():
    buffer = method("ep.py", "__init__", "EpBuffer")
    (guard,) = [
        n for n in buffer.body if isinstance(n, ast.If) and "alignment" in ast.unparse(n.test)
    ]
    assert isinstance(guard.body[0], ast.Raise)
    expr = boolean(
        guard.test,
        {
            "alignment > 1": "decide (1 < z)",
            "alignment & alignment - 1 != 0": "decide ((z.toNat &&& (z.toNat - 1)) ≠ 0)",
        },
    )
    lines.append(f"\ndef alignmentRejects (z : Int) : Bool := {expr}")

    class HandleRequest(Exception):
        pass

    def handle(top_k, value):
        raise HandleRequest(value)

    dtype = NS(itemsize=2)
    env = dict(
        _BOOTSTRAPPED=True,
        _EAGER=False,
        _BOOTSTRAP_SETTINGS={"payload_dtype": dtype},
        torch=NS(bfloat16=dtype, int32="i32"),
        tex=NS(ep_get_zero_copy=lambda: False, ep_handle_mem_size=handle),
    )
    init = load(env, "ep.py", ["__init__"], "EpBuffer")["__init__"]
    for z in (-2, -1, 0, 1, 2, 3, 4, 128, 255):
        try:
            init(NS(), 1, 1, 512, 1, 128, z, device="gpu")
        except HandleRequest as ex:
            assert ex.args == (z,) and z not in (3, 255)
        except ValueError:
            assert z in (3, 255)
        else:
            raise AssertionError("Expected a rejection or an EP handle request")


def scale_guard():
    fn = method("ep.py", "_quantize_mxfp8")
    assignments = {
        ast.unparse(n.targets[0]): ast.unparse(n.value)
        for n in fn.body
        if isinstance(n, ast.Assign)
    }
    assert assignments["scale_cols"] == "hidden // MXFP8_BLOCK_SCALING_SIZE"
    assert assignments["scale_row_bytes"] == "scale_cols * scale_inv.element_size()"
    guard = next(
        n for n in fn.body if isinstance(n, ast.If) and "scale_row_bytes" in ast.unparse(n.test)
    )
    assert isinstance(guard.body[0], ast.Raise)
    test = guard.test
    assert ast.unparse(test.left.left) == "scale_row_bytes" and isinstance(test.left.op, ast.Mod)
    assert isinstance(test.ops[0], ast.NotEq) and ast.literal_eval(test.comparators[0]) == 0
    alignment = ast.literal_eval(test.left.right)
    block = next(
        ast.literal_eval(n.value)
        for n in ast.parse((ROOT / "constants.py").read_text()).body
        if isinstance(n, ast.Assign) and ast.unparse(n.targets[0]) == "MXFP8_BLOCK_SCALING_SIZE"
    )
    lines.append(f"\ndef scaleRejects (hidden : Nat) := (hidden / {block}) % {alignment} ≠ 0")


lines = ["import MoEAdmissionSpec", "", "namespace MoE.Admission"]
post = method("ep.py", "__post_init__", "EpConfig")
assert (
    ast.unparse(post.body[0])
    == "_check_non_negative_int('EpConfig', 'combine_chunk_hidden', self.combine_chunk_hidden)"
)
checks(
    "chunkRejects",
    method("ep.py", "_check_non_negative_int"),
    {
        "isinstance(value, bool)": "c.chunkBool",
        "isinstance(value, int)": "c.chunkInt",
        "value < 0": "decide (c.chunk < 0)",
    },
)
checks(
    "payloadRejects",
    method("ep.py", "_require_payload_dtype"),
    {
        "isinstance(t, torch.Tensor)": "c.dispatchTensor",
        "isinstance(t, QuantizedTensorStorage)": "c.dispatchQuant",
        "t.dtype is not expected": "!c.payloadAgrees",
    },
)
for fn, expected in {
    "_ep_prepare_and_dispatch_fwd": (
        "_require_payload_dtype('dispatch input', tokens, buffer.payload_dtype)"
    ),
    "_ep_combine_bwd": (
        "_require_payload_dtype('combine backward grad_output', g_result, state.expert_out_dtype)"
    ),
}.items():
    assert expected in map(ast.unparse, method("ep.py", fn).body)
for name in ("dispatch", "combine"):
    file = f"ops/basic/{name}.py"
    owner = f"Moe{name.title()}"
    checks(
        name + "Ctor",
        method(file, "__init__", owner),
        {"isinstance(config, EpConfig)": "c.config", "config.zero_copy": "c.zeroCopy"},
    )
    forward = method(file, "fuser_forward", owner)
    assert any(
        ast.unparse(n.func) == "validate_ep_buffer"
        for n in ast.walk(forward)
        if isinstance(n, ast.Call)
    )
checks(
    "tokens",
    method("ops/basic/dispatch.py", "_validate_dispatch_input"),
    {
        "isinstance(input_, torch.Tensor)": "c.dispatchTensor",
        "is_quantized_tensor(input_)": "c.dispatchQuant",
        "input_.dtype is not torch.bfloat16": "!c.dispatchBF",
        "len(input_shape) != 2": "(c.dispatchRank != 2)",
        "input_shape[-1] != buffer.hidden_dim": "(c.last != c.hidden)",
        "input_.device != buffer.device": "!c.dispatchDevice",
    },
)
checks(
    "routes",
    method("ops/basic/dispatch.py", "_validate_routing_inputs"),
    {"topk_weights.dtype is not torch.float32": "!c.weightsFP"},
)
checks(
    "experts",
    method("ops/basic/combine.py", "_validate_combine_inputs"),
    {
        "input_.dtype is not torch.bfloat16": "!c.combineBF",
        "input_.ndim != 2": "(c.combineRank != 2)",
        "buffer.handle_mem.dtype is not torch.uint8": "!c.handleU8",
        "buffer.handle_mem.device != input_.device": "!c.handleDevice",
        "buffer.tokens_per_expert.dtype is not torch.int64": "!c.countsI64",
        "buffer.tokens_per_expert.device != input_.device": "!c.countsDevice",
    },
)
checks(
    "incoming",
    method("ops/basic/combine.py", "_validate_combine_grad_output"),
    {
        "isinstance(grad_output, torch.Tensor)": "c.gradTensor",
        "is_quantized_tensor(grad_output)": "c.gradQuant",
        "grad_output.dtype is not torch.bfloat16": "!c.gradBF",
    },
)
match_fields()
alignment()
scale_guard()
Path("ExtractedMoEAdmission.lean").write_text("\n".join(lines + ["", "end MoE.Admission", ""]))

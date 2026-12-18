# Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# See LICENSE for license information.

"""Lower the overlap eligibility and dispatch-extra routing guards."""

import ast
from pathlib import Path

from abstract import ROOT


def functions(path):
    body = ast.parse((ROOT / path).read_text()).body
    return {f.name: f for f in body if isinstance(f, (ast.FunctionDef, ast.ClassDef))}, body


def prop(node, lookup):
    source = ast.unparse(node)
    if source in lookup:
        return "(" + lookup[source] + ")"
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.Not):
        return "¬ " + prop(node.operand, lookup)
    if isinstance(node, ast.BoolOp):
        op = {ast.Or: " ∨ ", ast.And: " ∧ "}[type(node.op)]
        return "(" + op.join(prop(x, lookup) for x in node.values) + ")"
    raise ValueError(f"Unknown condition {source}")


ep, _ = functions("ep.py")
fused, body = functions("ops/fused/moe_overlap.py")
consts = {
    n.targets[0].id: n.value.value
    for n in body
    if isinstance(n, ast.Assign) and isinstance(n.value, ast.Constant)
}
tile, glu = consts["_TILE"], consts["_GLU_BLOCK"]
enabled = ep["_moe_overlap_available"].body[-1].value
supported = next(n for n in fused["FusedMoE"].body if getattr(n, "name", "") == "is_supported")
assert ast.unparse(supported.body[-1].value) == "_moe_overlap_available()"
capability = next(n for n in ast.walk(enabled) if isinstance(n, ast.Compare))
assert ast.unparse(capability.left) == "get_device_compute_capability()"
assert isinstance(capability.ops[0], ast.In)
pairs = ast.literal_eval(capability.comparators[0])
hardware = prop(
    enabled,
    {
        "_moe_overlap_enabled()": "c.requested",
        "torch.cuda.is_available()": "c.cuda",
        ast.unparse(capability): " ∨ ".join(f"(c.major = {m} ∧ c.minor = {n})" for m, n in pairs),
        "ep_gemm_backends_registered()": "c.registered",
    },
)
extras = fused["_routing_extras_internal"]
assert ast.unparse(extras.body[-2]) == "channels = dispatch._extra_output_channels"
channels = prop(
    extras.body[-1].value,
    {
        "any(dispatch._extra_output_to_caller)": "c.exposeCounts ∨ c.exposeWeights",
        "channels[0] is not None": "c.counts ≠ none",
        "channels[1] is not None": "c.weights ≠ none",
        "fc1._extra_input_channels[0] == channels[0]": "c.first = c.counts",
        "fc2._extra_input_channels[0] == channels[0]": "c.second = c.counts",
        "activation._extra_input_channels[0] == channels[1]": "c.activation = c.weights",
    },
)

bindings = {
    "FusedMoE.is_supported()": "available c",
    "config.payload_dtype is not torch.bfloat16": "¬ c.bf16",
    "config.alignment != _TILE": f"c.alignment ≠ {tile}",
    "chunk": "c.chunk ≠ 0",
    "chunk % _TILE != 0": f"c.chunk % {tile} ≠ 0",
    "chunk > config.hidden_dim": "c.hidden < c.chunk",
    "chunk % push_tile != 0": "c.chunk % push c ≠ 0",
    "chunk < push_tile": "c.chunk < push c",
    "push_tile % chunk == 0": "push c % c.chunk = 0",
    "config.zero_copy": "c.zeroCopy",
    "num_groups != config.num_local_experts": "c.groups ≠ c.experts",
    "recipe is not None": "c.recipe ≠ .none",
    "recipe is None": "c.recipe = .none",
    "isinstance(recipe, MXFP8BlockScaling)": "c.recipe = .mx",
    "recipe.fp8_format != Format.E4M3": "¬ c.e4m3",
    "recipe.backward_override is not None": "c.overrideBwd",
    "config.hidden_dim % 512 != 0": "c.hidden % 512 ≠ 0",
    "ffn_hidden_size % _TILE != 0": f"c.ffn % {tile} ≠ 0",
    "config.dispatch_fwd_quant_recipe is not None": "c.send ≠ .none",
    "config.combine_bwd_quant_recipe is not None": "c.receive ≠ .none",
    "config.hidden_dim % _TILE != 0": f"c.hidden % {tile} ≠ 0",
    "capacity is not None": "c.fixed",
    "capacity % _TILE != 0": f"c.capacity % {tile} ≠ 0",
    "ffn_hidden_size % 64 != 0": "c.ffn % 64 ≠ 0",
    "activation != 'swiglu'": "¬ c.swiglu",
    "glu_interleave_size not in (_GLU_BLOCK, None)": f"c.interleaved ∧ c.stride ≠ {glu}",
    "glu_interleave_size is None": "¬ c.interleaved",
    "ffn_hidden_size % 128 != 0": "c.ffn % 128 ≠ 0",
    "single_grouped_weight": "c.groupedWeight",
    "bias": "c.bias",
    "params_dtype != torch.bfloat16": "¬ c.bf16Params",
    "primary_weights_in_fp8": "c.quantizedParams",
}
rules = []
assignments = {}


def walk(nodes, guards, lookup):
    for n in nodes:
        if isinstance(n, ast.If):
            cond = prop(n.test, lookup)
            walk(n.body, guards + [cond], lookup)
            walk(n.orelse, guards + ["¬ " + cond], lookup)
        elif isinstance(n, ast.For):
            assert n.target.id == "name" and not n.orelse
            for name in ast.literal_eval(n.iter):
                attr = {"dispatch_fwd_quant_recipe": "send", "combine_bwd_quant_recipe": "receive"}[
                    name
                ]
                walk(
                    n.body,
                    guards,
                    {
                        **lookup,
                        "isinstance(getattr(config, name), MXFP8BlockScaling)": f"c.{attr} = .mx",
                    },
                )
        elif isinstance(n, ast.Assign):
            assignments[n.targets[0].id] = ast.unparse(n.value)
        elif isinstance(n, ast.Return):
            assert guards and isinstance(n.value, (ast.JoinedStr, ast.Constant))
            rules.append("(" + " ∧ ".join(guards) + ")")
        else:
            raise ValueError(ast.unparse(n))


static = fused["_moe_overlap_unsupported_reason"]
assert ast.unparse(static.body[-1]) == "return None"
walk(static.body[1:-1], [], bindings)
assert assignments == dict(
    chunk="config.combine_chunk_hidden",
    capacity="config.recv_capacity_per_rank",
    push_tile="min(4, -(-(config.hidden_dim // 8) // 32)) * 256",
)
rejections = " ∨\n  ".join(rules)


def window():
    checks = []
    fn = fused["_window_unsupported_reason"]
    gates = {
        "reason is not None": "rejects w.config",
        "combine.config != config": "¬ w.configAgrees",
        "dispatch.buffer is not combine.buffer": "¬ w.sharedBuffer",
        "_routing_extras_internal(dispatch, fc1, activation, fc2)": "internalExtras w.channels",
        "fc1.in_features != config.hidden_dim": "w.fc1Input ≠ w.config.hidden",
        "fc2.out_features != config.hidden_dim": "w.fc2Output ≠ w.config.hidden",
        "any((is_distributed_weight(fc.weight) for fc in (fc1, fc2)))": "w.sharded",
        "any((not isinstance(getattr(fc.weight, 'quantizer', None), (type(None), MXFP8Quantizer)) for fc in (fc1, fc2)))": (
            "¬ w.weightQuantizers"
        ),
    }
    for n in fn.body:
        if isinstance(n, ast.If):
            assert len(n.body) == 1 and isinstance(n.body[0], ast.Return) and not n.orelse
            checks.append(prop(n.test, gates))
        if isinstance(n, ast.Try):
            assert (
                ast.unparse(n.body[0])
                == "validate_grouped_mlp_dims(fc1, activation, fc2, allow_gate_then_up=True)"
            )
            assert ast.unparse(n.handlers[0].type) == "(TypeError, ValueError)"
            assert isinstance(n.handlers[0].body[0], ast.Return)
            checks.append("(¬ w.dimensions)")
    assert sum(isinstance(n, ast.Return) for n in ast.walk(fn)) == len(checks) + 1
    assert ast.unparse(fn.body[-1]) == "return None"
    call = next(
        n.value
        for n in fn.body
        if isinstance(n, ast.Assign) and ast.unparse(n.targets[0]) == "reason"
    )
    assert ast.unparse(call.func) == "_moe_overlap_unsupported_reason"
    assert [ast.unparse(x) for x in call.args] == ["config", "fc2.in_features"]
    return " ∨\n  ".join(checks)


Path("ExtractedMoERouting.lean").write_text(
    f"""import MoERoutingSpec

namespace MoE.Routing

def available (c : Config) : Prop := {hardware}

def internalExtras (c : Channels) : Prop := {channels}

def push (c : Config) := min 4 ((c.hidden / 8 + 31) / 32) * 256

def rejects (c : Config) : Prop :=
  {rejections}

def windowRejects (w : Window) : Prop :=
  {window()}

end MoE.Routing
"""
)

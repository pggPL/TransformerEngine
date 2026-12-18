# Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# See LICENSE for license information.

"""Trace MHA guards before dispatch to child modules."""

import ast
import itertools
import json
from pathlib import Path
from types import SimpleNamespace as NS

from abstract import ROOT, load
from layers.MHA import extract as mha
from symbolic import explore, render

env = mha.env
load(env, "utils.py", ["ensure_divisibility", "divide"])
constants = {
    node.targets[0].id: ast.literal_eval(node.value)
    for node in ast.parse((ROOT / "constants.py").read_text()).body
    if isinstance(node, ast.Assign)
    and ast.unparse(node.targets[0]) in ("AttnTypes", "AttnBiasTypes")
}
guards = []


class Choices:
    def __init__(self, attr, key):
        self.attr, self.values = attr, constants[key]

    def __contains__(self, value):
        assert value in self.values
        guards.append(f"c.{self.attr} ∈ {json.dumps(self.values)}")
        return True


class Dimension(int):
    def __new__(cls, code):
        x = super().__new__(cls, 1)
        x.code = code
        return x

    def __gt__(self, other):
        if self.code == "layer":
            guards.append(f"{other} < layer")
            return True
        assert self.code == "ranks" and other == 1
        return False

    def __mod__(self, other):
        guards.append(f"{self.code} % {other.code} = 0")
        return 0


def module(**kwargs):
    return env["MultiheadAttention"](
        128, kwargs.pop("heads", 4), kv_channels=8, params_dtype="bf16", **kwargs
    )


def constructor():
    clauses = set()
    for grouped, explicit, numbered, pre, kind in itertools.product(
        (False, True), (False, True), (False, True), (False, True), constants["AttnTypes"]
    ):
        guards.clear()
        group = Dimension("ranks") if grouped else None
        m = module(
            heads=Dimension("heads"),
            num_gqa_groups=Dimension("groups") if explicit else None,
            tp_size=Dimension("ignored" if grouped else "ranks"),
            tp_group=group,
            attention_type=kind,
            layer_number=Dimension("layer") if numbered else None,
            input_layernorm=pre,
        )
        assert m.tp_size.code == "ranks"
        assert m.num_gqa_groups.code == ("groups" if explicit else "heads")
        assert m.layer_number == 1
        clauses.add((explicit, numbered, " ∧ ".join(guards)))
    table = {(e, n): s for e, n, s in clauses}
    assert len(clauses) == len(table) == 4
    return f"""
def init (c : Args) : Prop :=
  let heads := c.heads
  let ranks := c.group.getD c.tp
  match c.groups, c.layer with
  | none, none => {table[False, False]}
  | none, some layer => {table[False, True]}
  | some groups, none => {table[True, False]}
  | some groups, some layer => {table[True, True]}
"""


def norms():
    names = []
    for kind in (None, "L2Normalization", "RMSNorm", "LayerNorm", "invalid"):
        try:
            m = module(qk_norm_type=kind)
        except ValueError as err:
            assert "Unsupported QK norm" in str(err)
            continue
        if kind is None:
            assert m.q_norm is m.k_norm is None
            continue
        assert m.q_norm.kind == m.k_norm.kind == kind
        names.append(f'("{kind}", {str(m.q_norm is m.k_norm).lower()})')
    return f"""
def sharing : List (String × Bool) := [{", ".join(names)}]
"""


class Projection(Exception):
    pass


def projection(*args, **kwargs):
    def call(*args, **kwargs):
        raise Projection

    call.name = "linear"
    return call


def forward(bits):
    types = (
        ("padding", "padding_causal", "padding_causal_bottom_right")
        if bits["padding"]
        else ("no_mask", "arbitrary", "causal", "causal_bottom_right")
    )
    if bits["invalid"]:
        types = ("invalid",)
    masks = tuple(NS(dtype=bool if v else float) for v in (bits["first"], bits["second"]))
    policy = () if bits["policy"] else None
    observed = set()
    for kind, override, bias in itertools.product(types, (False, True), constants["AttnBiasTypes"]):
        m = module(attn_mask_type="no_mask" if override else kind)
        guards.clear()
        try:
            m.forward(
                "input",
                attn_mask_type=kind if override else None,
                attention_mask=masks if bits["mask"] else None,
                thd_attention_policies=policy,
                core_attention_bias_type=bias,
            )
        except Projection:
            (guard,) = guards
            observed.add(guard)
        except AssertionError as err:
            assert "Invalid attn_mask_type" in str(err) or "boolean type" in str(err)
            observed.add("False")
        else:
            raise AssertionError("Expected first projection")
    (value,) = observed
    return (value,)


env.update(
    AttnTypes=Choices("kind", "AttnTypes"),
    AttnBiasTypes=Choices("bias", "AttnBiasTypes"),
    Linear=projection,
    LayerNormLinear=projection,
    DotProductAttention=lambda *args, **kwargs: NS(name="dpa"),
    get_distributed_world_size=lambda p: p,
    is_cpu_offload_enabled=lambda: False,
    **{
        kind: lambda kind=kind, **kw: NS(kind=kind)
        for kind in ("L2Normalization", "LayerNorm", "RMSNorm")
    },
)
env["torch"].bool = bool
fields = ("padding", "invalid", "policy", "mask", "first", "second")
(check,), _ = explore(fields, forward)
Path("ExtractedMHAAdmission.lean").write_text(
    """namespace MHA.Admission
structure Args where
  kind : String
  bias : String
  qk : Option String
  heads : Nat
  groups : Option Nat
  layer : Option Int
  tp : Nat
  group : Option Nat
"""
    + "".join(f"  {field} : Bool\n" for field in fields)
    + constructor()
    + norms()
    + f"\ndef beforeProjection (c : Args) : Prop := {render(check)}\n"
    + "end MHA.Admission\n"
)

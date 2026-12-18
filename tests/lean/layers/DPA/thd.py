# Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# See LICENSE for license information.

"""Extract one output lane and the corresponding Q and KV gradient filters."""

from dataclasses import dataclass
from types import SimpleNamespace as NS

from abstract import discard, load

FILE = "attention/dot_product_attention/dot_product_attention.py"


@dataclass(frozen=True)
class Mask:
    term: str

    def unsqueeze(self, dim):
        assert dim == -1
        return self

    def __getitem__(self, index):
        assert index == (slice(None), None, None)
        return self


@dataclass(frozen=True)
class Lane:
    term: str

    def __add__(self, other):
        return Lane(f"({self.term} + {other.term})")


def where(mask, yes, no):
    def term(value):
        if isinstance(value, Lane):
            return value.term
        assert value == 0
        return "0"

    return Lane(f"(if {mask.term} then {term(yes)} else {term(no)})")


def padded():
    env = dict(torch=NS(where=where), _get_thd_policy_attention_backend=discard)
    identity = load(env, FILE, ["forward", "backward"], "_IdentityWithMaskedGradient")
    dispatch = load(env, FILE, ["_forward_thd_mask_types_with_padding"], "DotProductAttention")
    grads = []
    labels = {"padding": "left", "padding_causal": "right"}

    def apply(tensor, mask):
        ctx = NS()
        ctx.save_for_backward = lambda *xs: setattr(ctx, "saved_tensors", xs)
        out = identity["forward"](ctx, tensor, mask)
        assert out is tensor
        return out, ctx

    def forward(q, k, v, **kwargs):
        policy = labels[kwargs["attn_mask_type"]]
        for (tensor, ctx), role in zip((q, k, v), "qkv", strict=True):
            assert tensor.name == role
            grad, mask_grad = identity["backward"](ctx, Lane(f"{policy}.d{role}"))
            assert mask_grad is None
            grads.append(grad.term)
        return Lane(f"{policy}.out")

    env["_IdentityWithMaskedGradient"] = NS(apply=apply)
    layer = NS(
        forward=forward,
        _selected_thd_token_mask=lambda size, offsets, pad, ids: Mask(f"{ids}.{offsets}"),
        _select_thd_sequences=lambda *args: (None, None),
    )
    policies = [
        dict(sequence_ids=name, mask_type=mask, window_size=None, bottom_right_diagonal=None)
        for mask, name in labels.items()
    ]
    inputs = [NS(shape=(1,), name=role) for role in "qkv"]
    result = dispatch["_forward_thd_mask_types_with_padding"](
        layer,
        *inputs,
        "query",
        "memory",
        None,
        None,
        policies,
        1,
        1,
        attention_params_kwargs={},
        checkpoint_core_attention=False,
        fast_zero_fill=True,
        bf16_backward=False,
        num_splits=1,
    )
    assert len(grads) == 6
    return (
        "def padded {α : Type} [Zero α] [Add α] (left right : Policy α) : Mixed α :=\n"
        f"  ⟨{result.term},\n    "
        + ",\n    ".join(grads)
        + "⟩"
    )

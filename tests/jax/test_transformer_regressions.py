# Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# See LICENSE for license information.
"""Regression tests for Flax attention and transformer layers."""

import jax
import jax.numpy as jnp
import pytest

from utils import assert_allclose, make_causal_mask
from transformer_engine.jax.flax import (
    DotProductAttention,
    MultiHeadAttention,
    RelativePositionBiases,
    TransformerLayer,
)


@pytest.mark.parametrize("transpose", [False, True])
def test_unfused_gqa_value_head_dim(monkeypatch, transpose):
    monkeypatch.setenv("NVTE_FUSED_ATTN", "0")
    attention = DotProductAttention(
        head_dim=16,
        num_attention_heads=4,
        num_gqa_groups=2,
        attn_mask_type="no_mask",
        transpose_batch_sequence=transpose,
    )
    shape = (4, 2) if transpose else (2, 4)
    q = jnp.zeros((*shape, 4, 16))
    k = jnp.zeros((*shape, 2, 16))
    v = jnp.arange(128, dtype=jnp.float32).reshape(*shape, 2, 8)
    # Zero logits give uniform attention within each KV head.
    means = v.mean(axis=0 if transpose else 1, keepdims=True)
    expected = jnp.broadcast_to(jnp.repeat(means, 2, axis=2), (*shape, 4, 8))
    assert_allclose(attention.apply({}, q, k, v), expected, atol=0, rtol=0)


def test_packed_thd_attention(monkeypatch):
    monkeypatch.setenv("NVTE_FUSED_ATTN", "0")
    attention = DotProductAttention(
        head_dim=16,
        num_attention_heads=1,
        qkv_layout="T3HD",
        attn_mask_type="padding",
        transpose_batch_sequence=False,
    )
    v = jnp.arange(64, dtype=jnp.float32).reshape(1, 4, 1, 16)
    qkv = jnp.stack((jnp.zeros_like(v), jnp.zeros_like(v), v), axis=2)
    segments = jnp.array([1, 1, 2, 2])
    mask = (segments[:, None] != segments[None, :])[None, None].astype(jnp.uint8)
    output = attention.apply({}, qkv, None, None, mask)
    expected = v.reshape(1, 2, 2, 1, 16).mean(axis=2).repeat(2, axis=1)
    assert_allclose(output, expected, atol=0, rtol=0)


@pytest.mark.parametrize("transpose", [False, True])
def test_gqa_decode(monkeypatch, transpose):
    monkeypatch.setenv("NVTE_FUSED_ATTN", "0")
    attention = MultiHeadAttention(
        head_dim=16,
        num_attention_heads=4,
        num_gqa_groups=2,
        fuse_qkv_params=False,
        attn_mask_type="padding",
        transpose_batch_sequence=transpose,
    )
    x = jax.random.normal(jax.random.PRNGKey(0), (2, 2, 64))
    mask = make_causal_mask(2, 2)
    variables = attention.init(jax.random.PRNGKey(1), x, x, mask, decode=True)
    expected, _ = attention.apply(variables, x, x, mask)
    axis = 0 if transpose else 1
    outputs = []
    for token in jnp.split(x, 2, axis=axis):
        (output, _), cache = attention.apply(
            variables, token, token, decode=True, mutable=["cache"]
        )
        variables = {**variables, **cache}
        outputs.append(output)
    assert_allclose(jnp.concatenate(outputs, axis=axis), expected)


@pytest.mark.parametrize("buckets, distance, bidirectional", [(2, 8, True), (8, 4, False)])
def test_invalid_relative_position_buckets(buckets, distance, bidirectional):
    biases = RelativePositionBiases(buckets, distance, num_attention_heads=2)
    with pytest.raises(ValueError, match="bucket"):
        biases.init(jax.random.PRNGKey(0), 4, 4, bidirectional=bidirectional)


def test_drop_path_custom_rng(monkeypatch):
    monkeypatch.setenv("NVTE_FUSED_ATTN", "0")
    layer = TransformerLayer(
        hidden_size=64,
        mlp_hidden_size=128,
        num_attention_heads=4,
        drop_path=0.5,
        hidden_dropout=0.0,
        attention_dropout=0.0,
        enable_relative_embedding=False,
    )
    x = jax.random.normal(jax.random.PRNGKey(0), (4, 2, 64))
    variables = layer.init(jax.random.PRNGKey(1), x, deterministic=True)
    key = jax.random.PRNGKey(2)
    expected = layer.apply(variables, x, rngs={"dropout": key})
    custom = layer.clone(dropout_rng_name="stochastic_depth")
    output = custom.apply(variables, x, rngs={"stochastic_depth": key})
    assert_allclose(output, expected, atol=0, rtol=0)

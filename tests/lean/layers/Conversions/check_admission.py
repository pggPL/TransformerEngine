# Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# See LICENSE for license information.

"""Run L2 public constructor, warmup and the forward and backward admission paths."""

from itertools import product
from pathlib import Path
from types import SimpleNamespace as NS

from abstract import B, F, load
from layers.Conversions.correctness import l2_environment
from layers.Norms.check_admission import lower
from layers.Norms.fuser import context
from layers.Norms.fuser_proof_ops import Plain, Packed


def initialization(env, bits):
    c = NS(**bits)
    torch = env["torch"]
    torch.bfloat16 = B
    torch.float16 = "fp16"
    state = ["seed"]
    shapes = []
    context(env, True, False)
    torch.cuda = NS(
        is_available=lambda: bool(c.available),
        get_rng_state=lambda: state[0],
        set_rng_state=lambda rng: state.__setitem__(0, rng),
        empty_cache=lambda: None,
    )
    env["os"] = NS(getenv=lambda k, default: default if c.jit else "0")

    def rand(shape, dtype, device):
        assert device == "cuda"
        state[0] = f"({state[0]} + 1)"
        shapes.append((shape, dtype))
        return Plain(shape, dtype)

    torch.rand = rand
    torch.rand_like = lambda x: rand(x.shape, x.dtype, x.device)
    op = env["L2Normalization"](
        seq_length=5 if c.seq else None, micro_batch_size=3 if c.batch else None
    )
    if shapes:
        assert shapes == [
            ((15, width), dtype)
            for width, dtype in product((32, 64, 80, 96, 128, 256), (F, B, "fp16"))
            for _ in range(6)
        ]
    assert op.eps == 1e-6
    yield str(len(shapes)), str(state[0])


def invoke(env, bits):
    c = NS(**bits)
    for fake, dtype in product((False, True), (B, F, "fp16")):
        env.update(payloads=[], fake=fake)
        fn, ctx = context(env, bool(c.enabled), bool(c.compile))
        op = env["L2Normalization"](eps=0.25)
        x = (Packed if c.quantized else Plain)((16, 32), dtype).requires_grad_(bool(c.inp))
        x.is_contiguous = lambda: not c.strided
        x.contiguous = lambda: Plain(x.shape, x.dtype)
        try:
            y = op.forward(x, *([x] if c.extra else []), **({"kw": 1} if c.keyword else {}))
        except (ValueError, RuntimeError):
            yield "false", "0", "false"
            continue
        assert y.dtype == dtype and y.shape == x.shape and op.eps == 0.25
        saved = getattr(ctx, "saved_tensors", ())
        active = bool(c.enabled) and ctx.basic_op_ctxs[0].requires_grad
        if active:
            dx, *tail = fn.backward(ctx, Plain(x.shape, dtype))
            assert dx.shape == x.shape and dx.dtype == dtype and tail == [None] * 4
        yield "true", str(len(saved)), str(active).lower()


if __name__ == "__main__":
    env = l2_environment()
    load(env, "jit.py", ["warmup_jit_l2normalization", "warmup_jit_l2normalization_all_dtypes"])
    code = """-- Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
--
-- See LICENSE for license information.

namespace L2Public
structure Effects where
  draws : Nat
  finalState : Nat

structure Result where
  ok : Bool
  saved : Nat
  backward : Bool
"""
    code += lower(
        "Constructor",
        "warmup",
        "seq batch available jit",
        lambda bits: initialization(env, bits),
        "Effects",
    )
    code += lower(
        "Call",
        "observed",
        "extra keyword compile quantized strided enabled inp",
        lambda bits: invoke(env, bits),
        "Result",
    )
    code = code.replace("def warmup (", "def warmup (seed : Nat) (")
    Path("ExtractedConversionsAdmission.lean").write_text(code + "\nend L2Public\n")

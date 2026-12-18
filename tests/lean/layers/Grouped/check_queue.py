# Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# See LICENSE for license information.

"""Run several public backwards before draining their common weight queue."""

from itertools import product
from pathlib import Path
from types import SimpleNamespace as NS

import extract
from extract import B, K, M, N, SIZES, Buffer, Stack


def observe(env, grouped, packed, bias, fuse, first, overwrite):
    layer = env["GroupedLinear"](
        N,
        K,
        M,
        bias=bias,
        params_dtype=B,
        use_grouped_tensor=grouped,
        single_grouped_weight=packed,
        single_grouped_bias=packed and bias,
        fuse_wgrad_accumulation=fuse,
        delay_wgrad_compute=True,
    )
    weights = layer._get_weight_tensors()

    def initial(name):
        ts = [Buffer((M, K), f"{name}{i}") for i in range(N)]
        return [Stack(ts)] if packed else ts

    for w, main, old in zip(weights, initial("main"), initial("old"), strict=True):
        w.main_grad = main
        w.grad = old
        w.overwrite_main_grad = overwrite

    def terms():
        return [
            t.term
            for t in extract.unpack([w.main_grad if fuse else w.grad for w in weights], packed)
        ]

    hooks = []
    layer._trigger_wgrad_accumulation_and_reduce_hooks = lambda: hooks.append(1)
    sizes = Buffer((N,))
    sizes.device = NS(type="gpu")
    sizes.dtype = "int64"
    sizes.tolist = lambda: list(SIZES)
    fn = env["_GroupedLinear"]
    queue = layer.wgrad_store.context
    prior = terms()
    for j, micro in enumerate((first, None, False)):
        ctx = NS()
        ctx.save_for_backward = lambda *xs: setattr(ctx, "saved", xs)
        fn.apply = lambda *args: fn.forward(ctx, *args)
        x = Buffer((sum(SIZES), K), f"x{j}")
        x.requires_grad = True
        out = layer.forward(x, sizes, micro)
        dx, _, *params = fn.backward(ctx, Buffer(out.shape, f"g{j}"), None)
        assert dx is not None and all(g is None for g in params[: len(weights)])
        assert queue.qsize() == j + 1 and terms() == prior and not hooks

    effects = []
    for j in range(3):
        layer.backward_dw()
        assert queue.qsize() == 2 - j and len(hooks) == j + 1
        updated = terms()
        observed = []
        for i, (after, before) in enumerate(zip(updated, prior, strict=True)):
            term = f"(k.dw (cut p x{j} {i}) (cut p g{j} {i}))"
            observed.append(after.replace(term, "update").replace(before, "previous"))
        assert len(set(observed)) == 1 and observed[0] in ("update", "(previous + update)")
        effects.append(observed[0])
        prior = updated
    layer.backward_dw()
    assert len(hooks) == 3 and queue.empty() and terms() == prior
    assert effects[1] == effects[2]
    return effects


def main():
    env = extract.setup()
    flags = ["fuse", "first", "overwrite"]
    rows = {}
    for bits in product((False, True), repeat=3):
        for (grouped, packed), bias in product(
            [(False, False), (True, False), (True, True)], (False, True)
        ):
            effects = observe(env, grouped, packed, bias, *bits)
            assert rows.setdefault(bits, effects) == effects
    for (fuse, _, overwrite), effects in rows.items():
        assert effects[1] == rows[fuse, False, overwrite][0]
    term = extract.branch([e[0] for e in rows.values()], flags)
    lines = [
        "import GroupedQueueSpec",
        "namespace GroupedQueue",
        "def write {A : Type} [Add A] (c : Flags) (previous update : A) : A :=",
        "  " + term,
        "end GroupedQueue",
    ]
    Path("ExtractedGroupedQueue.lean").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()

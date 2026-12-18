# Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# See LICENSE for license information.

"""Replay a no-grad forward and follow the optional graph-capture update flag."""

from itertools import product
from pathlib import Path
from types import SimpleNamespace as NS

import check_quantized as q
from extract import N, branch, items

FLAGS = "cache first enabled capturing supplied skip dx high dequant".split()


def follow(env, c, recipe, packed):
    manager = env["FP8GlobalStateManager"]
    manager.fp8_graph_capturing = lambda: False
    manager.quantization_state.skip_fp8_weight_update_tensor = None
    state = {}

    def first(layer, x, sizes):
        env["torch"].is_grad_enabled = lambda: False
        c.phase = False
        x.requires_grad = False
        out = layer.forward(x, sizes, True if c.cache else None)
        state["first"] = q.schema("y", out.term)
        state["columns"] = layer.quantizers["scaling_fwd"][1].columnwise_usage
        cache = layer._fp8_workspaces
        if packed:
            ws = cache["weight"].quantized_tensors if cache else []
        else:
            ws = [cache[f"weight{i}"] for i in range(N)] if cache else []
        state["afterFirst"] = q.schema("cache", items(t.term for t in ws))
        for i, t in enumerate(ws):
            t.term = f"(p.cached {i})"
        manager.fp8_graph_capturing = lambda: c.capturing
        manager.quantization_state.skip_fp8_weight_update_tensor = c.skip if c.supplied else None
        env["torch"].is_grad_enabled = lambda: True
        c.phase = True
        x.requires_grad = c.dx

    def backward(bwd, *_):
        state["overwrite"] = bwd.is_first_microbatch is True

    second = q.run(env, c, recipe, packed, before=first, observe=backward)
    for k in ("y", "dx", "cache", "dw"):
        state[k] = q.schema(k, second[k])
    return {k: str(v).lower() if isinstance(v, bool) else v for k, v in state.items()}


def main():
    env = q.configure()
    rows = []
    count = 0
    for bits in product((False, True), repeat=len(FLAGS)):
        c = NS(
            **dict(zip(FLAGS, bits)),
            delay=False,
            fuse=False,
            present=False,
            dw=True,
            bias=False,
            save=False,
        )
        c.recompute = c.enabled
        expected = None
        for recipe, c.grouped, packed in q.profiles(c):
            state = follow(env, c, recipe, packed)
            if expected is None:
                expected = state
            assert expected == state, (bits, recipe, c.grouped, packed, expected, state)
            count += 1
        rows.append(expected)
    lines = [
        "import GroupedReplaySpec",
        "namespace GroupedReplay",
        "open GroupedQuantized",
        "def python {X Y W : Type} (k : TEGrouped.Kernels X Y W) (q : Quantizers X Y W)",
        "    (c : Control) (a : Args X Y W) : Pair X Y W where",
    ]
    for field in rows[0]:
        term = branch([r[field] for r in rows], FLAGS)
        lines.append(f"  {field} := {term}")
    print(f"Replay: {count} pairs, {len(rows)} normalized profiles")
    lines.append("end GroupedReplay")
    Path("ExtractedGroupedReplay.lean").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()

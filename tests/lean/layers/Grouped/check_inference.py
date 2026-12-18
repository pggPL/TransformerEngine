# Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# See LICENSE for license information.

"""Observe no-grad output, retained workspaces and absence of backward state."""

from itertools import product
from pathlib import Path
from types import SimpleNamespace as NS

import check_dispatch
import check_quantized as q
import extract
from correctness import slot, slots
from extract import B, K, M, N, SIZES, Buffer, branch

PLAIN = "bias ret grouped sw sb dx dw".split()
FLAGS = "cache first present columns recompute phase dx bias high dequant".split()


def inspect(env):
    report = {}
    op = env["_GroupedLinear"]
    forward = op.forward

    def entry(ctx, *args):
        assert ctx is None
        return forward(ctx, *args)

    def capture(original):
        def observe(args):
            assert not args.is_grad_enabled and not report
            y, work, saved = original(args)
            assert y.shape == (sum(SIZES), M)
            report.update(out=slot(y), saved=str(saved is not None).lower())
            return y, work, saved

        return observe

    op.forward = entry
    for name in ("_grouped_linear_graph_safe_forward", "_grouped_linear_forward_impl"):
        env[name] = capture(env[name])
    return report


def plain(env, c):
    sw = c.grouped and c.sw
    sb = c.grouped and c.sb and c.bias
    layer = env["GroupedLinear"](
        N,
        K,
        M,
        bias=c.bias,
        return_bias=c.ret,
        params_dtype=B,
        use_grouped_tensor=c.grouped,
        single_grouped_weight=sw,
        single_grouped_bias=sb,
    )
    for w in layer._get_weight_tensors():
        w.requires_grad = c.dw
    x = Buffer((sum(SIZES), K), "p.x")
    x.requires_grad = c.dx
    sizes = Buffer((N,))
    sizes.device = NS(type="gpu")
    sizes.dtype = "int64"
    sizes.tolist = lambda: list(SIZES)
    y = layer.forward(x, sizes)
    assert not layer._fp8_workspaces
    if not isinstance(y, tuple):
        returned = "none"
        meta = "[]"
    else:
        y, raw = y
        values = raw if isinstance(raw, list) else [raw]
        meta = slots(values)
        terms = extract.items(
            extract.option(t) if c.bias else "none" for t in extract.unpack(values, sb)
        )
        returned = extract.normalize("returned", f"(some {terms})")
    return dict(y=extract.normalize("y", y.term), returned=returned, returnedSlots=meta)


def table(lines, env, report, flags):
    rows = []
    count = 0
    for bits in product((False, True), repeat=len(flags)):
        c = NS(**dict(zip(flags, bits)))
        if flags is PLAIN:
            report.clear()
            row = plain(env, c)
            rows.append({**report, **row})
            count += 1
            continue
        c.fuse = c.delay = c.save = c.dw = False
        common = None
        for kind, c.grouped, single in q.profiles(c):
            report.clear()
            raw = q.run(env, c, kind, single, replay=True)
            row = {**report, **{key: q.schema(key, value) for key, value in raw.items()}}
            if common is None:
                common = row
            assert common == row, (c, kind, row, common)
            count += 1
        rows.append(common)
    print(f"No-grad GroupedLinear: {count} calls, {len(rows)} normalized profiles")
    for field in rows[0]:
        term = branch([r[field] for r in rows], flags)
        lines.append(f"  {field} := {term}")


def main():
    env = check_dispatch.setup()
    report = inspect(env)
    env["torch"].is_grad_enabled = lambda: False
    lines = [
        "import GroupedInferenceSpec",
        "namespace GroupedInference",
        "open TEGrouped",
        "def plain {X Y W : Type} (op : Kernels X Y W) (k : GroupedMetadata.Children)",
        "    (d : GroupedMetadata.Dims) (c : GroupedMetadata.Flags)",
        "    (p : Packed d.e X Y W) : Plain Y where",
    ]
    table(lines, env, report, PLAIN)
    lines.extend(
        [
            "def quantized {X Y W : Type} (op : Kernels X Y W) (k : GroupedMetadata.Children)",
            "    (d : GroupedMetadata.Dims) (q : GroupedQuantized.Quantizers X Y W)",
            "    (c : Flags) (a : GroupedQuantized.Args X Y W) : Result Y W where",
        ]
    )
    table(lines, env, report, FLAGS)
    lines = [line.replace("k.fwd", "op.fwd").replace("Fin e", "Fin d.e") for line in lines]
    lines.append("end GroupedInference")
    Path("ExtractedGroupedInference.lean").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()

# Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# See LICENSE for license information.

"""Track actual calls from the constructor to the saved wgrad input."""

from itertools import product
from pathlib import Path
from types import SimpleNamespace as NS

import check_quantized as q
import extract


def scenarios(kind, c):
    yield False, False
    if kind is not q.Delayed and not (c.high or c.dequant):
        yield True, False
        yield True, True


def observe(env, kind, c, call):
    def control(layer, *args):
        for quantizer in layer.quantizers["scaling_fwd"][::3]:
            if isinstance(quantizer, q.NV):
                quantizer.stochastic_rounding = c.stochastic

    observed = set()
    for c.grouped, single in scenarios(kind, c):
        call.clear()
        if kind is None:
            extract.run(env, c, True, single, False)
            outcome = c.dw and call["save"]
        else:
            try:
                raw = q.run(env, c, kind, single, before=control)
            except ValueError as exc:
                assert "DelayedScaling recipe is not supported" in str(exc)
                assert not call
                observed.add("none")
                continue
            outcome = raw["save"]
        assert call["dx"] == c.dx and call["dw"] == c.dw and call["native"] == c.grouped
        assert call["first"] and call["cache"] and call["packed"] == single
        assert outcome == (c.dw and call["save"])
        observed.add(f"(some {str(outcome).lower()})")
    (answer,) = observed
    return answer


def main():
    env = q.configure()
    parent = env["_grouped_linear_eager"]
    call = {}

    def record(inp, splits, args, tensors, enabled):
        assert enabled and args.is_grad_enabled and not call
        call.update(
            dx=args.input_requires_grad,
            dw=args.weights_requires_grad,
            native=args.use_grouped_tensor_path,
            packed=args.single_grouped_weight,
            first=args.is_first_microbatch,
            cache=args.cache_weight,
            save=args.save_original_input,
        )
        return parent(inp, splits, args, tensors, enabled)

    env["_grouped_linear_eager"] = record
    lines = [
        "import GroupedAdmission",
        "namespace GroupedRun",
        "open GroupedAdmission",
        "def saved {e : Nat} (c : Request e) : Option Bool :=",
        "  match c.recipe, c.override with",
    ]
    flags = ["stochastic", "save", "dx", "dw"]
    c = NS(
        cache=True,
        first=True,
        present=False,
        delay=False,
        fuse=False,
        prior=False,
        bias=False,
        ret=False,
        overwrite=False,
    )
    for recipe, kind in [
        ("plain", None),
        ("delayed", q.Delayed),
        ("current", q.Current),
        ("block", q.Block),
        ("mx", q.MX),
        ("nv", q.NV),
    ]:
        for override in ["regular", "high", "dequant"]:
            if kind in (None, q.Delayed) and override != "regular":
                continue
            c.high = override == "high"
            c.dequant = override == "dequant"
            rows = []
            for bits in product((False, True), repeat=len(flags)):
                vars(c).update(zip(flags, bits))
                rows.append(observe(env, kind, c, call))
            term = extract.branch(rows, flags).replace("c.dw", "c.train 0")
            lines.append(f"  | .{recipe}, .{override} => {term}")
    lines += ["  | _, _ => none", "end GroupedRun"]
    Path("ExtractedGroupedRun.lean").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()

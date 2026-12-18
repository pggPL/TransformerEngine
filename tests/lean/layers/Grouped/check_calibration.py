# Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# See LICENSE for license information.

"""Check the first calibration operand on the public split path."""

import ast
from itertools import product
from pathlib import Path
from types import SimpleNamespace as NS

import check_quantized as q
import extract
from check_admission import fn


def selection():
    select = fn("_get_quantizers", "GroupedLinear")
    (initial,) = [
        n.value
        for n in select.body
        if isinstance(n, ast.Assign)
        and ast.unparse(n.targets[0]) == "(input_quantizers, output_quantizers)"
    ]
    assert ast.unparse(initial.elts[0]) == "[None] * self.num_gemms"
    (populated,) = [
        n
        for n in select.body
        if isinstance(n, ast.If)
        and any(
            isinstance(s, ast.Assign) and ast.unparse(s.targets[0]) == "input_quantizers"
            for s in n.body
        )
    ]
    assert not populated.orelse
    guard = {"self.fp8": "fp8", "self.fp8 or self.fp8_calibration": "(fp8 || calibrating)"}[
        ast.unparse(populated.test)
    ]
    impl = fn("_grouped_linear_forward_impl")
    (calibrate,) = [
        n
        for n in impl.body
        if isinstance(n, ast.If)
        and any(
            isinstance(call, ast.Call) and ast.unparse(call.func) == "input_quantizers[i].calibrate"
            for call in ast.walk(n)
        )
    ]
    (loop,) = calibrate.body
    assert ast.unparse(loop.iter) == "range(num_gemms)"
    assert ast.unparse(loop.body[0]) == "input_quantizers[i].calibrate(inputmats[i])"
    collect = {
        "args.fp8_calibration": "calibrating",
        "args.fp8_calibration and args.fp8": "(calibrating && fp8)",
    }[ast.unparse(calibrate.test)]
    return guard, collect


def call(env, count, preferred, calibration, enabled):
    layer = env["GroupedLinear"](
        count,
        extract.K,
        extract.M,
        params_dtype=extract.B,
        use_grouped_tensor=preferred,
        bias=False,
    )
    layer.fp8_calibration = calibration
    layer.quantizers = {
        "scaling_fwd": [q.Delayed(role) for _ in range(count) for role in ("x", "w", "y")]
    }
    sizes = extract.Buffer((count,))
    sizes.device = NS(type="gpu")
    sizes.dtype = "int64"
    sizes.tolist = lambda: list(extract.SIZES)
    x = extract.Buffer((sum(extract.SIZES), extract.K), "p.x")
    env["torch"].is_grad_enabled = lambda: enabled
    ctx = NS(save_for_backward=lambda *_: None)
    op = env["_GroupedLinear"]
    op.apply = lambda *args: op.forward(ctx, *args)
    try:
        out = layer.forward(x, sizes)
    except AttributeError as ex:
        assert ex.name == "calibrate" and ex.obj is None
        return "true"
    assert out.shape == (sum(extract.SIZES), extract.M)
    return "false"


def main():
    guard, collect = selection()
    env = q.configure()
    answers = []
    original = extract.SIZES
    for calibration in [False, True]:
        cases = set()
        for preferred, enabled, counts in product((False, True), (False, True), [(128,), original]):
            extract.SIZES = counts
            extract.N = len(counts)
            cases.add(call(env, extract.N, preferred, calibration, enabled))
        (row,) = cases
        answers.append(row)
    observed = extract.branch(answers, ["calibration"])
    lines = [
        "import GroupedAdmission",
        "namespace GroupedCalibration",
        "open GroupedAdmission",
        "def missing {e : Nat} (c : Request e) (i : Fin (e+1)) : Bool :=",
        "  let fp8 := decide (c.recipe ≠ .plain)",
        "  let calibrating := c.calibration",
        (
            f"  let inputs := if {guard} then List.replicate (e+1) true else List.replicate (e+1)"
            " false"
        ),
        f"  !pythonRoute c && {collect} && !(inputs[i.val]?).getD false",
        f"def observed {{e : Nat}} (c : Request e) : Bool := {observed}",
        "end GroupedCalibration",
    ]
    Path("ExtractedGroupedCalibration.lean").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()

# Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# See LICENSE for license information.

"""Observe allocations, saves and usage changes in the MLA value trace."""

import sys
from pathlib import Path

import extract as mla

STAGES = {
    mla.norm.__code__: ".norm",
    mla.Value.expand.__code__: ".expand",
    mla.project.__code__: ".project",
    mla.RotaryBackward.__getitem__.__code__: ".rotate",
    mla.linear.__code__: ".linear",
    mla.norm_back.__code__: ".gradNorm",
}
WRAPPER = mla.env["FusedMLAQUpProjRopeQuant"]


def trace(batch, fp8, fuse):
    forward, backward = [], []
    active = forward
    wrappers = {}

    def observe(frame, event, result):
        nonlocal active
        code = frame.f_code
        if code in (WRAPPER.run.__code__, WRAPPER.backward_linear.__code__):
            if event == "call":
                wrappers[code] = len(active)
            elif event == "return":
                wrappers[code] = tuple(active[wrappers[code] :])
        if event == "call":
            if code in STAGES:
                active.append(STAGES[code])
            elif code is mla.MX.update_usage.__code__:
                args = frame.f_locals
                if args["rowwise_usage"] is False:
                    assert args["columnwise_usage"] is True
                    assert args["self"].term.startswith("(o.norm ")
                    active.append(".dropRow")
        if event == "return" and code is mla.op.forward.__code__:
            x, sigma, gamma, saved, weight, cos, sin = frame.f_locals["ctx"].saved_tensors
            assert [v.term for v in (x, gamma, weight, cos, sin)] == [
                "a.x",
                "a.gamma",
                "a.w",
                "a.cos",
                "a.sin",
            ]
            assert sigma.term == "(o.stat a.x)" and saved.term.startswith("(o.norm ")
            assert isinstance(saved, mla.MX) == fp8
            active = backward

    previous = sys.getprofile()
    try:
        sys.setprofile(observe)
        mla.run(batch, fp8, False, fuse, False, False)
    finally:
        sys.setprofile(previous)
    return (
        forward,
        tuple(backward),
        wrappers[WRAPPER.run.__code__],
        wrappers[WRAPPER.backward_linear.__code__],
    )


def schedule():
    branches = []
    backwards = set()
    projections = {False: set(), True: set()}
    for b in (1, 3):
        for fp8 in (False, True):
            f, g, run, linear = trace(b, fp8, False)
            assert trace(b, fp8, True) == (f, g, run, linear)
            projections[fp8].add(run)
            backwards.add((g, linear))
            branches.append(f"  | {str(b > 1).lower()}, {str(fp8).lower()} => [{', '.join(f)}]")
    ((back, linear),) = backwards
    (plain,), (mx,) = projections[False], projections[True]
    return "\n".join(branches), ", ".join(back), ", ".join(plain), ", ".join(mx), ", ".join(linear)


forward, backward, plain, mx, linear = schedule()
Path("ExtractedMLAMemory.lean").write_text(
    f"""namespace MLAStorage
inductive Stage | norm | expand | project | dropRow | rotate | linear | gradNorm

def forward : Bool → Bool → List Stage
{forward}

def backward : List Stage := [{backward}]
def run (fp8 : Bool) : List Stage := if fp8 then [{mx}] else [{plain}]
def linearBack : List Stage := [{linear}]
end MLAStorage
"""
)

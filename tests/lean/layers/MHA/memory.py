# Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# See LICENSE for license information.

"""Observe packed projection order and output aliases on actual MHA routes."""

import itertools
import sys
from pathlib import Path

import extract as mha


def trace(cross, pre, norm, bias, checkpoint, fmt, order):
    calls = []
    width = mha.HEADS * mha.DIM
    projections = {1: ".query", 2: ".kv", 3: ".qkv"}

    def observe(frame, event, result):
        code = frame.f_code
        if event != "call" or code.co_filename != mha.__file__:
            return
        args = frame.f_locals
        if code.co_name == "call":
            if args["out"] == mha.HIDDEN:
                assert args["src"] == "ctx"
                calls.append(".output")
            else:
                role = projections[args["out"] // width]
                assert args["src"] == ("a.encoder" if role == ".kv" else "a.hidden")
                assert args["norm"] == (pre and role != ".kv")
                calls.append(role)
        elif code.co_name == "attention":
            kw = args["kw"]
            assert (kw["kv_layer"] is not None) == cross
            assert (kw["qkv_layer"] is not None) != cross
            calls.append(".dpa")
        elif code.co_name == "reshape":
            raise ValueError("Unmodelled reshape in packed attention")

    flags = dict(
        cross=cross,
        preNorm=pre,
        returnNorm=norm,
        returnBias=bias,
        checkpoint=checkpoint,
        qkNorm=False,
        normFirst=False,
        rotary=False,
    )
    previous = sys.getprofile()
    try:
        sys.setprofile(observe)
        *_, result = mha.trace(flags, fmt, mha.HEADS, order, False)
    finally:
        sys.setprofile(previous)
    assert ("(m.projectWithBias ctx).2" in result) == bias
    assert (".hidden).2" in result) == (pre and norm)
    return tuple(calls)


def stages(cross):
    profiles = itertools.product(
        *([(False, True)] * 4), ("sbhd", "bshd", "thd"), (None, False, True)
    )
    (schedule,) = {trace(cross, *profile) for profile in profiles}
    return ", ".join(schedule)


Path("ExtractedMHAMemory.lean").write_text(
    f"""namespace MHAStorage
inductive Stage | query | kv | qkv | dpa | output

def schedule (cross : Bool) : List Stage :=
  if cross then [{stages(True)}] else [{stages(False)}]
end MHAStorage
"""
)

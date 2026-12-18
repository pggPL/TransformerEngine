# Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# See LICENSE for license information.

"""Observe new storage in the basic EP fusers on the value extractor's profiles."""

import os
import runpy
from itertools import product
from pathlib import Path
from tempfile import TemporaryDirectory


def record(name, call):
    def observed(*args, **kwargs):
        events.append(name)
        return call(*args, **kwargs)

    return observed


def schedules():
    phases = {
        "_ep_prepare_and_dispatch_fwd": "dispatchF",
        "_ep_combine_fwd": "combineF",
        "_ep_combine_bwd": "combineB",
        "_ep_dispatch_bwd": "dispatchB",
    }
    for op, name in phases.items():
        env[op] = record(name, env[op])
    quant = scope["Quantized"]
    quant.dequantize = record("convert", quant.dequantize)
    torch = env["torch"]
    torch.zeros = record("fallback", torch.zeros)
    paths = {name: {} for name in phases.values()}
    for qy, qu, missing in product((False, True), repeat=3):
        scope["trace"](qy, True, qu, not missing)
        for name in phases.values():
            flags = {"combineF": (qy,), "dispatchB": (qu, missing)}.get(name, ())
            stop = events.index(name)
            steps = events[:stop] + ["kernel"]
            assert paths[name].setdefault(flags, steps) == steps
            del events[: stop + 1]
        assert not events
    return paths


def emit(name, paths):
    flags = ["quant", "missing"][: len(next(iter(paths)))]
    args = " ".join(
        step
        for step in ("convert", "fallback", "kernel")
        if any(step in path for path in paths.values())
    )
    params = f" ({' '.join(flags)} : Bool)" if flags else ""
    lines.append(f"\ndef {name}{params} ({args} : Step) : List Step :=")
    if flags:
        lines.append(f"  match {', '.join(flags)} with")
    for case, steps in paths.items():
        pattern = "| " + ", ".join(map(str, case)).lower() + " => " if flags else ""
        lines.append(f"  {pattern}[{', '.join(steps)}]")


original = Path.cwd()
source = Path(__file__).resolve().with_name("extract.py")
with TemporaryDirectory(dir=original) as work:
    try:
        os.chdir(work)
        scope = runpy.run_path(str(source))
    finally:
        os.chdir(original)
env = scope["env"]
events = []
lines = ["import LayerMemory", "", "namespace MoEMemory", "open LayerMemory"]
for phase, variants in schedules().items():
    emit(phase, variants)
Path("ExtractedMoEMemory.lean").write_text("\n".join(lines + ["", "end MoEMemory", ""]))

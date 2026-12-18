# Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# See LICENSE for license information.

"""Measure steady-state CPU cost of te.Linear. Run once per NVTE_USE_LINEAR_EXECUTOR setting."""

import argparse
import copy
import hashlib
import json
import os
from pathlib import Path
import platform
import statistics
import time

import torch
from torch._dynamo.utils import counters
import transformer_engine.pytorch as te
import transformer_engine_torch as tex
from transformer_engine.common import recipe
from transformer_engine.pytorch.module import _linear_executor


def run_case(size, precision, train, compiled, args):
    torch._dynamo.reset()
    torch.manual_seed(777)
    dtype = getattr(torch, precision) if precision != "fp8" else torch.bfloat16
    model = te.Linear(size, size, bias=True, params_dtype=dtype, device="cuda")
    model.train(train).requires_grad_(train)
    reference = copy.deepcopy(model)
    x = torch.randn(args.tokens, size, device="cuda", dtype=dtype, requires_grad=train)
    dy = torch.randn_like(x)
    scaling = recipe.Float8CurrentScaling() if precision == "fp8" else None

    def forward(module, inputs):
        if scaling is None:
            return module(inputs)
        with te.autocast(recipe=scaling):
            return module(inputs)

    def invoke(func, layer):
        y = func(layer, x)
        if train:
            return (y, *torch.autograd.grad(y, (x, layer.weight, layer.bias), dy))
        return (y,)

    enabled = _linear_executor.ENABLED
    with torch.set_grad_enabled(train):
        try:
            _linear_executor.ENABLED = False
            expected = invoke(forward, reference)
        finally:
            _linear_executor.ENABLED = enabled
        invoke(forward, model)
        torch.cuda.synchronize()
        fn = forward
        if compiled:
            fn = torch.compile(forward, fullgraph=True, options={"triton.cudagraphs": False})
        start = time.perf_counter_ns()
        actual = invoke(fn, model)
        torch.cuda.synchronize()
        first_ms = (time.perf_counter_ns() - start) / 1e6
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        del actual, expected, reference
        for _ in range(args.warmup):
            invoke(fn, model)
        torch.cuda.synchronize()
        graphs = counters["stats"]["unique_graphs"]
        samples = []
        for _ in range(args.blocks):
            torch.cuda.synchronize()
            begin = time.perf_counter_ns()
            cpu = time.process_time_ns()
            for _ in range(args.steps):
                invoke(fn, model)
            cpu = time.process_time_ns() - cpu
            submitted = time.perf_counter_ns() - begin
            torch.cuda.synchronize()
            completed = time.perf_counter_ns() - begin
            samples.append(
                {
                    k: v / args.steps / 1000
                    for k, v in (
                        ("cpu_us", cpu),
                        ("host_us", submitted),
                        ("complete_us", completed),
                    )
                }
            )
        assert counters["stats"]["unique_graphs"] == graphs
        with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU]) as prof:
            invoke(fn, model)
            torch.cuda.synchronize()
        ops = {
            event.key: event.count
            for event in prof.key_averages()
            if event.key.startswith("transformer_engine_compile::")
        }
        prefix = "transformer_engine_compile::planned_linear"
        assert ops.get(prefix, 0) == int(enabled), ops
        assert ops.get(prefix + "_backward", 0) == int(enabled and train), ops

    median = {k: statistics.median(s[k] for s in samples) for k in samples[0]}
    return dict(
        size=size,
        precision=precision,
        training=train,
        compiled=compiled,
        first_ms=first_ms,
        samples=samples,
        median=median,
        operators=ops,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tokens", type=int, default=32)
    parser.add_argument("--sizes", type=int, nargs="+", default=[128, 4096])
    parser.add_argument(
        "--precisions",
        nargs="+",
        default=["bfloat16", "fp8"],
        choices=["float16", "float32", "bfloat16", "fp8"],
    )
    parser.add_argument("--warmup", type=int, default=30)
    parser.add_argument("--blocks", type=int, default=9)
    parser.add_argument("--steps", type=int, default=32)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    ext = Path(tex.__file__).resolve()
    data = dict(
        enabled=_linear_executor.ENABLED,
        options=vars(args),
        python=platform.python_version(),
        torch=torch.__version__,
        gpu=torch.cuda.get_device_name(),
        cuda=torch.version.cuda,
        cudnn=torch.backends.cudnn.version(),
        affinity=sorted(os.sched_getaffinity(0)),
        te=te.__file__,
        extension=str(ext),
        extension_hash=hashlib.sha256(ext.read_bytes()).hexdigest(),
        results=[],
    )
    for size in args.sizes:
        for precision in args.precisions:
            for train in (False, True):
                for compiled in (False, True):
                    result = run_case(size, precision, train, compiled, args)
                    print(size, precision, train, compiled, result["median"], flush=True)
                    data["results"].append(result)
                    args.output.write_text(json.dumps(data, indent=2, default=str) + "\n")


if __name__ == "__main__":
    main()

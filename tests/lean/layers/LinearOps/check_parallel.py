# Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# See LICENSE for license information.

"""Follow the public linear fuser through TP/SP communications and GEMMs."""

import itertools
from pathlib import Path

from abstract import B
from layers.Activations.ops_public import BITS, run
from layers.LinearOps.public import Value, configure, construct, linear_environment, prepare
from layers.LinearOps.correctness import Local, Sharded
from collectives import K, L, M, N, P, gather, reduce
from values import option

MODES = "single column row colSP rowSP".split()
PATHS = "basic linear biased".split()
PRECISION = "plain normal high dequant".split()


class Rows(type(M)):
    def __mod__(self, p):
        assert p is P
        return 0


def install(env):
    torch = env["torch"]
    allocate = torch.empty

    def empty(*shape, device, dtype):
        if len(shape) == 1 and isinstance(shape[0], list):
            assert dtype == B
            return Value(tuple(shape[0]), "unwritten")
        return allocate(*shape, device=device, dtype=dtype)

    def all_reduce(x, group, **kw):
        y, work = reduce(x, group, **kw)
        x.copy_(y)
        return work

    def scatter(y, x, group):
        y.copy_(reduce(x, group, scatter=True)[0])

    torch.empty = empty
    torch.distributed.all_reduce = all_reduce
    torch.distributed.reduce_scatter_tensor = scatter
    env["reduce_scatter_along_first_dim"] = lambda x, p, **kw: reduce(x, p, scatter=True, **kw)
    env["gather_along_first_dim"] = gather


def trace(env, mode, path, precision, compiled, dx, dw, db, delayed, invoke=run):
    configure(env, precision, delayed)
    tp = {"single": None, "colSP": "column", "rowSP": "row"}.get(mode, mode)
    k = Sharded(K) if tp == "row" else K
    n = Sharded(N) if tp == "column" else Local(N)
    layer = construct(
        env, path == "basic", path == "biased", k, n, mode=tp, sp=mode.endswith("SP"), group=P
    )
    assert layer.weight.shape == (N, K)
    x = prepare(layer, dx, dw, db, size=L if mode == "colSP" else Rows(M))
    f = invoke(env, layer, x, compiling=compiled)
    assert f.y.shape == (L if mode == "rowSP" else M, N)
    gx = gw = gb = None
    if f.active:
        gx, *rest = f.backward(Value(f.y.shape, "a.g"))
        assert rest[:4] == [None] * 4
        gw, *tail = rest[4:]
        if path == "biased":
            (gb,) = tail
        else:
            assert not tail
    return (f.y.term, gx.term if dx else None, gw.term if dw else None, option(gb if db else None))


def main():
    env = linear_environment()
    install(env)
    lines = []
    count = 0
    for mode, path, p in itertools.product(MODES, PATHS, PRECISION):
        sample = trace(env, mode, path, p, False, True, True, True, False)
        for args in itertools.product(BITS, repeat=5):
            jit, dx, dw, db, delayed = args
            if delayed and (jit or p != "normal"):
                continue
            observed = trace(env, mode, path, p, *args)
            expected = (
                sample[0],
                sample[1] if dx else None,
                sample[2] if dw else None,
                sample[3] if db else "none",
            )
            assert observed == expected, (mode, path, p, args, observed, expected)
            count += 1
        line = f"  | .{mode}, .{path}, .{p}, a => ⟨" + ", ".join(sample) + "⟩"
        lines.append(line)
    print("TP/SP public value and gradient cases", count)
    Path("ExtractedLinearOpsParallel.lean").write_text(
        """import LinearOpsParallelSpec

namespace LinearOpsDist
open TELinear Joint ParallelLinear

def extracted {l m n k : ℕ} (t : Tex n k) (net : Network l m n k) (q : Quant n k)
    (mode : Mode) (path : Route) (p : Precision) (a : Data mode l m n k) : Result mode l m n k :=
  match mode, path, p, a with
"""
        + "\n".join(lines)
        + "\nend LinearOpsDist\n"
    )


if __name__ == "__main__":
    main()
